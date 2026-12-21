"""Optional Linux bridge for the copy RobotVoiceApplication.

Only the voice owner can call 'await start_prompt_server(app, text, enabled=True)'
on its own event loop. Close the returned server at shutdown. This is a new
opt-in interface, not a socket already supplied by G1. No daemon startup,
device access, tour queue writes, interrupts or fallback audio here.
"""
import asyncio
import hashlib
import logging
import math
import os
import socket
import struct
import time


LOGGER = logging.getLogger(__name__)
HANDSHAKE = .1
PLAY_TIMEOUT = 6.
MAX_TTL = 1.
ADDRESS = "\0g1.person_voice_prompt.v1"
OBSTRUCTED_TEXT = "请让一下，谢谢。"


def _same_user(sock):
    creds = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
    return struct.unpack("3i", creds)[1] == os.geteuid()


class _SpeechBackendError(Exception):
    pass


class GuideInteractionLock:
    """One connection per lease. Only the dispatch worker may use it."""

    def __init__(self):
        self.connection = None
        self.owner = None

    def try_acquire(self, owner):
        if self.connection is not None or not hasattr(socket, "SO_PEERCRED"):
            return False
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        except OSError as exc:
            LOGGER.warning('Prompt socket unavailable: %s', type(exc).__name__)
            return False
        try:
            sock.settimeout(HANDSHAKE)
            sock.connect(ADDRESS)
            if _same_user(sock) and sock.recv(1) == b"L":
                self.connection = sock
                self.owner = owner
                return True
        except OSError as exc:
            LOGGER.warning('Prompt handshake failed: %s', type(exc).__name__)
        sock.close()
        return False

    def release(self, owner):
        if self.connection is not None and self.owner == owner:
            sock, self.connection, self.owner = self.connection, None, None
            sock.close()


class GuideSpeechBackend:
    """Only transmit the agreed phrase, with a same-host monotonic deadline."""

    def __init__(self, lock, text):
        self.lock = lock
        self.text = text
        self.deadline = 0.

    def set_deadline(self, deadline):
        self.deadline = deadline

    def speak(self, text):
        deadline, self.deadline = self.deadline, 0.
        sock = self.lock.connection
        if sock is None or text != self.text or not time.monotonic() < deadline:
            return False
        try:
            sock.sendall(struct.pack("!d", deadline) + text.encode("utf8") + b"\n")
            sock.settimeout(PLAY_TIMEOUT + HANDSHAKE)
            return sock.recv(1) == b"S"
        except OSError as exc:
            LOGGER.warning('Prompt delivery failed: %s', type(exc).__name__)
            return False


def _busy(app, *, own_clip=False):
    return (app.stop_event.is_set() or (app.speaking and not own_clip) or app.listening_speech or
            app.barge_in_progress or app.pending_preview_text or
            any(task is not None and not task.done()
                for task in (app.turn_task, app.preview_task, app.greeting_task)))


async def _play_obstructed(app, reader, deadline):
    """Reuse the host's verified recording without creating a navigation ticket."""
    nav = getattr(app, "nav_alert", None)
    confirmed = getattr(app, 'person_confirmed_pcm', None)
    if (nav is None or nav.mode != "play" or not (nav.timing_validated or confirmed)
            or nav.policy.kind or nav.policy.pending or nav.policy.active):
        return b"D"
    loop = asyncio.get_running_loop()
    phrase, pcm = await loop.run_in_executor(None, nav.assets.load, "obstructed")
    if confirmed and hashlib.sha256(pcm).hexdigest() != confirmed:
        return b'D'
    if (phrase != OBSTRUCTED_TEXT or not isinstance(pcm, bytes) or len(pcm) % 2
            or not 0 < len(pcm) <= 48000 * min(2., nav.policy.config.short_clip_seconds)
            or app.config.tts_sample_rate != 24000):
        return b"D"
    await nav.drain()
    if _busy(app) or reader.at_eof() or time.monotonic() >= deadline:
        return b"D"

    # Expiry limits the start of the short clip. Never truncate it just for TTL.
    def allowed():
        return (app.speaking and not _busy(app, own_clip=True)
                and not (nav.policy.kind or nav.policy.pending or nav.policy.active)
                and nav.mode == "play" and (nav.timing_validated or confirmed)
                and (started or time.monotonic() < deadline))

    started = False
    previous = app.last_spoken_text
    app.last_spoken_text = phrase
    app.speaking = True
    app.audio.output_resample_state = None
    try:
        for offset in range(0, len(pcm), 2400):
            if not allowed() or reader.at_eof():
                return b"D"
            write = asyncio.create_task(app.audio.play_guarded(pcm[offset:offset+2400], allowed))
            try:
                if not await asyncio.shield(write):
                    return b"D"
            except asyncio.CancelledError:
                # The device write may still be running in the host's executor.
                app.speaking = False
                await write
                raise
            started = True
        return b"S"
    finally:
        try:
            await nav.drain()
        finally:
            app.audio.output_resample_state = None
            app.last_spoken_text = previous
            app.speaking = False
            if started:
                app.last_spoken_at = time.monotonic()
                app.suppress_listening_until = app.last_spoken_at + app.config.echo_guard_ms / 1000


async def _lease(app, reader, writer, text):
    lock = app.interaction_lock
    # asyncio.Lock can be unlocked with a waiter already scheduled. Never
    # queue behind it. Both supported locks enter inline on the idle path.
    raw = getattr(lock, "_lock", lock)
    if (not isinstance(raw, asyncio.Lock) or not hasattr(raw, "_waiters") or
            raw._waiters or lock.locked() or _busy(app)):
        return b"B"
    async with lock:
        writer.write(b"L")
        deadline, = struct.unpack("!d", await asyncio.wait_for(reader.readexactly(8), HANDSHAKE))
        phrase = await asyncio.wait_for(reader.readline(), HANDSHAKE)
        if (phrase != text.encode("utf8") + b"\n" or _busy(app) or reader.at_eof() or
                not math.isfinite(deadline) or not 0 < deadline - time.monotonic() <= MAX_TTL):
            return b"D"
        if text == OBSTRUCTED_TEXT:
            return await _play_obstructed(app, reader, deadline)
        before = getattr(app, "played_pcm_bytes", 0)
        app.speaking = True
        try:
            # Same task throughout: ReentrantAsyncLock identifies its owner by task.
            try:
                await app._play_tts_wav(text)
            except RuntimeError as exc:
                raise _SpeechBackendError from exc
            return b"S" if getattr(app, "played_pcm_bytes", 0) > before else b"D"
        finally:
            app.speaking = False


async def serve_prompt(app, reader, writer, text):
    try:
        result = await asyncio.wait_for(_lease(app, reader, writer, text), PLAY_TIMEOUT)
        writer.write(result)
        await writer.drain()
    except _SpeechBackendError as exc:
        LOGGER.error('Prompt TTS failed: %s', type(exc.__cause__).__name__)
    except (asyncio.TimeoutError, asyncio.IncompleteReadError, OSError) as exc:
        LOGGER.warning('Prompt dropped: %s', type(exc).__name__)
    finally:
        writer.close()


async def start_prompt_server(app, text=OBSTRUCTED_TEXT, *, enabled=False):
    if enabled is not True:
        return None
    if not text.strip() or "\n" in text or len(text.encode("utf8")) > 192:
        raise ValueError("invalid agreed prompt")

    active = set()
    closing = False

    async def accept(reader, writer):
        if closing or not _same_user(writer.get_extra_info("socket")):
            writer.close()
            return
        task = asyncio.current_task()
        active.add(task)
        try:
            await serve_prompt(app, reader, writer, text)
        finally:
            active.remove(task)

    server = await asyncio.start_unix_server(accept, ADDRESS, limit=256)

    class PromptServer:
        def close(self):
            nonlocal closing
            closing = True
            server.close()

        async def wait_closed(self):
            await server.wait_closed()
            await asyncio.gather(*active)

    return PromptServer()
