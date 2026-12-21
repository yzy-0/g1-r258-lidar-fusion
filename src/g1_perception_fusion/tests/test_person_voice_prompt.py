import asyncio
import socket
import struct
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from pathlib import Path
import unittest

TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import guide_prompt_adapter as guide
from person_voice_prompt import (
    AsyncPromptDispatcher,
    FakeInteractionLock,
    FakeSpeechBackend,
    PersonPromptStateMachine,
    PromptConfig,
    PromptRequest,
    TrackSample,
)


def make_track(
    object_id=1,
    label="person",
    is_valid=True,
    frame_id="base_link",
    x_m=1.2,
    y_m=0.0,
    obs_age_ms=50.0,
    stamp_s=100.0,
    valid_until_s=100.5,
):
    return TrackSample(
        object_id=object_id,
        label=label,
        is_valid=is_valid,
        frame_id=frame_id,
        x_m=x_m,
        y_m=y_m,
        obs_age_ms=obs_age_ms,
        stamp_s=stamp_s,
        valid_until_s=valid_until_s,
    )


class TestPersonPromptStateMachine(unittest.TestCase):
    def setUp(self):
        self.cfg = PromptConfig(enabled=True)
        self.sm = PersonPromptStateMachine(self.cfg)

    def test_default_off_never_triggers(self):
        sm = PersonPromptStateMachine()
        for t in (100.0, 100.2, 100.4, 100.6, 100.8):
            req = sm.update([make_track(stamp_s=t, valid_until_s=t + 0.5)], "base_link", t, t + 0.05)
            self.assertIsNone(req)

    def test_valid_person_triggers_once_after_confirm_duration(self):
        emitted = []
        for t in (100.0, 100.2, 100.4, 100.5, 100.7, 100.9):
            req = self.sm.update([make_track(stamp_s=t, valid_until_s=t + 0.5)], "base_link", t, t + 0.05)
            if req is not None:
                emitted.append((t, req))
        self.assertEqual(len(emitted), 1)
        self.assertAlmostEqual(emitted[0][0], 100.5)
        self.assertEqual(emitted[0][1].object_id, 1)
        self.assertEqual(emitted[0][1].priority, "low")
        self.assertEqual(emitted[0][1].expires_at_s, 101.)

    def test_non_person_and_unknown_stay_silent(self):
        for label in ("chair", "laptop", "box", "unknown", ""):
            sm = PersonPromptStateMachine(self.cfg)
            for t in (100.0, 100.2, 100.4, 100.6):
                req = sm.update(
                    [make_track(label=label, stamp_s=t, valid_until_s=t + 0.5)],
                    "base_link",
                    t,
                    t + 0.05,
                )
                self.assertIsNone(req)

    def test_invalid_frame_and_expired_tracks_stay_silent(self):
        cases = [
            make_track(is_valid=False, stamp_s=100.0, valid_until_s=101.0),
            make_track(frame_id="camera_link", stamp_s=100.0, valid_until_s=101.0),
            make_track(obs_age_ms=800.0, stamp_s=100.0, valid_until_s=101.0),
            make_track(stamp_s=100.0, valid_until_s=100.01),
            make_track(x_m=0.4, stamp_s=100.0, valid_until_s=101.0),
            make_track(x_m=2.5, stamp_s=100.0, valid_until_s=101.0),
            make_track(y_m=0.8, stamp_s=100.0, valid_until_s=101.0),
        ]
        for idx, base in enumerate(cases):
            sm = PersonPromptStateMachine(self.cfg)
            for step in range(4):
                t = 100.0 + step * 0.2
                tr = TrackSample(
                    object_id=idx + 1,
                    label=base.label,
                    is_valid=base.is_valid,
                    frame_id=base.frame_id,
                    x_m=base.x_m,
                    y_m=base.y_m,
                    obs_age_ms=base.obs_age_ms,
                    stamp_s=t,
                    valid_until_s=t - 0.1 if base.valid_until_s < 100.1 else t + 0.5,
                )
                self.assertIsNone(sm.update([tr], "base_link", t, t + 0.05))

    def test_fallback_ttl_when_valid_until_is_zero(self):
        req = None
        for t in (100.0, 100.2, 100.4, 100.6):
            # Stale message relative to now (now - stamp = 0.8s > 0.5s)
            req = self.sm.update([make_track(stamp_s=t, valid_until_s=0.0)], "base_link", t, t + 0.8)
            self.assertIsNone(req)
        for t in (101.0, 101.2, 101.4, 101.6):
            req = self.sm.update([make_track(stamp_s=t, valid_until_s=0.0)], "base_link", t, t + 0.1)
        self.assertIsNotNone(req)

    def test_frame_gap_and_clock_rollback_reset_streak(self):
        self.sm.update([make_track(stamp_s=100.0, valid_until_s=101.0)], "base_link", 100.0, 100.05)
        self.sm.update([make_track(stamp_s=100.3, valid_until_s=101.0)], "base_link", 100.3, 100.35)
        # Gap of 0.8s > max_frame_gap_s (0.4s) resets streak
        self.assertIsNone(
            self.sm.update([make_track(stamp_s=101.1, valid_until_s=102.0)], "base_link", 101.1, 101.15)
        )
        # Clock rollback resets streak
        self.assertIsNone(
            self.sm.update([make_track(stamp_s=100.9, valid_until_s=102.0)], "base_link", 100.9, 100.95)
        )
        self.assertIsNone(
            self.sm.update([make_track(stamp_s=101.2, valid_until_s=102.0)], "base_link", 101.2, 101.25)
        )
        self.assertIsNotNone(
            self.sm.update([make_track(stamp_s=101.4, valid_until_s=102.0)], "base_link", 101.4, 101.45)
        )

    def test_same_id_dedup_and_global_cooldown(self):
        # First person (id=1) triggers at 100.5
        for t in (100.0, 100.25, 100.5):
            req = self.sm.update([make_track(object_id=1, stamp_s=t, valid_until_s=t + 0.5)], "base_link", t, t + 0.05)
        self.assertIsNotNone(req)
        self.assertEqual(req.object_id, 1)

        # Second person (id=2) within 10s global cooldown does NOT trigger
        for t in (102.0, 102.25, 102.5, 102.75):
            self.assertIsNone(
                self.sm.update([make_track(object_id=2, stamp_s=t, valid_until_s=t + 0.5)], "base_link", t, t + 0.05)
            )

        # Same id=1 even after cooldown (>10s) stays deduped
        for t in (112.0, 112.25, 112.5, 112.75):
            self.assertIsNone(
                self.sm.update([make_track(object_id=1, stamp_s=t, valid_until_s=t + 0.5)], "base_link", t, t + 0.05)
            )

        # New id=3 after cooldown triggers once
        emitted = None
        for t in (113.0, 113.25, 113.5):
            r = self.sm.update([make_track(object_id=3, stamp_s=t, valid_until_s=t + 0.5)], "base_link", t, t + 0.05)
            if r is not None:
                emitted = r
        self.assertIsNotNone(emitted)
        self.assertEqual(emitted.object_id, 3)


class TestAsyncPromptDispatcher(unittest.TestCase):
    def test_drops_when_interaction_lock_busy(self):
        lock = FakeInteractionLock(initially_busy=True, owner="guide_narration")
        backend = FakeSpeechBackend()
        disp = AsyncPromptDispatcher(lock=lock, backend=backend, clock=lambda: 10.0)
        req = PromptRequest(object_id=1, text="hello", created_at_s=10.0, expires_at_s=11.0)
        outcome = disp.process_one(req)
        self.assertEqual(outcome, "busy")
        self.assertEqual(disp.dropped_busy, 1)
        self.assertEqual(backend.spoken, [])
        self.assertEqual(lock.holder, "guide_narration")

    def test_drops_expired_before_speaking(self):
        now = [10.0]
        lock = FakeInteractionLock(initially_busy=False)
        backend = FakeSpeechBackend()
        disp = AsyncPromptDispatcher(lock=lock, backend=backend, clock=lambda: now[0])
        req = PromptRequest(object_id=1, text="hello", created_at_s=9.0, expires_at_s=9.9)
        self.assertEqual(disp.process_one(req), "expired")
        self.assertEqual(disp.dropped_expired, 1)
        self.assertEqual(backend.spoken, [])
        self.assertIsNone(lock.holder)

    def test_speaks_and_releases_lock_when_idle(self):
        lock = FakeInteractionLock(initially_busy=False)
        backend = FakeSpeechBackend()
        disp = AsyncPromptDispatcher(lock=lock, backend=backend, clock=lambda: 10.0)
        req = PromptRequest(object_id=2, text="你好", created_at_s=10.0, expires_at_s=11.0)
        self.assertEqual(disp.process_one(req), "spoken")
        self.assertEqual(backend.spoken, ["你好"])
        self.assertIsNone(lock.holder)


class TestGuideClient(unittest.TestCase):
    def setUp(self):
        self.lock = guide.GuideInteractionLock()
        self.backend = guide.GuideSpeechBackend(self.lock, "hello")
        self.request = PromptRequest(1, "hello", 10., 10.4)
        self.dispatcher = AsyncPromptDispatcher(self.lock, self.backend, clock=lambda: 10.)
        self.sock = Mock()
        for p in (patch.object(socket, "SO_PEERCRED", 17, create=True),
                  patch.object(socket, "AF_UNIX", 1, create=True),
                  patch.object(socket, "socket", return_value=self.sock),
                  patch.object(guide, "_same_user", return_value=True)):
            p.start()
            self.addCleanup(p.stop)

    def test_busy_unavailable_or_timeout_drops(self):
        for response in (b"B", b"", socket.timeout(), ConnectionRefusedError()):
            self.sock.recv.side_effect = [response]
            self.assertEqual(self.dispatcher.process_one(self.request), "busy")
            self.assertIsNone(self.lock.connection)
        self.sock.sendall.assert_not_called()

    def test_deadline_after_lock(self):
        self.sock.recv.return_value = b"L"
        self.dispatcher._clock = Mock(side_effect=[10., 10.4])
        self.assertEqual(self.dispatcher.process_one(self.request), "expired")
        self.sock.sendall.assert_not_called()
        self.sock.close.assert_called_once()

    def test_tts_timeout_then_success(self):
        self.sock.recv.side_effect = [b"L", socket.timeout(), b"L", b"S"]
        self.assertEqual(self.dispatcher.process_one(self.request), "backend_failed")
        self.assertEqual(self.dispatcher.process_one(self.request), "spoken")
        self.assertEqual(self.sock.sendall.call_args.args[0][8:], b"hello\n")
        self.assertEqual(self.sock.close.call_count, 2)
        self.assertIsNone(self.lock.connection)
        self.assertEqual(self.dispatcher.spoken_count, 1)


class TestVoiceHost(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.app = SimpleNamespace(
            interaction_lock=asyncio.Lock(), speaking=False, listening_speech=False,
            turn_task=None, preview_task=None, greeting_task=None, pending_preview_text="",
            barge_in_progress=False, stop_event=asyncio.Event(), played_pcm_bytes=0,
            _play_tts_wav=AsyncMock())

    async def request(self, ttl=.4, phrase=b"hello\n", text="hello"):
        reader = asyncio.StreamReader()
        reader.feed_data(struct.pack("!d", time.monotonic() + ttl) + phrase)
        writer = Mock(drain=AsyncMock())
        await guide.serve_prompt(self.app, reader, writer, text)
        writer.close.assert_called_once()
        return b"".join(c.args[0] for c in writer.write.call_args_list)

    def configure_clip(self):
        self.app.last_spoken_text = "previous"
        self.app.config = SimpleNamespace(tts_sample_rate=24000, echo_guard_ms=100)
        self.app.audio = SimpleNamespace(play_guarded=AsyncMock(return_value=2400))
        self.app.nav_alert = SimpleNamespace(
            mode="play", timing_validated=True, drain=AsyncMock(),
            assets=Mock(), policy=SimpleNamespace(kind=None, pending=None, active=None,
                                                  config=SimpleNamespace(short_clip_seconds=2)))
        self.app.nav_alert.assets.load.return_value = (guide.OBSTRUCTED_TEXT, bytes(4800))
        return self.app.nav_alert

    async def clip_request(self):
        text = PromptConfig().prompt_text
        self.assertEqual(text, "请让一下，谢谢。")
        return await self.request(text=text, phrase=(text + "\n").encode())

    async def test_existing_clip_uses_host_audio_under_lock(self):
        nav = self.configure_clip()
        async def play(chunk, guard):
            self.assertTrue(self.app.interaction_lock.locked())
            self.assertTrue(guard())
            return len(chunk)
        self.app.audio.play_guarded.side_effect = play
        self.assertEqual(await self.clip_request(), b"LS")
        nav.assets.load.assert_called_once_with("obstructed")
        self.assertEqual(self.app.audio.play_guarded.await_count, 2)
        self.assertEqual(nav.drain.await_count, 2)
        self.assertEqual(self.app.last_spoken_text, "previous")
        self.assertEqual(self.app.played_pcm_bytes, 0)
        self.assertFalse(self.app.interaction_lock.locked())
        self.app._play_tts_wav.assert_not_awaited()

    async def test_clip_unavailable_silent(self):
        self.assertEqual(await self.clip_request(), b"LD")
        nav = self.configure_clip()
        nav.mode = "observe"
        self.assertEqual(await self.clip_request(), b"LD")
        nav.mode, nav.timing_validated = "play", False
        self.assertEqual(await self.clip_request(), b"LD")
        nav.timing_validated = True
        nav.assets.load.return_value = ("other", bytes(400))
        self.assertEqual(await self.clip_request(), b"LD")
        nav.assets.load.side_effect = OSError("missing wav")
        self.assertNotIn(b"S", await self.clip_request())
        self.app.audio.play_guarded.assert_not_awaited()
        self.app._play_tts_wav.assert_not_awaited()
        self.assertFalse(self.app.interaction_lock.locked())

    async def test_partial_handshake_is_logged_and_closed(self):
        reader = asyncio.StreamReader()
        reader.feed_data(b'private')
        reader.feed_eof()
        writer = Mock()
        with self.assertLogs(guide.__name__, level='WARNING') as logs:
            await guide.serve_prompt(self.app, reader, writer, guide.OBSTRUCTED_TEXT)
        self.assertIn('IncompleteReadError', logs.output[0])
        self.assertNotIn('private', logs.output[0])
        writer.close.assert_called_once_with()
        self.assertFalse(self.app.interaction_lock.locked())

    async def test_unexpected_host_failure_propagates_and_closes(self):
        writer = Mock()
        with patch.object(guide, '_lease', AsyncMock(side_effect=RuntimeError('host'))):
            with self.assertRaisesRegex(RuntimeError, 'host'):
                await guide.serve_prompt(self.app, Mock(), writer, guide.OBSTRUCTED_TEXT)
        writer.close.assert_called_once_with()
        writer.write.assert_not_called()

    async def test_confirmation_only_covers_one_clip(self):
        import hashlib
        nav = self.configure_clip()
        nav.timing_validated = False
        self.app.person_confirmed_pcm = hashlib.sha256(bytes(4800)).hexdigest()
        self.assertEqual(await self.clip_request(), b'LS')
        self.assertFalse(nav.timing_validated)
        nav.assets.load.return_value = (guide.OBSTRUCTED_TEXT, bytes(4802))
        self.assertEqual(await self.clip_request(), b'LD')
        self.assertEqual(self.app.audio.play_guarded.await_count, 2)

    async def test_clip_yields_to_tour_and_navigation(self):
        nav = self.configure_clip()
        self.app.speaking = True
        self.assertEqual(await self.clip_request(), b"B")
        self.app.speaking = False
        nav.policy.pending = object()
        self.assertEqual(await self.clip_request(), b"LD")
        nav.policy.pending = None
        def busy():
            nav.policy.kind = "obstructed"
        nav.drain.side_effect = busy
        self.assertEqual(await self.clip_request(), b"LD")
        self.app.audio.play_guarded.assert_not_awaited()
        self.app._play_tts_wav.assert_not_awaited()

    async def test_clip_deadline_after_asset_load(self):
        nav = self.configure_clip()
        nav.drain.side_effect = lambda: None
        text = guide.OBSTRUCTED_TEXT
        with patch.object(guide, "time", Mock(monotonic=Mock(side_effect=[time.monotonic(), time.monotonic()+2]))):
            self.assertEqual(await self.request(text=text, phrase=(text+"\n").encode()), b"LD")
        self.app.audio.play_guarded.assert_not_awaited()
        self.assertFalse(self.app.speaking)

    async def test_clip_loses_device_guard(self):
        self.configure_clip()
        self.app.audio.play_guarded.return_value = 0
        self.assertEqual(await self.clip_request(), b"LD")
        self.assertFalse(self.app.speaking)
        self.assertFalse(self.app.interaction_lock.locked())

    async def test_disabled_and_busy_never_preempt(self):
        self.assertIsNone(await guide.start_prompt_server(self.app, "hello"))
        async with self.app.interaction_lock:
            self.assertEqual(await self.request(), b"B")
            self.assertTrue(self.app.interaction_lock.locked())
        self.app.preview_task = Mock()
        self.app.preview_task.done.return_value = False
        self.assertEqual(await self.request(), b"B")
        self.app._play_tts_wav.assert_not_awaited()

    async def test_expired_or_unapproved_phrase(self):
        self.assertEqual(await self.request(ttl=-.01), b"LD")
        self.assertEqual(await self.request(phrase=b"another\n"), b"LD")
        self.app._play_tts_wav.assert_not_awaited()
        self.assertFalse(self.app.interaction_lock.locked())

    async def test_pending_guide_waiter_wins(self):
        lock = self.app.interaction_lock
        await lock.acquire()
        waiter = asyncio.create_task(lock.acquire())
        await asyncio.sleep(0)
        lock.release()
        self.assertFalse(lock.locked())
        self.assertEqual(await guide._lease(self.app, None, None, "hello"), b"B")
        await waiter
        lock.release()

    async def test_reentrant_owner_plays_on_same_task(self):
        class Reentrant:
            def __init__(self):
                self._lock = asyncio.Lock()
                self.owner = None
                self.depth = 0

            def locked(self):
                return self._lock.locked()

            async def __aenter__(self):
                if self.owner is None:
                    await self._lock.acquire()
                    self.owner = asyncio.current_task()
                if self.owner is not asyncio.current_task():
                    raise RuntimeError("different task")
                self.depth += 1

            async def __aexit__(self, *args):
                self.depth -= 1
                if not self.depth:
                    self.owner = None
                    self._lock.release()

        async def play(text):
            async with self.app.interaction_lock:
                self.assertEqual(self.app.interaction_lock.depth, 2)
                self.app.played_pcm_bytes += 1
        self.app.interaction_lock = Reentrant()
        self.app._play_tts_wav.side_effect = play
        self.assertEqual(await self.request(), b"LS")
        self.assertIsNone(self.app.interaction_lock.owner)

    async def test_play_under_lock_release_after_pcm(self):
        async def play(text):
            self.assertTrue(self.app.interaction_lock.locked())
            self.assertTrue(self.app.speaking)
            self.app.played_pcm_bytes += 4800
        self.app._play_tts_wav.side_effect = play
        self.assertEqual(await self.request(), b"LS")
        self.app._play_tts_wav.assert_awaited_once_with("hello")
        self.assertFalse(self.app.interaction_lock.locked())
        self.assertFalse(self.app.speaking)

    async def test_tts_failure_timeout_or_empty_pcm(self):
        self.assertEqual(await self.request(), b"LD")
        self.app._play_tts_wav.side_effect = RuntimeError("offline")
        self.assertEqual(await self.request(), b"L")
        self.app._play_tts_wav.side_effect = slow_play
        with patch.object(guide, "PLAY_TIMEOUT", .05):
            self.assertEqual(await self.request(), b"L")
        self.assertFalse(self.app.interaction_lock.locked())
        self.assertFalse(self.app.speaking)


async def slow_play(text):
    await asyncio.sleep(10.)


if __name__ == "__main__":
    unittest.main()
