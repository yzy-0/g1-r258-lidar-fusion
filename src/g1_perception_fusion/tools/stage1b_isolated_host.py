#!/usr/bin/env python3
"""Minimal isolated Stage 1B voice host for explicit on-demand operation on G1.

Starts ONLY the same-UID Unix IPC listener (`g1.person_voice_prompt.v1`) and
Unitree PCM output using the verified copy-host classes, without starting full
guide, gesture, or navigation alert services. Keeps
`NAV_ALERT_BOUNDARY_TIMING_VALIDATED=0` and cleanly releases all locks/sockets
on SIGTERM/SIGINT.
"""

from __future__ import annotations

import asyncio
import fcntl
import os
import signal
import subprocess
import sys
import types
from pathlib import Path


def _require_copy_root() -> Path:
    root = Path(
        os.environ.get(
            "STAGE1B_COPY_HOST_ROOT",
            str(Path.home() / "ros_pkg_delivery (copy)" / "nav_alert_delivery"),
        )
    )
    if not root.is_dir():
        raise SystemExit(f"copy voice host directory not found: {root}")
    return root


def _verify_native_voice_inactive() -> None:
    proc = subprocess.run(
        ["systemctl", "is-active", "unilan-native-voice"],
        capture_output=True,
        text=True,
        check=False,
    )
    state = proc.stdout.strip()
    if state != "inactive":
        raise SystemExit(
            f"refusing to start isolated Stage 1B host: unilan-native-voice is '{state}' (expected 'inactive')"
        )


async def _serve(root: Path) -> None:
    os.chdir(root)
    sys.path.insert(0, str(root / "delivery_tools"))
    sys.path.insert(0, str(root))

    import voice_stack  # type: ignore
    from delivery_tools.audio_acceptance import exclusive_output, ROOT  # type: ignore
    from app.voice_runtime.robot_voice import SoundDeviceFrontend, RobotVoiceApplication  # type: ignore
    from app.voice_runtime.unitree_audio import UnitreePCMOutput  # type: ignore
    from app.voice_runtime.nav_alert_integration import NavigationAlertRuntime  # type: ignore
    from nav_blockage_alert.sentences import ReentrantAsyncLock  # type: ignore

    lock_path = root / "state" / "audio-test-supervisor.lock"
    sup_fd = os.open(str(lock_path), os.O_RDWR | os.O_NOFOLLOW)
    try:
        fcntl.flock(sup_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(sup_fd)
        raise SystemExit(f"audio supervisor lock busy: {exc}") from None

    _owner = exclusive_output()
    os.environ["PERSON_VOICE_PROMPT_ENABLED"] = "1"
    env = voice_stack.environment(True)
    for name in (
        "PERSON_VOICE_PROMPT_ENABLED",
        "PERSON_VOICE_CONFIRMED_PCM",
        "NAV_ALERT_BOUNDARY_TIMING_VALIDATED",
        "NAV_ALERT_AUDIO_TEST",
        "NAV_ALERT_ENABLED",
        "NAV_ALERT_MODE",
    ):
        os.environ[name] = env[name]
    os.environ.update(
        VOICE_OUTPUT_TRANSPORT="unitree",
        NAV_ALERT_SOCKET=str(ROOT / "state" / "navigation-alert.sock"),
        NAV_ALERT_ASSET_DIR=str(ROOT / "data" / "nav-alert-audio"),
    )

    cfg = types.SimpleNamespace(
        sample_rate=16000,
        tts_sample_rate=24000,
        playback_speed=1.0,
        voice_provider="doubao",
        echo_guard_ms=500,
    )
    audio = SoundDeviceFrontend(cfg)
    audio.unitree_output = True
    audio.output_rate = 16000

    host = object.__new__(RobotVoiceApplication)
    vars(host).update(
        config=cfg,
        audio=audio,
        interaction_lock=ReentrantAsyncLock(),
        speaking=False,
        stop_event=asyncio.Event(),
        last_spoken_text="",
        listening_speech=False,
        turn_task=None,
        preview_task=None,
        greeting_task=None,
        pending_preview_text="",
        barge_in_progress=False,
    )
    nav = NavigationAlertRuntime(host)
    host.nav_alert = nav
    if nav.timing_validated:
        os.close(sup_fd)
        raise SystemExit("safety invariant violated: NAV_ALERT_BOUNDARY_TIMING_VALIDATED must remain 0")

    net_iface = os.environ.get("STAGE1B_UNITREE_IFACE", "eth0")
    out = await asyncio.to_thread(UnitreePCMOutput, net_iface)
    audio.output_stream = out
    await asyncio.to_thread(out.start)

    stop_sig = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop_sig.set)
        except NotImplementedError:
            pass

    try:
        await host._start_person_prompt()
        if "g1.person_voice_prompt.v1" not in Path("/proc/net/unix").read_text(encoding="utf-8", errors="ignore"):
            raise SystemExit("failed to bind g1.person_voice_prompt.v1 Unix socket")
        print("STAGE1B_HOST_READY", flush=True)
        await stop_sig.wait()
    finally:
        await host._stop_person_prompt()
        os.environ["PERSON_VOICE_PROMPT_ENABLED"] = "0"
        close_fn = getattr(out, "close", None) or getattr(out, "stop", None)
        if callable(close_fn):
            try:
                await asyncio.to_thread(close_fn)
            except Exception:
                pass
        try:
            fcntl.flock(sup_fd, fcntl.LOCK_UN)
        finally:
            os.close(sup_fd)
        print("STAGE1B_HOST_STOPPED", flush=True)


def main() -> int:
    _verify_native_voice_inactive()
    root = _require_copy_root()
    asyncio.run(_serve(root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
