import sys
from pathlib import Path
import unittest

TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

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


if __name__ == "__main__":
    unittest.main()