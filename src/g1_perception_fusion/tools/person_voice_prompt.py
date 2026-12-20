#!/usr/bin/env python3
"""Standalone, default-off pluggable person voice prompt module.

Subscribes to ``TrackedObject3DArray`` (default ``/perception/tracked_objects_3d``)
and emits a low-priority, expiring voice prompt only when a fresh, valid
``person`` track remains inside the forward corridor for a continuous duration.

Safety & arbitration guarantees:
- Disabled by default (``enabled=False``).
- Never alters obstacle avoidance or navigation outputs.
- Non-person, unknown, invalid, expired, non-``base_link``, or offline inputs
  produce silence.
- Asynchronous low-priority delivery attempts a non-blocking atomic acquire on
  the pluggable ``InteractionLock``; if busy, the prompt is dropped rather than
  preempting active narration.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import queue
import threading
import time
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Tuple

from guide_prompt_adapter import GuideInteractionLock, GuideSpeechBackend, OBSTRUCTED_TEXT


DEFAULT_TOPIC = "/perception/tracked_objects_3d"
DEFAULT_FRAME_ID = "base_link"
DEFAULT_PROMPT_TEXT = OBSTRUCTED_TEXT


@dataclass(frozen=True)
class PromptConfig:
    enabled: bool = False
    topic: str = DEFAULT_TOPIC
    frame_id: str = DEFAULT_FRAME_ID
    target_label: str = "person"
    x_min_m: float = 0.6
    x_max_m: float = 2.2
    y_abs_max_m: float = 0.6
    confirm_duration_s: float = 0.5
    max_frame_gap_s: float = 0.4
    max_obs_age_ms: float = 500.0
    max_msg_age_s: float = 0.5
    fallback_ttl_s: float = 0.5
    global_cooldown_s: float = 10.0
    request_ttl_s: float = 1.0
    max_queue_size: int = 1
    prompt_text: str = DEFAULT_PROMPT_TEXT


@dataclass(frozen=True)
class TrackSample:
    """Lightweight representation matching ``g1_perception_msgs/TrackedObject3D``."""

    object_id: int
    label: str
    is_valid: bool
    frame_id: str
    x_m: float
    y_m: float
    obs_age_ms: float
    stamp_s: float
    valid_until_s: float = 0.0
    score: float = 0.0


@dataclass(frozen=True)
class PromptRequest:
    object_id: int
    text: str
    created_at_s: float
    expires_at_s: float
    priority: str = "low"


class InteractionLock(Protocol):
    """Non-blocking atomic lock interface compatible with guide narration arbitration."""

    def try_acquire(self, owner: str) -> bool:
        ...

    def release(self, owner: str) -> None:
        ...


class SpeechBackend(Protocol):
    def speak(self, text: str) -> bool:
        ...


class FakeInteractionLock:
    """In-memory non-blocking atomic lock for offline tests."""

    def __init__(self, initially_busy: bool = False, owner: str = "guide_narration") -> None:
        self._guard = threading.Lock()
        self._holder: Optional[str] = owner if initially_busy else None

    def try_acquire(self, owner: str) -> bool:
        with self._guard:
            if self._holder is not None:
                return False
            self._holder = owner
            return True

    def release(self, owner: str) -> None:
        with self._guard:
            if self._holder == owner:
                self._holder = None

    def force_busy(self, owner: str = "guide_narration") -> None:
        with self._guard:
            self._holder = owner

    def force_idle(self) -> None:
        with self._guard:
            self._holder = None

    @property
    def holder(self) -> Optional[str]:
        with self._guard:
            return self._holder


class FakeSpeechBackend:
    """Records spoken utterances without touching real audio devices."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self.spoken: List[str] = []

    def speak(self, text: str) -> bool:
        with self._guard:
            self.spoken.append(text)
        return True


def _is_finite(value: float) -> bool:
    return math.isfinite(value)


class PersonPromptStateMachine:
    """Deterministic per-ID confirmation, deduplication, and cooldown tracker."""

    def __init__(self, config: PromptConfig = PromptConfig()) -> None:
        self.config = config
        self._last_msg_stamp_s: Optional[float] = None
        self._streak_start_s: Dict[int, float] = {}
        self._prompted_ids: set[int] = set()
        self._last_prompt_s: Optional[float] = None

    def reset_streaks(self) -> None:
        self._streak_start_s.clear()

    def _is_fresh_and_valid(self, track: TrackSample, msg_stamp_s: float, now_s: float) -> bool:
        cfg = self.config
        if not track.is_valid:
            return False
        if track.frame_id != cfg.frame_id:
            return False
        if track.label != cfg.target_label:
            return False
        if not (
            _is_finite(track.x_m)
            and _is_finite(track.y_m)
            and _is_finite(track.obs_age_ms)
            and _is_finite(track.stamp_s)
            and _is_finite(track.valid_until_s)
        ):
            return False
        if track.obs_age_ms < 0.0 or track.obs_age_ms > cfg.max_obs_age_ms:
            return False
        if now_s - msg_stamp_s > cfg.max_msg_age_s or msg_stamp_s - now_s > cfg.max_msg_age_s:
            return False
        if track.valid_until_s < 0:
            return False
        if track.valid_until_s > 0.0:
            if now_s >= track.valid_until_s:
                return False
        else:
            if now_s >= msg_stamp_s + cfg.fallback_ttl_s:
                return False
        if not (cfg.x_min_m <= track.x_m <= cfg.x_max_m):
            return False
        if abs(track.y_m) > cfg.y_abs_max_m:
            return False
        return True

    def update(
        self,
        tracks: Sequence[TrackSample],
        msg_frame_id: str,
        msg_stamp_s: float,
        now_s: float,
    ) -> Optional[PromptRequest]:
        cfg = self.config
        if not cfg.enabled:
            self.reset_streaks()
            return None
        if msg_frame_id != cfg.frame_id or not _is_finite(msg_stamp_s) or not _is_finite(now_s):
            self.reset_streaks()
            return None
        if now_s - msg_stamp_s > cfg.max_msg_age_s or msg_stamp_s - now_s > cfg.max_msg_age_s:
            self.reset_streaks()
            return None

        # Clock rollback or frame gap clears all active streaks.
        if self._last_msg_stamp_s is not None:
            dt = msg_stamp_s - self._last_msg_stamp_s
            if dt <= 0.0 or dt > cfg.max_frame_gap_s:
                self.reset_streaks()
        self._last_msg_stamp_s = msg_stamp_s

        deadlines: Dict[int, float] = {}
        for track in tracks:
            if self._is_fresh_and_valid(track, msg_stamp_s, now_s):
                until = track.valid_until_s or msg_stamp_s + cfg.fallback_ttl_s
                deadlines[track.object_id] = min(until, deadlines.get(track.object_id, until))

        qualifying_set = set(deadlines)
        # Drop streaks for tracks no longer qualifying in this frame.
        for obj_id in list(self._streak_start_s.keys()):
            if obj_id not in qualifying_set:
                del self._streak_start_s[obj_id]

        in_cooldown = (
            self._last_prompt_s is not None
            and (now_s - self._last_prompt_s) < cfg.global_cooldown_s
        )
        # Handle rollback against cooldown timestamp defensively.
        if self._last_prompt_s is not None and now_s < self._last_prompt_s:
            in_cooldown = True

        emitted: Optional[PromptRequest] = None
        for obj_id in sorted(qualifying_set):
            if obj_id in self._prompted_ids:
                continue
            start_s = self._streak_start_s.setdefault(obj_id, msg_stamp_s)
            if emitted is None and not in_cooldown and (msg_stamp_s - start_s) >= cfg.confirm_duration_s:
                self._prompted_ids.add(obj_id)
                self._last_prompt_s = now_s
                emitted = PromptRequest(
                    object_id=obj_id,
                    text=cfg.prompt_text,
                    created_at_s=now_s,
                    expires_at_s=min(now_s + cfg.request_ttl_s, deadlines[obj_id],
                                     msg_stamp_s + cfg.max_msg_age_s),
                    priority="low",
                )
        return emitted


class AsyncPromptDispatcher:
    """Low-priority expiring dispatcher guarded by non-blocking ``InteractionLock``."""

    OWNER = "person_voice_prompt"

    def __init__(
        self,
        lock: InteractionLock,
        backend: SpeechBackend,
        clock: Callable[[], float] = time.monotonic,
        max_queue_size: int = 1,
    ) -> None:
        self._lock = lock
        self._backend = backend
        self._clock = clock
        self._queue: queue.Queue[Optional[PromptRequest]] = queue.Queue(maxsize=max_queue_size)
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self.dropped_busy = 0
        self.dropped_expired = 0
        self.dropped_queue_full = 0
        self.spoken_count = 0

    def start(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(target=self._run, name="person-voice-dispatcher", daemon=True)
        self._worker.start()

    def stop(self, timeout_s: float = 1.0) -> None:
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._worker is not None:
            self._worker.join(timeout=timeout_s)

    def submit(self, request: PromptRequest) -> bool:
        try:
            self._queue.put_nowait(request)
            return True
        except queue.Full:
            self.dropped_queue_full += 1
            return False

    def process_one(self, request: PromptRequest) -> str:
        """Attempt to deliver one request synchronously. Returns outcome tag."""
        now_s = self._clock()
        if not request.created_at_s <= now_s < request.expires_at_s:
            self.dropped_expired += 1
            return "expired"
        if not self._lock.try_acquire(self.OWNER):
            self.dropped_busy += 1
            return "busy"
        try:
            # Re-verify expiry after acquiring the lock.
            base = time.monotonic()
            now = self._clock()
            if not now_s <= now < request.expires_at_s:
                self.dropped_expired += 1
                return "expired"
            if isinstance(self._backend, GuideSpeechBackend):
                self._backend.set_deadline(base + (request.expires_at_s - now))
            ok = self._backend.speak(request.text)
            if ok:
                self.spoken_count += 1
                return "spoken"
            return "backend_failed"
        except (OSError, RuntimeError):
            return "backend_failed"
        finally:
            self._lock.release(self.OWNER)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                continue
            self.process_one(item)


def _ros_msg_to_tracks(msg: object) -> Tuple[str, float, List[TrackSample]]:
    header = getattr(msg, "header")
    msg_frame_id = str(header.frame_id)
    msg_stamp_s = float(header.stamp.to_sec())
    tracks: List[TrackSample] = []
    for obj in getattr(msg, "objects", ()):
        obj_header = getattr(obj, "header", header)
        pos = obj.pose.position
        tracks.append(
            TrackSample(
                object_id=int(obj.id),
                label=str(obj.label),
                is_valid=bool(obj.is_valid),
                frame_id=str(obj_header.frame_id) if obj_header.frame_id else msg_frame_id,
                x_m=float(pos.x),
                y_m=float(pos.y),
                obs_age_ms=float(obj.obs_age_ms),
                stamp_s=float(obj_header.stamp.to_sec()),
                valid_until_s=float(obj.valid_until.to_sec()),
                score=float(obj.score),
            )
        )
    return msg_frame_id, msg_stamp_s, tracks


def main() -> None:
    """Use ~enabled:=true and ~backend:=guide only with the opt-in voice host."""
    import rospy
    from g1_perception_msgs.msg import TrackedObject3DArray

    rospy.init_node("person_voice_prompt_node", anonymous=False)
    config = PromptConfig(
        enabled=rospy.get_param("~enabled", False) is True,
        topic=str(rospy.get_param("~topic", DEFAULT_TOPIC)),
        frame_id=str(rospy.get_param("~frame_id", DEFAULT_FRAME_ID)),
        x_min_m=float(rospy.get_param("~x_min_m", 0.6)),
        x_max_m=float(rospy.get_param("~x_max_m", 2.2)),
        y_abs_max_m=float(rospy.get_param("~y_abs_max_m", 0.6)),
        confirm_duration_s=float(rospy.get_param("~confirm_duration_s", 0.5)),
        global_cooldown_s=float(rospy.get_param("~global_cooldown_s", 10.0)),
        prompt_text=str(rospy.get_param("~prompt_text", DEFAULT_PROMPT_TEXT)),
    )
    if not config.enabled:
        rospy.loginfo("person_voice_prompt_node disabled by default (~enabled:=false); staying silent.")
        rospy.spin()
        return

    mode = rospy.get_param("~backend", "fake")
    if mode == "guide" and not rospy.get_param("/use_sim_time", False):
        lock = GuideInteractionLock()
        backend = GuideSpeechBackend(lock, config.prompt_text)
    elif mode == "fake":
        lock, backend = FakeInteractionLock(), FakeSpeechBackend()
    else:
        rospy.logerr("Unsupported voice backend or simulated clock. Staying silent.")
        return
    machine = PersonPromptStateMachine(config)
    dispatcher = AsyncPromptDispatcher(
        lock=lock,
        backend=backend,
        clock=lambda: rospy.Time.now().to_sec(),
        max_queue_size=config.max_queue_size,
    )
    dispatcher.start()

    def _on_tracks(msg: TrackedObject3DArray) -> None:
        msg_frame_id, msg_stamp_s, tracks = _ros_msg_to_tracks(msg)
        req = machine.update(tracks, msg_frame_id, msg_stamp_s, rospy.Time.now().to_sec())
        if req is not None:
            dispatcher.submit(req)

    rospy.Subscriber(config.topic, TrackedObject3DArray, _on_tracks, queue_size=5)
    try:
        rospy.spin()
    finally:
        dispatcher.stop()


if __name__ == "__main__":
    main()
