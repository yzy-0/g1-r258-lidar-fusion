#!/usr/bin/env python3
"""TASK-026 phase-1 SHADOW person-follow node.

Pure-Python state machine / odometry interpolation / point-cloud clearance proxy
plus a very thin ROS1 wrapper.  The only publishers this file is allowed to
create are under ``/person_follow/``.  Phase 1 requires ``dry_run`` to be True
and never creates a publisher for any real navigation, braking, voice, or
control topic.

The point-cloud guard is a *proxy*: it checks nearest-point proximity to the
flattened ``/map_pointcloud`` in map XY and is NOT a GridMap occupancy,
inflation, unknown-space, or footprint query.  It is for offline/shadow
evidence only.

Run with e.g.::

    python3 person_follow_goal_node.py __name:=person_follow_goal_node \\
        _enabled:=true _dry_run:=true

The pure core has no ROS imports and is importable on any platform.
"""

from __future__ import annotations

import json
import math
import threading
from bisect import bisect_left
from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

try:
    import numpy as _np
except Exception:  # optional acceleration; pure-Python fallback stays available
    _np = None

SHADOW_TOPIC_PREFIX = "/person_follow/"
DEFAULT_GOAL_SHADOW_TOPIC = "/person_follow/goal_shadow"
DEFAULT_STATUS_TOPIC = "/person_follow/status"
DEFAULT_COMMAND_TOPIC = "/person_follow/command"
GUARD_KIND = "pointcloud_proxy"
COMMANDS = ("arm", "relock", "cancel", "disarm")
MAP_NEGATIVE_JITTER_S = 0.005

# States
IDLE = "IDLE"
ARMED = "ARMED"
ENROLLED = "ENROLLED"
FOLLOWING = "FOLLOWING"
HOLD = "HOLD"
COASTING_CORNER = "COASTING_CORNER"
CANCEL_MANUAL = "CANCEL_MANUAL"
CANCEL_TOO_CLOSE = "CANCEL_TOO_CLOSE"
CANCEL_LOST = "CANCEL_LOST"
CANCEL_AMBIGUOUS = "CANCEL_AMBIGUOUS"
CANCEL_FAR = "CANCEL_FAR"
CANCEL_STALE = "CANCEL_STALE"
CANCEL_BLOCKED = "CANCEL_BLOCKED"
LOCKED_STATES = (ENROLLED, FOLLOWING, HOLD, COASTING_CORNER)
CANCEL_STATES = (
    CANCEL_MANUAL,
    CANCEL_TOO_CLOSE,
    CANCEL_LOST,
    CANCEL_AMBIGUOUS,
    CANCEL_FAR,
    CANCEL_STALE,
    CANCEL_BLOCKED,
)


def validate_shadow_topic(topic: str) -> str:
    """Return ``topic`` iff it is safely inside the shadow-only prefix."""
    if not isinstance(topic, str) or not topic.startswith(SHADOW_TOPIC_PREFIX):
        raise ValueError("phase-1 output topic must start with %s: %r" % (SHADOW_TOPIC_PREFIX, topic))
    if topic == SHADOW_TOPIC_PREFIX or any(ch.isspace() for ch in topic):
        raise ValueError("invalid shadow topic: %r" % (topic,))
    return topic


def _finite(value: object) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _finite_or_none(value: Optional[float]) -> Optional[float]:
    if value is None or not _finite(value):
        return None
    return float(value)


@dataclass(frozen=True)
class PersonFollowConfig:
    """All numeric parameters are validated before a core is created."""

    enabled: bool = False
    dry_run: bool = True

    # Enrollment placeholder (phase 1 only).
    enroll_x_min_m: float = 1.2
    enroll_x_max_m: float = 2.2
    enroll_y_abs_max_m: float = 0.5
    confirm_duration_s: float = 1.0
    enroll_max_frame_gap_s: float = 0.25

    # Freshness / loss / ambiguity / distance zones.
    frame_max_age_s: float = 0.25
    lost_timeout_s: float = 0.3
    counterfactual_lost_timeout_s: float = 0.5
    auto_rearm_after_lost: bool = False
    auto_rearm_delay_s: float = 0.5
    ambiguity_radius_m: float = 0.6
    too_close_m: float = 1.1
    hold_max_m: float = 1.6
    follow_max_m: float = 3.5

    # Goal point / throttle.
    goal_offset_m: float = 1.5
    goal_min_displacement_m: float = 1.0
    goal_min_interval_s: float = 1.0
    # TASK-029.1: optional minimum robot->goal separation.  Default 0.0 keeps
    # the original phase-1 / S1 baseline exactly unchanged.  The live ctl
    # passes 0.65 so a rejected too-short first shadow cannot become last_goal.
    min_goal_from_robot_m: float = 0.0

    # Odom interpolation limits.
    odom_history_s: float = 2.0
    odom_max_nearest_dt_s: float = 0.05
    odom_max_bracket_gap_s: float = 0.20
    odom_stale_timeout_s: float = 0.25

    # Point-cloud clearance proxy and fallback geometry.
    map_max_age_s: float = 0.25
    min_clearance_m: float = 0.25
    fallback_robot_margin_m: float = 0.45
    fallback_min_person_distance_m: float = 1.1
    fallback_step_m: float = 0.04
    lateral_fallback_enabled: bool = False
    blocked_hold_instead_of_cancel: bool = False

    # TASK-030 (PROP-005 Stage A): sanitized breadcrumb trail following.
    # Default False preserves all phase-1 / S1-S2 baseline parity tests.
    trail_following_enabled: bool = False
    trail_min_step_m: float = 0.12
    trail_max_step_m: float = 0.60
    trail_max_speed_mps: float = 2.5
    trail_flyer_confirm_frames: int = 2
    trail_flyer_cluster_radius_m: float = 0.25
    trail_entry_min_clearance_m: float = 0.0
    trail_odom_jump_reset_m: float = 0.15
    trail_loop_prune_radius_m: float = 0.35
    trail_behind_robot_margin_m: float = 0.40
    trail_max_length_m: float = 6.0

    # TASK-032 (PROP-005 Stage C): bounded corner coasting & controlled re-capture.
    # Both default False so all phase-1/A/B tests and default behavior are unchanged.
    corner_coasting_enabled: bool = False
    corner_coast_enter_s: float = 0.25
    corner_edge_bearing_deg: float = 20.0
    corner_min_trail_ahead_m: float = 0.35
    corner_coast_max_duration_s: float = 2.5
    corner_coast_max_dist_m: float = 1.4
    corner_coast_end_tol_m: float = 0.35
    coast_spatial_reacquire_enabled: bool = False
    coast_reacquire_confirm_frames: int = 3
    coast_reacquire_min_span_s: float = 0.15
    coast_reacquire_ambiguity_radius_m: float = 1.5
    coast_oncoming_speed_mps: float = 0.35

    # Status publication (node layer uses this; core ignores it).
    status_period_s: float = 0.2

    def validate(self) -> None:
        if self.dry_run is not True:
            raise ValueError("phase-1 requires dry_run is True (strictly)")
        numeric_positive = (
            "confirm_duration_s", "enroll_max_frame_gap_s", "frame_max_age_s",
            "lost_timeout_s", "counterfactual_lost_timeout_s", "ambiguity_radius_m",
            "too_close_m", "hold_max_m", "follow_max_m", "goal_offset_m",
            "goal_min_displacement_m", "goal_min_interval_s", "odom_history_s",
            "odom_max_nearest_dt_s", "odom_max_bracket_gap_s", "odom_stale_timeout_s",
            "map_max_age_s", "min_clearance_m", "fallback_robot_margin_m",
            "fallback_min_person_distance_m", "fallback_step_m", "status_period_s",
        )
        for name in numeric_positive:
            if not _finite(getattr(self, name)) or float(getattr(self, name)) <= 0.0:
                raise ValueError("invalid %s" % name)
        for name in ("enroll_x_min_m", "enroll_x_max_m", "enroll_y_abs_max_m"):
            if not _finite(getattr(self, name)):
                raise ValueError("invalid %s" % name)
        if not (0.0 < self.too_close_m < self.hold_max_m < self.follow_max_m):
            raise ValueError("distance thresholds must satisfy too_close < hold_max < follow_max")
        if not (0.0 < self.enroll_x_min_m <= self.enroll_x_max_m):
            raise ValueError("invalid enrollment X range")
        if self.enroll_x_min_m < self.too_close_m:
            raise ValueError("enrollment X range must not overlap the too-close zone")
        if self.odom_history_s < self.odom_max_bracket_gap_s:
            raise ValueError("odom_history_s must cover odom_max_bracket_gap_s")
        if self.counterfactual_lost_timeout_s <= self.lost_timeout_s:
            raise ValueError("counterfactual timeout must exceed lost_timeout_s")
        if self.auto_rearm_after_lost is not True and self.auto_rearm_after_lost is not False:
            raise ValueError("invalid auto_rearm_after_lost")
        if not _finite(self.auto_rearm_delay_s) or float(self.auto_rearm_delay_s) < 0.0:
            raise ValueError("invalid auto_rearm_delay_s")
        if self.goal_offset_m <= 0.0 or self.min_clearance_m <= 0.0:
            raise ValueError("invalid goal/clearance distance")
        if not _finite(self.min_goal_from_robot_m) or self.min_goal_from_robot_m < 0.0:
            raise ValueError("invalid min_goal_from_robot_m")
        if self.lateral_fallback_enabled is not True and self.lateral_fallback_enabled is not False:
            raise ValueError("invalid lateral_fallback_enabled")
        if self.blocked_hold_instead_of_cancel is not True and self.blocked_hold_instead_of_cancel is not False:
            raise ValueError("invalid blocked_hold_instead_of_cancel")
        if self.trail_following_enabled is not True and self.trail_following_enabled is not False:
            raise ValueError("invalid trail_following_enabled")
        for name in (
            "trail_min_step_m", "trail_max_step_m", "trail_max_speed_mps",
            "trail_flyer_cluster_radius_m",
            "trail_odom_jump_reset_m", "trail_loop_prune_radius_m",
            "trail_behind_robot_margin_m", "trail_max_length_m",
        ):
            if not _finite(getattr(self, name)) or float(getattr(self, name)) <= 0.0:
                raise ValueError("invalid %s" % name)
        if not _finite(self.trail_entry_min_clearance_m) or float(self.trail_entry_min_clearance_m) < 0.0:
            raise ValueError("invalid trail_entry_min_clearance_m")
        if self.trail_max_step_m < self.trail_min_step_m:
            raise ValueError("trail_max_step_m must be >= trail_min_step_m")
        if (isinstance(self.trail_flyer_confirm_frames, bool)
                or not isinstance(self.trail_flyer_confirm_frames, int)
                or self.trail_flyer_confirm_frames < 2):
            raise ValueError("invalid trail_flyer_confirm_frames")
        if self.trail_following_enabled is True and self.goal_offset_m < self.too_close_m:
            raise ValueError("trail_following_enabled requires goal_offset_m >= too_close_m")
        if self.corner_coasting_enabled is not True and self.corner_coasting_enabled is not False:
            raise ValueError("invalid corner_coasting_enabled")
        if self.coast_spatial_reacquire_enabled is not True and self.coast_spatial_reacquire_enabled is not False:
            raise ValueError("invalid coast_spatial_reacquire_enabled")
        for name in (
            "corner_coast_enter_s", "corner_edge_bearing_deg", "corner_min_trail_ahead_m",
            "corner_coast_max_duration_s", "corner_coast_max_dist_m", "corner_coast_end_tol_m",
            "coast_reacquire_min_span_s", "coast_reacquire_ambiguity_radius_m",
            "coast_oncoming_speed_mps",
        ):
            if not _finite(getattr(self, name)) or float(getattr(self, name)) <= 0.0:
                raise ValueError("invalid %s" % name)
        if not (0.15 <= self.corner_coast_enter_s <= 0.50):
            raise ValueError("invalid corner_coast_enter_s")
        if not (20.0 <= self.corner_edge_bearing_deg <= 60.0):
            raise ValueError("invalid corner_edge_bearing_deg")
        if not (0.25 <= self.corner_min_trail_ahead_m <= 1.0):
            raise ValueError("invalid corner_min_trail_ahead_m")
        if not (0.25 <= self.corner_coast_max_duration_s <= 2.5):
            raise ValueError("invalid corner_coast_max_duration_s")
        if not (0.35 <= self.corner_coast_max_dist_m <= 1.4):
            raise ValueError("invalid corner_coast_max_dist_m")
        if not (0.10 <= self.coast_oncoming_speed_mps <= 0.50):
            raise ValueError("invalid coast_oncoming_speed_mps")
        if not (self.coast_reacquire_ambiguity_radius_m >= 1.0):
            raise ValueError("invalid coast_reacquire_ambiguity_radius_m")
        if not (self.coast_reacquire_min_span_s >= 0.15):
            raise ValueError("invalid coast_reacquire_min_span_s")
        if self.corner_coasting_enabled is True and self.min_clearance_m < 0.25:
            raise ValueError("corner_coasting_enabled requires min_clearance_m >= 0.25")
        if (isinstance(self.coast_reacquire_confirm_frames, bool)
                or not isinstance(self.coast_reacquire_confirm_frames, int)
                or self.coast_reacquire_confirm_frames < 3):
            raise ValueError("invalid coast_reacquire_confirm_frames")


@dataclass(frozen=True)
class PersonObservation:
    object_id: int
    label: str
    is_valid: bool
    frame_id: str
    x_m: float
    y_m: float
    score: float = 0.0


@dataclass(frozen=True)
class OdomSample:
    stamp_s: float
    x_m: float
    y_m: float
    qx: float
    qy: float
    qz: float
    qw: float
    frame_id: str = "map"
    child_frame_id: str = "base_link"

    @classmethod
    def from_xy_yaw(cls, stamp_s: float, x_m: float, y_m: float, yaw_rad: float,
                    frame_id: str = "map", child_frame_id: str = "base_link") -> "OdomSample":
        return cls(stamp_s=float(stamp_s), x_m=float(x_m), y_m=float(y_m),
                   qx=0.0, qy=0.0, qz=math.sin(float(yaw_rad) / 2.0),
                   qw=math.cos(float(yaw_rad) / 2.0),
                   frame_id=str(frame_id), child_frame_id=str(child_frame_id))

    def valid(self) -> bool:
        if not _finite(self.stamp_s) or float(self.stamp_s) <= 0.0:
            return False
        if not all(_finite(v) for v in (self.x_m, self.y_m, self.qx, self.qy, self.qz, self.qw)):
            return False
        if self.frame_id != "map" or self.child_frame_id != "base_link":
            return False
        norm = math.sqrt(self.qx * self.qx + self.qy * self.qy + self.qz * self.qz + self.qw * self.qw)
        return _finite(norm) and abs(norm - 1.0) <= 1e-3

    @property
    def yaw_rad(self) -> float:
        qx, qy, qz, qw = self.qx, self.qy, self.qz, self.qw
        return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


@dataclass(frozen=True)
class EnrollEvent:
    """Structured event produced by an enrollment trigger implementation."""

    stamp_s: float
    target_id: int
    hand: str = "front_zone_stand"
    confidence: float = 1.0
    stable_s: float = 0.0
    source: str = "front_zone_stand"


class EnrollTrigger(Protocol):
    """Pluggable enrollment source.  Phase 1 ships FrontZoneStandTrigger."""

    def reset(self) -> None:
        ...

    def observe(self, people: Sequence[PersonObservation], msg_stamp_s: float) -> Optional[EnrollEvent]:
        ...


class FrontZoneStandTrigger:
    """Phase-1 placeholder: one valid person standing in front for >=1 s.

    It is *not* a hand-raise recognizer and must not be used as evidence that
    candidate B works.  A second valid person within 0.6 m of the candidate
    blocks enrollment; more than one valid person in the zone also blocks it.
    """

    name = "front_zone_stand"

    def __init__(self, config: PersonFollowConfig):
        self.cfg = config
        self._track_id: Optional[int] = None
        self._start_stamp_s: Optional[float] = None
        self._last_stamp_s: Optional[float] = None

    def reset(self) -> None:
        self._track_id = None
        self._start_stamp_s = None
        self._last_stamp_s = None

    def observe(self, people: Sequence[PersonObservation], msg_stamp_s: float) -> Optional[EnrollEvent]:
        cfg = self.cfg
        zone = [p for p in people if cfg.enroll_x_min_m <= p.x_m <= cfg.enroll_x_max_m
                and abs(p.y_m) <= cfg.enroll_y_abs_max_m]
        if len(zone) != 1:
            self.reset()
            return None
        cand = zone[0]
        # Any second valid person within the ambiguity radius blocks enrollment.
        for other in people:
            if other.object_id != cand.object_id and math.hypot(other.x_m - cand.x_m, other.y_m - cand.y_m) <= cfg.ambiguity_radius_m:
                self.reset()
                return None
        same = (self._track_id == cand.object_id and self._start_stamp_s is not None
                and self._last_stamp_s is not None)
        dt = (msg_stamp_s - self._last_stamp_s) if same else None
        if not same or dt is None or dt <= 0.0 or dt > cfg.enroll_max_frame_gap_s:
            self._track_id = cand.object_id
            self._start_stamp_s = float(msg_stamp_s)
            self._last_stamp_s = float(msg_stamp_s)
            return None
        self._last_stamp_s = float(msg_stamp_s)
        stable = float(msg_stamp_s) - float(self._start_stamp_s)
        if stable >= cfg.confirm_duration_s:
            return EnrollEvent(stamp_s=float(msg_stamp_s), target_id=int(cand.object_id),
                               hand="front_zone_stand", confidence=1.0, stable_s=stable,
                               source="front_zone_stand")
        return None


@dataclass(frozen=True)
class GoalShadow:
    stamp_s: float
    x_m: float
    y_m: float
    yaw_rad: float
    target_id: int
    seq: int


@dataclass(frozen=True)
class TrailPoint:
    stamp_s: float
    x_m: float
    y_m: float


def _segment_point_distance(ax: float, ay: float, bx: float, by: float, px: float, py: float) -> float:
    dx = bx - ax
    dy = by - ay
    seg_sq = dx * dx + dy * dy
    if seg_sq <= 1e-12:
        return math.hypot(px - ax, py - ay)
    u = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_sq))
    return math.hypot(px - (ax + u * dx), py - (ay + u * dy))


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class PersonFollowCore:
    """Deterministic phase-1 shadow state machine (no ROS imports)."""

    def __init__(self, config: Optional[PersonFollowConfig] = None,
                 trigger: Optional[EnrollTrigger] = None):
        self.cfg = config or PersonFollowConfig()
        self.cfg.validate()
        self.trigger = trigger if trigger is not None else FrontZoneStandTrigger(self.cfg)
        self.active = bool(self.cfg.enabled) and self.cfg.dry_run is True

        self.state = IDLE
        self.state_reason = "DISABLED" if not self.cfg.enabled else "NOT_ARMED"
        self.state_seq = 0
        self.state_since_s: Optional[float] = None

        self.locked_id: Optional[int] = None
        self.session_id = 0
        self.locked_since_s: Optional[float] = None
        self.d_person_m: Optional[float] = None
        self.frame_age_ms: Optional[float] = None
        self.odom_dt_ms: Optional[float] = None
        self.odom_bracket_gap_ms: Optional[float] = None
        self.map_age_ms: Optional[float] = None
        self.map_clearance_m: Optional[float] = None
        self.blocked_backoff_m: Optional[float] = None
        self.blocked_backoff: Optional[Dict[str, object]] = None
        self.guard_kind = GUARD_KIND

        self.would_be_goal_count = 0
        self.would_be_supersede_count = 0
        self.last_goal: Optional[GoalShadow] = None
        self.last_goal_stamp_s: Optional[float] = None
        self._goals: List[GoalShadow] = []
        self._distance_stop_s: Optional[float] = None
        self._spacing_update_stamp_s: Optional[float] = None

        self.last_command: Optional[str] = None
        self.last_command_result: Optional[str] = None
        self.last_command_time_s: Optional[float] = None

        self._odom_history: List[OdomSample] = []
        self._odom_error: Optional[str] = None
        self.odom_reject_count = 0
        self._map_stamp_s: Optional[float] = None
        self._map_frame_id: Optional[str] = None
        self._map_points: Optional[Tuple[Tuple[float, float], ...]] = None
        self._map_array = None
        self._map_invalid_reason: Optional[str] = None
        self._odom_failure_reason: Optional[str] = None
        self._pending_eval: Optional[Tuple[PersonObservation, Tuple[PersonObservation, ...], float]] = None
        self.outcome_counts: Dict[str, int] = {}
        self.last_outcome: Optional[str] = None

        self._last_track_stamp_s: Optional[float] = None
        self._last_track_now_s: Optional[float] = None
        self._last_frame_stamp_s: Optional[float] = None
        self._last_valid_people: Tuple[PersonObservation, ...] = ()
        self._missing_since_now_s: Optional[float] = None
        self._lost_counterfactual_since_now_s: Optional[float] = None
        self.lost_05s_counterfactual = 0

        # Breadcrumb trail state (TASK-030 / TASK-030.1).
        self._trail: List[TrailPoint] = []
        self._trail_suspect: Optional[Tuple[float, float, int]] = None
        self._last_eval_odom: Optional[Tuple[float, float, float]] = None
        self._last_obs_map: Optional[Tuple[float, float, float]] = None
        self._trail_to_target_xy: List[List[float]] = []
        self.goal_selection_mode: Optional[str] = None
        self.trail_flyer_reject_count = 0
        self.trail_odom_reset_count = 0
        self.trail_loop_prune_count = 0

        # Bounded corner coasting state (TASK-032 Stage C).
        self._last_target_body_xy: Optional[Tuple[float, float]] = None
        self._coast_start_s: Optional[float] = None
        self._coast_start_odom: Optional[Tuple[float, float]] = None
        self._coast_trail: List[TrailPoint] = []
        self._coast_anchor_idx: Optional[int] = None
        self._coast_cursor = 0
        self._coast_tail_dir: Optional[Tuple[float, float]] = None
        self._coast_reacquire_id: Optional[int] = None
        self._coast_reacquire_hist: List[Tuple[float, float, float]] = []
        self._coast_rejected_ids: set = set()
        self._coast_last_odom: Optional[Tuple[float, float, float]] = None
        self._coast_cum_dist_m: float = 0.0
        self._coast_last_dist_m: float = 0.0
        self._missing_start_odom: Optional[Tuple[float, float]] = None
        self.corner_coast_enter_count = 0
        self.corner_recapture_same_id_count = 0
        self.corner_recapture_cross_id_count = 0
        self.corner_oncoming_reject_count = 0

    # ------------------------------------------------------------------ state
    def _set_state(self, state: str, reason: str, now_s: float) -> None:
        if state == HOLD and reason == "DISTANCE_HOLD" and self.cfg.trail_following_enabled:
            self._distance_stop_s = now_s
            self._spacing_update_stamp_s = None
            self._trail_to_target_xy = []
        if state != self.state or reason != self.state_reason:
            self.state = state
            self.state_reason = reason
            self.state_seq += 1
            self.state_since_s = float(now_s)

    def _clear_lock(self) -> None:
        self.locked_id = None
        self.locked_since_s = None
        self.last_goal = None
        self.last_goal_stamp_s = None
        self._distance_stop_s = None
        self._spacing_update_stamp_s = None
        self.d_person_m = None
        self._missing_since_now_s = None
        self.odom_dt_ms = None
        self.odom_bracket_gap_ms = None
        self.blocked_backoff_m = None
        self.blocked_backoff = None
        self._pending_eval = None
        self._trail.clear()
        self._trail_suspect = None
        self._last_eval_odom = None
        self._last_obs_map = None
        self._trail_to_target_xy = []
        self.goal_selection_mode = None
        self._last_target_body_xy = None
        self._clear_coast()

    def _clear_coast(self) -> None:
        self._coast_start_s = None
        self._coast_start_odom = None
        self._coast_trail.clear()
        self._coast_anchor_idx = None
        self._coast_cursor = 0
        self._coast_tail_dir = None
        self._coast_reacquire_id = None
        self._coast_reacquire_hist.clear()
        self._coast_rejected_ids.clear()
        self._coast_last_odom = None
        self._coast_cum_dist_m = 0.0
        self._coast_last_dist_m = 0.0
        self._missing_start_odom = None

    def _cancel(self, state: str, reason: str, now_s: float) -> None:
        if state not in CANCEL_STATES:
            raise ValueError(state)
        if self.state in CANCEL_STATES:
            return
        self._clear_lock()
        self._set_state(state, reason, now_s)
        self.trigger.reset()

    def _go_idle(self, reason: str, now_s: float) -> None:
        self._clear_lock()
        self._set_state(IDLE, reason, now_s)
        self.trigger.reset()

    def _arm_or_relock(self, now_s: float, reason: str) -> None:
        self._clear_lock()
        self.trigger.reset()
        self._set_state(ARMED, reason, now_s)

    def _maybe_auto_rearm_after_lost(self, now_s: float) -> bool:
        """Optionally return CANCEL_LOST -> ARMED after a stop-confirm delay.

        Only CANCEL_LOST is eligible; manual cancel, disarm (IDLE), ambiguity,
        too-close, stale, far, and blocked cancellations remain strictly latched.
        Re-locking still goes through the full single-person/ambiguity trigger.
        """
        if self.cfg.auto_rearm_after_lost is not True or self.state != CANCEL_LOST:
            return False
        if self.state_since_s is None:
            return False
        if (float(now_s) - float(self.state_since_s)) < self.cfg.auto_rearm_delay_s:
            return False
        self._arm_or_relock(float(now_s), "AUTO_REARM_AFTER_LOST")
        return True

    # --------------------------------------------------------------- commands
    def on_command(self, raw: object, now_s: float) -> str:
        """Process an operator command; return ACCEPTED or REJECTED:<reason>."""
        if isinstance(raw, (bytes, bytearray)):
            try:
                raw = raw.decode("ascii")
            except Exception:
                raw = ""
        text = raw.strip() if isinstance(raw, str) else ""
        self.last_command = text
        self.last_command_time_s = float(now_s)
        if not self.active:
            self.last_command_result = "REJECTED:DISABLED"
            return self.last_command_result
        if text not in COMMANDS:
            self.last_command_result = "REJECTED:UNKNOWN_COMMAND"
            return self.last_command_result
        if text == "arm":
            if self.state in (IDLE, ARMED):
                if self.state == IDLE:
                    self._arm_or_relock(now_s, "WAITING_FOR_ENROLLMENT")
                self.last_command_result = "ACCEPTED"
            else:
                self.last_command_result = "REJECTED:USE_RELOCK_OR_DISARM"
        elif text == "relock":
            self._arm_or_relock(now_s, "WAITING_FOR_ENROLLMENT")
            self.last_command_result = "ACCEPTED"
        elif text == "cancel":
            if self.state not in CANCEL_STATES:
                self._cancel(CANCEL_MANUAL, "MANUAL_CANCEL", now_s)
            self.last_command_result = "ACCEPTED"
        else:  # disarm
            if self.state != IDLE:
                self._go_idle("DISARMED", now_s)
            self.last_command_result = "ACCEPTED"
        return self.last_command_result

    # ------------------------------------------------------------ odom & map
    def on_odom(self, sample: OdomSample, now_s: Optional[float] = None) -> bool:
        if not isinstance(sample, OdomSample) or not sample.valid():
            self._odom_error = "INVALID_ODOM"
            return False
        if self._odom_history and sample.stamp_s <= self._odom_history[-1].stamp_s:
            self._odom_error = "OUT_OF_ORDER_ODOM"
            return False
        self._odom_error = None
        self._odom_history.append(sample)
        newest = self._odom_history[-1].stamp_s
        cutoff = newest - self.cfg.odom_history_s
        while self._odom_history and self._odom_history[0].stamp_s < cutoff:
            self._odom_history.pop(0)
        if now_s is not None and self.state in LOCKED_STATES and self._pending_eval is not None:
            # A tracked frame can arrive just before the odom bracket's upper
            # sample.  Retry the deferred evaluation as soon as it arrives.
            self.tick(float(now_s))
        if self.state == COASTING_CORNER:
            self._advance_coast_odom(sample.stamp_s, sample.x_m, sample.y_m,
                                     float(now_s) if now_s is not None else sample.stamp_s)
        return True

    def _interpolate_odom(self, stamp_s: float) -> Optional[OdomSample]:
        hist = self._odom_history
        if not hist or not _finite(stamp_s):
            self._odom_failure_reason = "NO_ODOM"
            return None
        stamps = [s.stamp_s for s in hist]
        idx = bisect_left(stamps, stamp_s)
        if idx < len(hist) and abs(hist[idx].stamp_s - stamp_s) <= 1e-9:
            self.odom_dt_ms = 0.0
            self.odom_bracket_gap_ms = 0.0
            self._odom_failure_reason = None
            return hist[idx]
        if idx == 0:
            self._odom_failure_reason = "NO_PAST_BRACKET"
            return None
        if idx >= len(hist):
            self._odom_failure_reason = "NO_FUTURE_BRACKET"
            return None
        a = hist[idx - 1]
        b = hist[idx]
        nearest = min(stamp_s - a.stamp_s, b.stamp_s - stamp_s)
        bracket = b.stamp_s - a.stamp_s
        self.odom_dt_ms = nearest * 1000.0
        self.odom_bracket_gap_ms = bracket * 1000.0
        if nearest > self.cfg.odom_max_nearest_dt_s:
            self._odom_failure_reason = "NEAREST_LIMIT"
            return None
        if bracket > self.cfg.odom_max_bracket_gap_s or bracket <= 0.0:
            self._odom_failure_reason = "BRACKET_LIMIT"
            return None
        u = (stamp_s - a.stamp_s) / bracket
        yaw_a = a.yaw_rad
        yaw_b = yaw_a + _wrap_angle(b.yaw_rad - yaw_a)
        yaw = yaw_a + u * (yaw_b - yaw_a)
        out = OdomSample.from_xy_yaw(stamp_s, a.x_m + u * (b.x_m - a.x_m),
                                     a.y_m + u * (b.y_m - a.y_m), yaw)
        self._odom_failure_reason = None
        return out

    def on_map_cloud(self, stamp_s: float, frame_id: str,
                     points_xy: Sequence[Tuple[float, float]]) -> bool:
        """Store the latest map obstacle cloud; invalid data invalidates it.

        A wrong frame / NaN / empty cloud clears the old cloud so it can never
        be silently reused.  Points are expected in map frame, XY projection.
        """
        self._map_array = None
        if not _finite(stamp_s) or float(stamp_s) <= 0.0 or frame_id != "map":
            self._map_stamp_s = None
            self._map_frame_id = None
            self._map_points = None
            self._map_invalid_reason = "BAD_MAP_METADATA"
            return False
        pts: List[Tuple[float, float]] = []
        for p in points_xy:
            try:
                x, y = float(p[0]), float(p[1])
            except Exception:
                self._map_points = None
                self._map_invalid_reason = "BAD_MAP_POINT"
                return False
            if not (_finite(x) and _finite(y)):
                self._map_points = None
                self._map_invalid_reason = "NONFINITE_MAP_POINT"
                return False
            pts.append((x, y))
        self._map_stamp_s = float(stamp_s)
        self._map_frame_id = str(frame_id)
        self._map_points = tuple(pts)
        self._map_invalid_reason = "EMPTY_MAP" if not pts else None
        return not self._map_invalid_reason

    def _map_ready(self, now_s: float) -> Optional[str]:
        if self._map_points is None or self._map_stamp_s is None:
            return self._map_invalid_reason or "MAP_MISSING"
        if self._map_invalid_reason:
            return self._map_invalid_reason
        age = float(now_s) - self._map_stamp_s
        if -MAP_NEGATIVE_JITTER_S <= age < 0.0:
            age = 0.0
        self.map_age_ms = age * 1000.0
        if age < 0.0 or age > self.cfg.map_max_age_s:
            return "MAP_STALE"
        return None

    def _cloud_array(self):
        # All clearance queries on this immutable cloud share one conversion.
        if self._map_array is None:
            self._map_array = _np.asarray(self._map_points, dtype=_np.float64)
        return self._map_array

    def _clearance(self, x: float, y: float) -> Optional[float]:
        pts = self._map_points
        if not pts:
            return None
        if _np is not None:
            try:
                return _clearance_numpy(self._cloud_array(), x, y)
            except Exception:
                pass  # defensive: any optional-numpy issue falls back to pure Python
        return _clearance_python(pts, x, y)

    # -------------------------------------------------------------- main feed
    def on_tracks(self, observations: Sequence[PersonObservation], msg_frame_id: str,
                  msg_stamp_s: float, now_s: float) -> None:
        if not self.active:
            return
        if not _finite(msg_stamp_s) or float(msg_stamp_s) <= 0.0 or msg_frame_id != "base_link":
            self._handle_frame_problem(now_s, "BAD_TRACK_FRAME")
            return
        stamp = float(msg_stamp_s)
        age = float(now_s) - stamp
        self.frame_age_ms = age * 1000.0
        self._last_track_stamp_s = stamp
        self._last_track_now_s = float(now_s)
        if age > self.cfg.frame_max_age_s or age < -1e-6:
            self._handle_frame_problem(now_s, "TRACK_FRAME_AGE")
            return
        self._last_frame_stamp_s = stamp
        people: List[PersonObservation] = []
        for o in observations:
            if not isinstance(o, PersonObservation):
                continue
            if o.label != "person" or not o.is_valid or o.frame_id != "base_link":
                continue
            if not (_finite(o.x_m) and _finite(o.y_m) and _finite(o.score)):
                continue
            people.append(o)
        valid_people = tuple(people)

        if self.state == CANCEL_LOST:
            self._maybe_auto_rearm_after_lost(now_s)

        if self.state == IDLE or self.state in CANCEL_STATES:
            return

        if self.state == ARMED:
            self._last_valid_people = valid_people
            event = self.trigger.observe(valid_people, stamp)
            if event is not None:
                self._apply_enroll_event(event, valid_people, now_s)
            return

        if self.state == CANCEL_LOST:
            self._maybe_auto_rearm_after_lost(now_s)
            return

        if self.state in LOCKED_STATES:
            self._last_valid_people = valid_people
            target = None
            for p in valid_people:
                if p.object_id == self.locked_id:
                    target = p
                    break
            if self.state == COASTING_CORNER:
                # P0-3: ALWAYS verify hard budget (time/cum-dist/odom/map/close-person)
                # BEFORE allowing same-ID or cross-ID recapture!
                pose = self._check_coast_budget(valid_people, stamp, now_s)
                if pose is None:
                    return
                if target is not None:
                    self._clear_coast()
                    self.corner_recapture_same_id_count += 1
                    self._missing_since_now_s = None
                    self._lost_counterfactual_since_now_s = None
                    self._evaluate_target(target, valid_people, stamp, now_s)
                    return
                self._step_corner_coast(valid_people, pose, stamp, now_s)
                return
            if target is None:
                self._on_missing(now_s, valid_people=valid_people, stamp_s=stamp)
                return
            # Found the locked target again before confirmation: not lost.
            self._missing_since_now_s = None
            self._missing_start_odom = None
            self._lost_counterfactual_since_now_s = None
            self._evaluate_target(target, valid_people, stamp, now_s)

    def _handle_frame_problem(self, now_s: float, reason: str) -> None:
        if self.state == CANCEL_LOST:
            self._maybe_auto_rearm_after_lost(now_s)
            return

        if self.state in LOCKED_STATES:
            self._cancel(CANCEL_STALE, reason, now_s)
        elif self.state == ARMED:
            self.trigger.reset()
            self._set_state(ARMED, "WAITING_FOR_FRESH_FRAME", now_s)
        # IDLE / CANCEL_* stay latched.

    def _on_missing(self, now_s: float,
                    valid_people: Sequence[PersonObservation] = (),
                    stamp_s: Optional[float] = None) -> None:
        # A missing locked target invalidates any deferred frame immediately.
        self._pending_eval = None
        if self._missing_since_now_s is None:
            self._missing_since_now_s = float(now_s)
            if self._odom_history:
                last = self._odom_history[-1]
                self._missing_start_odom = (last.x_m, last.y_m)
        ms = float(now_s) - self._missing_since_now_s
        if (self.cfg.corner_coasting_enabled is True
                and self.cfg.trail_following_enabled is True
                and self.state != COASTING_CORNER
                and self._distance_stop_s is None
                and ms >= self.cfg.corner_coast_enter_s
                and stamp_s is not None):
            if self._try_enter_corner_coast(valid_people, stamp_s, now_s):
                return
        if ms >= self.cfg.lost_timeout_s:
            missing_since = self._missing_since_now_s
            self._cancel(CANCEL_LOST, "TARGET_MISSING_GE_LOST_TIMEOUT", now_s)
            # keep a counterfactual clock even though the state is latched
            if self._lost_counterfactual_since_now_s is None:
                self._lost_counterfactual_since_now_s = missing_since
            return
        self._set_state(HOLD, "LOST_PENDING", now_s)

    def _latest_fresh_odom(self, stamp_s: float, now_s: float) -> Optional[Tuple[float, float, float]]:
        if self._odom_error is not None:
            return None
        sample = self._interpolate_odom(stamp_s)
        if sample is not None:
            return (sample.x_m, sample.y_m, sample.yaw_rad)
        if self._odom_history:
            last = self._odom_history[-1]
            dt_now = float(now_s) - last.stamp_s
            dt_stamp = float(stamp_s) - last.stamp_s
            # Real G1 /odom publishes at 10 Hz (100 ms period) while tracked_objects_3d
            # runs at 15 Hz (67 ms), so dt_stamp routinely reaches 55-110 ms even when
            # /odom is completely healthy.  Use odom_stale_timeout_s (not 50 ms) here.
            if (0.0 <= dt_now <= self.cfg.odom_stale_timeout_s
                    and abs(dt_stamp) <= self.cfg.odom_stale_timeout_s):
                return (last.x_m, last.y_m, last.yaw_rad)
        return None

    def _compute_trail_tail_dir(self, trail: Sequence[TrailPoint]) -> Optional[Tuple[float, float]]:
        if len(trail) < 2:
            return None
        end = trail[-1]
        for i in range(len(trail) - 2, -1, -1):
            dx = end.x_m - trail[i].x_m
            dy = end.y_m - trail[i].y_m
            n = math.hypot(dx, dy)
            if n >= 0.25 or i == 0:
                if n > 1e-6:
                    return (dx / n, dy / n)
        return None

    def _advance_coast_odom(self, stamp_s: float, rx: float, ry: float, now_s: float) -> bool:
        """Update cumulative coasting distance and reject relocalization jumps."""
        if self._coast_last_odom is not None:
            pt, px, py = self._coast_last_odom
            dt = float(stamp_s) - pt
            if dt > 0.0:
                step = math.hypot(rx - px, ry - py)
                jump_thresh = max(self.cfg.trail_odom_jump_reset_m, 1.2 * dt + 0.10)
                if dt < 0.5 and step > jump_thresh:
                    self._record_outcome("CANCEL_LOST_CORNER_ODOM_JUMP")
                    self._cancel(CANCEL_LOST, "CORNER_COAST_ODOM_JUMP", now_s)
                    return False
                self._coast_cum_dist_m += step
                self._coast_last_odom = (float(stamp_s), float(rx), float(ry))
        else:
            self._coast_last_odom = (float(stamp_s), float(rx), float(ry))
        net_dist = (math.hypot(rx - self._coast_start_odom[0], ry - self._coast_start_odom[1])
                    if self._coast_start_odom is not None else 0.0)
        self._coast_last_dist_m = max(self._coast_cum_dist_m, net_dist)
        if self._coast_last_dist_m > self.cfg.corner_coast_max_dist_m:
            self._record_outcome("CANCEL_LOST_CORNER_MAX_DIST")
            self._cancel(CANCEL_LOST, "CORNER_COAST_MAX_DIST", now_s)
            return False
        return True

    def _segment_clear(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        """Exact continuous point-to-segment clearance against _map_points (zero sampling gap)."""
        pts = self._map_points
        if not pts:
            return False
        dx = float(x1) - float(x0)
        dy = float(y1) - float(y0)
        seg_len2 = dx * dx + dy * dy
        if seg_len2 <= 1e-12:
            clr = self._clearance(x0, y0)
            return clr is not None and clr >= self.cfg.min_clearance_m
        min_clr2 = self.cfg.min_clearance_m * self.cfg.min_clearance_m
        if _np is not None:
            try:
                arr = self._cloud_array()
                px = arr[:, 0] - float(x0)
                py = arr[:, 1] - float(y0)
                t = _np.clip((px * dx + py * dy) / seg_len2, 0.0, 1.0)
                rx = px - t * dx
                ry = py - t * dy
                d2 = rx * rx + ry * ry
                return bool(float(_np.min(d2)) >= min_clr2)
            except Exception:
                pass
        for px_raw, py_raw in pts:
            px = px_raw - float(x0)
            py = py_raw - float(y0)
            t = (px * dx + py * dy) / seg_len2
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            rx = px - t * dx
            ry = py - t * dy
            if (rx * rx + ry * ry) < min_clr2:
                return False
        return True

    def _select_coast_target(self, rx: float, ry: float) -> Optional[Tuple[float, float, float, List[List[float]]]]:
        """Lock a real footprint on entry. Only an obstruction can shorten it."""
        trail = self._coast_trail
        if len(trail) < 2 or self._coast_start_odom is None:
            return None
        # A folded trail can end at the robot before the selected anchor.
        if math.hypot(trail[-1].x_m - rx, trail[-1].y_m - ry) <= self.cfg.corner_coast_end_tol_m:
            return None
        anchor = self._coast_anchor_idx
        limit = len(trail) - 1 if anchor is None else anchor
        # Never reintroduce an already consumed section of the frozen path.
        start = min(range(self._coast_cursor, limit + 1),
                    key=lambda i: math.hypot(trail[i].x_m - rx, trail[i].y_m - ry))
        self._coast_cursor = start
        arc = self._coast_last_dist_m
        poly = [(rx, ry)]
        best = None
        prev_xy = (rx, ry)
        for idx in range(start, limit + 1):
            pt = trail[idx]
            xy = (pt.x_m, pt.y_m)
            arc += math.hypot(pt.x_m - prev_xy[0], pt.y_m - prev_xy[1])
            prev_xy = xy
            # Apply remaining arc to new issues only. Actual travel is always
            # limited independently by _advance_coast_odom, even without frames.
            if anchor is None and arc > self.cfg.corner_coast_max_dist_m + 1e-9:
                break
            if not self._segment_clear(*poly[-1], *xy):
                break
            distance = math.hypot(pt.x_m - rx, pt.y_m - ry)
            if math.hypot(pt.x_m - poly[-1][0], pt.y_m - poly[-1][1]) >= 0.05:
                poly.append(xy)
            if (distance <= self.cfg.corner_coast_end_tol_m or distance < 0.25
                    or (idx != anchor and arc > self.cfg.corner_coast_max_dist_m + 1e-9)):
                continue
            if not self._segment_clear(rx, ry, *xy):
                continue
            best = (idx, len(poly))
        if best is None:
            return None
        idx, count = best
        self._coast_anchor_idx = idx
        pt = trail[idx]
        poly = poly[:count]
        if poly[-1] != (pt.x_m, pt.y_m):
            poly.append((pt.x_m, pt.y_m))
        self.map_clearance_m = self._clearance(pt.x_m, pt.y_m)
        prev = trail[max(start, idx - 2)]
        dx, dy = (pt.x_m - prev.x_m, pt.y_m - prev.y_m) if idx > start else (pt.x_m - rx, pt.y_m - ry)
        return pt.x_m, pt.y_m, math.atan2(dy, dx), [[round(x, 3), round(y, 3)] for x, y in poly]

    def _maybe_emit_goal(self, tx: float, ty: float, yaw: float,
                         msg_stamp_s: float, rx: float, ry: float,
                         force: bool = False, *, coast_update: bool = False) -> bool:
        # Coast only runs on an owned hot-update channel. The bridge adds
        # pose-age compensation and rejects stale, short or unowned updates.
        minimum = 0.25 if coast_update else self.cfg.min_goal_from_robot_m
        if math.hypot(tx - rx, ty - ry) < minimum:
            return False
        last = self.last_goal
        if force or last is None:
            issue = True
        else:
            disp = math.hypot(tx - last.x_m, ty - last.y_m)
            dt = float(msg_stamp_s) - float(self.last_goal_stamp_s if self.last_goal_stamp_s is not None else msg_stamp_s)
            issue = (disp >= self.cfg.goal_min_displacement_m and dt >= self.cfg.goal_min_interval_s)
        if not issue:
            return False
        tid = int(self.locked_id) if self.locked_id is not None else 0
        shadow = GoalShadow(stamp_s=float(msg_stamp_s), x_m=float(tx), y_m=float(ty),
                            yaw_rad=float(yaw), target_id=tid,
                            seq=self.would_be_goal_count + 1)
        self._goals.append(shadow)
        self.last_goal = shadow
        self.last_goal_stamp_s = float(msg_stamp_s)
        self._spacing_update_stamp_s = None
        self.would_be_goal_count += 1
        if self.would_be_goal_count > 1:
            self.would_be_supersede_count += 1
        return True

    def _try_enter_corner_coast(self, valid_people: Sequence[PersonObservation],
                                stamp_s: float, now_s: float) -> bool:
        # 1) Must be left/right FOV edge exit (never center occlusion/wall).
        if self._last_target_body_xy is None:
            return False
        bx, by = self._last_target_body_xy
        if abs(math.atan2(by, bx)) < math.radians(self.cfg.corner_edge_bearing_deg):
            return False
        # 2) Must have no ambiguous people present at entry and valid map/odom.
        if len(valid_people) > 0:
            return False
        if self._map_ready(now_s) is not None:
            return False
        pose = self._latest_fresh_odom(stamp_s, now_s)
        if pose is None:
            return False
        rx, ry, _ = pose
        if len(self._trail) < 2:
            return False
        # 3) Check forward remaining trail arc length >= corner_min_trail_ahead_m.
        nearest_idx = min(
            range(len(self._trail)),
            key=lambda i: math.hypot(self._trail[i].x_m - rx, self._trail[i].y_m - ry),
        )
        rem_arc = 0.0
        for i in range(nearest_idx, len(self._trail) - 1):
            rem_arc += math.hypot(self._trail[i + 1].x_m - self._trail[i].x_m,
                                  self._trail[i + 1].y_m - self._trail[i].y_m)
        if rem_arc < self.cfg.corner_min_trail_ahead_m:
            return False
        # Non-stacking start time & start pose (includes 0.25 s entry travel!).
        self._coast_start_s = float(self._missing_since_now_s if self._missing_since_now_s is not None else now_s)
        self._coast_start_odom = self._missing_start_odom if self._missing_start_odom is not None else (rx, ry)
        self._coast_last_odom = (float(stamp_s), float(rx), float(ry))
        self._coast_cum_dist_m = math.hypot(rx - self._coast_start_odom[0], ry - self._coast_start_odom[1])
        self._coast_last_dist_m = self._coast_cum_dist_m
        self._coast_trail = list(self._trail)
        self._coast_anchor_idx = None
        self._coast_cursor = nearest_idx
        self._coast_tail_dir = self._compute_trail_tail_dir(self._coast_trail)
        self._coast_reacquire_id = None
        self._coast_reacquire_hist.clear()
        self._coast_rejected_ids.clear()
        pick = self._select_coast_target(rx, ry)
        if pick is None:
            self._clear_coast()
            return False
        tx, ty, yaw, poly = pick
        # P0-1: MUST force-emit the bounded coast target on entry so downstream
        # never continues chasing an older unbounded pre-coast goal!
        if not self._maybe_emit_goal(tx, ty, yaw, stamp_s, rx, ry, force=True, coast_update=True):
            self._clear_coast()
            return False
        self.corner_coast_enter_count += 1
        self.goal_selection_mode = "corner_coast"
        self._trail_to_target_xy = poly
        self._set_state(COASTING_CORNER, "CORNER_TRAIL_COASTING", now_s)
        return True

    def _check_coast_budget(self, valid_people: Sequence[PersonObservation],
                            stamp_s: float, now_s: float) -> Optional[Tuple[float, float, float]]:
        """Unified fail-closed budget check run BEFORE any recapture or goal emission."""
        if self._coast_start_s is None or self._coast_start_odom is None or not self._coast_trail:
            self._cancel(CANCEL_LOST, "CORNER_COAST_STATE_INVALID", now_s)
            return None
        elapsed = float(now_s) - self._coast_start_s
        if elapsed > self.cfg.corner_coast_max_duration_s:
            self._record_outcome("CANCEL_LOST_CORNER_TIMEOUT")
            self._cancel(CANCEL_LOST, "CORNER_COAST_TIMEOUT", now_s)
            return None
        # P1-3: any bystander within too_close_m during blind coast -> immediate CANCEL_TOO_CLOSE.
        for p in valid_people:
            if math.hypot(p.x_m, p.y_m) < self.cfg.too_close_m:
                self._record_outcome("CANCEL_TOO_CLOSE_CORNER")
                self._cancel(CANCEL_TOO_CLOSE, "DISTANCE_BELOW_TOO_CLOSE", now_s)
                return None
        map_err = self._map_ready(now_s)
        if map_err is not None:
            self._cancel(CANCEL_STALE, map_err, now_s)
            return None
        pose = self._latest_fresh_odom(stamp_s, now_s)
        if pose is None:
            self._cancel(CANCEL_STALE, "ODOM_STALE", now_s)
            return None
        rx, ry, _ = pose
        if not self._advance_coast_odom(stamp_s, rx, ry, now_s):
            return None
        return pose

    def _step_corner_coast(self, valid_people: Sequence[PersonObservation],
                           pose: Tuple[float, float, float],
                           stamp_s: float, now_s: float) -> None:
        rx, ry, ryaw = pose
        elapsed = float(now_s) - float(self._coast_start_s)

        # Controlled cross-ID spatial re-capture (default OFF).
        if self.cfg.coast_spatial_reacquire_enabled is True:
            if not valid_people:
                # P1-2: empty frame breaks consecutive confirmation streak!
                self._coast_reacquire_id = None
                self._coast_reacquire_hist.clear()
            elif len(valid_people) >= 2:
                # P1-3: multiple people in view during cross-ID coast -> immediate CANCEL_AMBIGUOUS.
                self._record_outcome("CANCEL_AMBIGUOUS_CORNER")
                self._cancel(CANCEL_AMBIGUOUS, "CORNER_COAST_AMBIGUOUS", now_s)
                return
            else:
                cand = valid_people[0]
                if cand.object_id in self._coast_rejected_ids:
                    self._coast_reacquire_id = None
                    self._coast_reacquire_hist.clear()
                else:
                    c, s = math.cos(ryaw), math.sin(ryaw)
                    tail = self._coast_trail[-1]
                    mx = rx + c * cand.x_m - s * cand.y_m
                    my = ry + s * cand.x_m + c * cand.y_m
                    d_tail = math.hypot(mx - tail.x_m, my - tail.y_m)
                    r_gate = min(1.0, 0.40 + 0.50 * max(0.0, elapsed))
                    if d_tail <= r_gate:
                        if self._coast_reacquire_id != cand.object_id:
                            self._coast_reacquire_id = int(cand.object_id)
                            self._coast_reacquire_hist = [(float(stamp_s), mx, my)]
                        else:
                            # P1-2: strictly increasing frame stamps & bounded frame gap.
                            prev_t = self._coast_reacquire_hist[-1][0]
                            if float(stamp_s) > prev_t and (float(stamp_s) - prev_t) <= self.cfg.enroll_max_frame_gap_s:
                                self._coast_reacquire_hist.append((float(stamp_s), mx, my))
                            else:
                                self._coast_reacquire_hist = [(float(stamp_s), mx, my)]
                        if len(self._coast_reacquire_hist) >= self.cfg.coast_reacquire_confirm_frames:
                            t0, x0, y0 = self._coast_reacquire_hist[0]
                            t1, x1, y1 = self._coast_reacquire_hist[-1]
                            span = t1 - t0
                            if span >= self.cfg.coast_reacquire_min_span_s:
                                # Check both overall and per-segment velocity for oncoming passerby.
                                oncoming = False
                                segs = [(self._coast_reacquire_hist[0], self._coast_reacquire_hist[-1])] + [
                                    (self._coast_reacquire_hist[i], self._coast_reacquire_hist[i + 1])
                                    for i in range(len(self._coast_reacquire_hist) - 1)
                                ]
                                for (ta, xa, ya), (tb, xb, yb) in segs:
                                    dt_seg = tb - ta
                                    if dt_seg <= 1e-6:
                                        continue
                                    vx = (xb - xa) / dt_seg
                                    vy = (yb - ya) / dt_seg
                                    to_rob_x, to_rob_y = rx - xb, ry - yb
                                    to_rob_n = max(math.hypot(to_rob_x, to_rob_y), 1e-6)
                                    v_toward_robot = (vx * to_rob_x + vy * to_rob_y) / to_rob_n
                                    v_along_tail = (vx * self._coast_tail_dir[0] + vy * self._coast_tail_dir[1]
                                                    if self._coast_tail_dir is not None else 0.0)
                                    if v_toward_robot > self.cfg.coast_oncoming_speed_mps and v_along_tail < -0.15:
                                        oncoming = True
                                        break
                                if oncoming:
                                    self.corner_oncoming_reject_count += 1
                                    self._coast_rejected_ids.add(int(cand.object_id))
                                    self._coast_reacquire_id = None
                                    self._coast_reacquire_hist.clear()
                                else:
                                    self.locked_id = int(cand.object_id)
                                    self._clear_coast()
                                    self.corner_recapture_cross_id_count += 1
                                    self._missing_since_now_s = None
                                    self._lost_counterfactual_since_now_s = None
                                    self._evaluate_target(cand, valid_people, stamp_s, now_s)
                                    return
                    else:
                        self._coast_reacquire_id = None
                        self._coast_reacquire_hist.clear()

        anchor = self._coast_anchor_idx
        if anchor is None:
            self._cancel(CANCEL_LOST, "CORNER_COAST_STATE_INVALID", now_s)
            return
        pt = self._coast_trail[anchor]
        if math.hypot(pt.x_m - rx, pt.y_m - ry) <= self.cfg.corner_coast_end_tol_m:
            self._record_outcome("CANCEL_LOST_CORNER_REACHED")
            self._cancel(CANCEL_LOST, "CORNER_COAST_ANCHOR_REACHED", now_s)
            return
        pick = self._select_coast_target(rx, ry)
        if pick is None:
            self._record_outcome("CANCEL_LOST_CORNER_EXHAUSTED")
            self._cancel(CANCEL_LOST, "CORNER_COAST_TRAIL_EXHAUSTED", now_s)
            return
        tx, ty, yaw, poly = pick
        if self._coast_anchor_idx != anchor:
            emitted = self._maybe_emit_goal(tx, ty, yaw, stamp_s, rx, ry,
                                            force=True, coast_update=True)
            if not emitted:
                self._record_outcome("CANCEL_LOST_CORNER_EMIT_FAILED")
                self._cancel(CANCEL_LOST, "CORNER_COAST_GOAL_EMIT_FAILED", now_s)
                return
        self.goal_selection_mode = "corner_coast"
        self._trail_to_target_xy = poly
        self._set_state(COASTING_CORNER, "CORNER_TRAIL_COASTING", now_s)

    def tick(self, now_s: float) -> None:
        """Timer-driven checks that must work even when callbacks stop."""
        if not self.active:
            return
        now = float(now_s)
        if not _finite(now):
            return
        # 0.5 s counterfactual accounting for a missing episode.
        if self._lost_counterfactual_since_now_s is not None:
            if now - self._lost_counterfactual_since_now_s >= self.cfg.counterfactual_lost_timeout_s:
                self.lost_05s_counterfactual += 1
                self._lost_counterfactual_since_now_s = None

        if self.state == CANCEL_LOST:
            self._maybe_auto_rearm_after_lost(now)
            return

        if self.state in LOCKED_STATES:
            if self._last_track_stamp_s is None:
                return
            age = now - self._last_track_stamp_s
            self.frame_age_ms = age * 1000.0
            if age > self.cfg.frame_max_age_s or age < -1e-6:
                self._cancel(CANCEL_STALE, "TRACK_FRAME_TIMEOUT", now)
                return
            if self.state == COASTING_CORNER:
                if (self._coast_start_s is None
                        or (now - self._coast_start_s) > self.cfg.corner_coast_max_duration_s):
                    self._record_outcome("CANCEL_LOST_CORNER_TIMEOUT")
                    self._cancel(CANCEL_LOST, "CORNER_COAST_TIMEOUT", now)
                    return
                if self._odom_error is not None:
                    self._cancel(CANCEL_STALE, self._odom_error, now)
                    return
                if self._coast_last_dist_m > self.cfg.corner_coast_max_dist_m:
                    self._record_outcome("CANCEL_LOST_CORNER_MAX_DIST")
                    self._cancel(CANCEL_LOST, "CORNER_COAST_MAX_DIST", now)
                    return
            elif self._missing_since_now_s is not None and (now - self._missing_since_now_s) >= self.cfg.lost_timeout_s:
                self._on_missing(now)
                return
            if (self.state == HOLD and self.state_reason == "ODOM_BRACKET_INVALID"
                    and self.state_since_s is not None
                    and (now - self.state_since_s) > self.cfg.frame_max_age_s):
                self._cancel(CANCEL_STALE, "ODOM_BRACKET_INVALID_TIMEOUT", now)
                return
            if self._pending_eval is not None:
                target, people, stamp = self._pending_eval
                self._evaluate_target(target, people, stamp, now)
                if self.state not in LOCKED_STATES:
                    return
            # Periodic map/odom freshness checks while locked; fail closed.
            map_err = self._map_ready(now)
            if map_err is not None:
                self._cancel(CANCEL_STALE, map_err, now)
                return
            if not self._odom_history or (now - self._odom_history[-1].stamp_s) > self.cfg.odom_stale_timeout_s:
                self._cancel(CANCEL_STALE, "ODOM_STALE", now)
                return
        elif self.state == ARMED:
            if self._last_track_stamp_s is not None and (now - self._last_track_stamp_s) > self.cfg.frame_max_age_s:
                self.trigger.reset()
                self._set_state(ARMED, "WAITING_FOR_FRESH_FRAME", now)

    # ------------------------------------------------------------ enrollment
    def submit_enroll_event(self, event: EnrollEvent, now_s: float) -> bool:
        """Feed an external structured EnrollTrigger event (e.g. future hand plugin)."""
        if not self.active or self.state != ARMED or event is None:
            return False
        if not _finite(event.stamp_s) or float(event.stamp_s) <= 0.0:
            return False
        if (float(now_s) - float(event.stamp_s)) > self.cfg.frame_max_age_s or (float(event.stamp_s) - float(now_s)) > 1e-6:
            return False
        if not _finite(event.confidence) or event.confidence < 0.0 or event.confidence > 1.0:
            return False
        if not _finite(event.stable_s) or float(event.stable_s) < 0.8:
            return False
        # Only the most recent fresh observations are accepted.
        if self._last_track_stamp_s is None or abs(self._last_track_stamp_s - float(event.stamp_s)) > self.cfg.frame_max_age_s:
            return False
        target = None
        for p in self._last_valid_people:
            if p.object_id == event.target_id:
                target = p
                break
        if target is None:
            return False
        self._apply_enroll_event(event, self._last_valid_people, float(now_s))
        return True

    def _apply_enroll_event(self, event: EnrollEvent, valid_people: Sequence[PersonObservation], now_s: float) -> None:
        if self.state != ARMED:
            return
        target = None
        for p in valid_people:
            if p.object_id == event.target_id:
                target = p
                break
        if target is None:
            return
        # Do not let an external event bypass the single-person ambiguity check.
        for other in valid_people:
            if other.object_id != target.object_id and math.hypot(other.x_m - target.x_m, other.y_m - target.y_m) <= self.cfg.ambiguity_radius_m:
                return
        self._clear_lock()
        self.session_id += 1
        self.locked_id = int(target.object_id)
        self.locked_since_s = float(now_s)
        self.would_be_goal_count = 0
        self.would_be_supersede_count = 0
        self._missing_since_now_s = None
        self._lost_counterfactual_since_now_s = None
        self._set_state(ENROLLED, "ENROLLED", now_s)
        self.trigger.reset()
        self._evaluate_target(target, valid_people, float(self._last_frame_stamp_s if self._last_frame_stamp_s is not None else now_s), now_s)

    # ---------------------------------------------------------- state evaluation
    def _evaluate_target(self, target: PersonObservation, valid_people: Sequence[PersonObservation],
                         msg_stamp_s: float, now_s: float) -> None:
        self._pending_eval = None
        # 1) ambiguity takes precedence over normal follow/hold
        for other in valid_people:
            if other.object_id != target.object_id and math.hypot(other.x_m - target.x_m, other.y_m - target.y_m) <= self.cfg.ambiguity_radius_m:
                self._record_outcome("CANCEL_AMBIGUOUS")
                self._cancel(CANCEL_AMBIGUOUS, "SECOND_PERSON_WITHIN_AMBIGUITY_RADIUS", now_s)
                return
        d = math.hypot(target.x_m, target.y_m)
        if not _finite(d):
            self._record_outcome("CANCEL_STALE_NONFINITE_TARGET")
            self._cancel(CANCEL_STALE, "NONFINITE_TARGET_DISTANCE", now_s)
            return
        self.d_person_m = d
        if d < self.cfg.too_close_m:
            self._record_outcome("CANCEL_TOO_CLOSE")
            self._cancel(CANCEL_TOO_CLOSE, "DISTANCE_BELOW_TOO_CLOSE", now_s)
            return
        if d > self.cfg.follow_max_m:
            self._record_outcome("CANCEL_FAR")
            self._cancel(CANCEL_FAR, "DISTANCE_ABOVE_FOLLOW_MAX", now_s)
            return
        if d <= self.cfg.hold_max_m:
            self._record_outcome("HOLD_DISTANCE")
            self._set_state(HOLD, "DISTANCE_HOLD", now_s)
            return

        odom = self._interpolate_odom(msg_stamp_s)
        if odom is None:
            # Never extrapolate and never emit a goal in either HOLD state.
            # Only a missing upper bracket can be repaired by a later odom
            # sample; closed-bracket failures are a per-frame rejection.
            if self._odom_failure_reason == "NO_FUTURE_BRACKET":
                self._pending_eval = (target, tuple(valid_people), float(msg_stamp_s))
                self._set_state(HOLD, "WAITING_FOR_ODOM", now_s)
            else:
                self._pending_eval = None
                self.odom_reject_count += 1
                self._set_state(HOLD, "ODOM_BRACKET_INVALID", now_s)
            return
        map_err = self._map_ready(now_s)
        if map_err is not None:
            self._record_outcome("CANCEL_STALE_MAP")
            self._cancel(CANCEL_STALE, map_err, now_s)
            return

        cy = math.cos(odom.yaw_rad)
        sy = math.sin(odom.yaw_rad)
        px = odom.x_m + cy * target.x_m - sy * target.y_m
        py = odom.y_m + sy * target.x_m + cy * target.y_m
        rx, ry = odom.x_m, odom.y_m
        d_check = math.hypot(px - rx, py - ry)
        if abs(d_check - d) > 1e-6:
            self._record_outcome("CANCEL_STALE_ODOM")
            self._cancel(CANCEL_STALE, "ODOM_DISTANCE_INCONSISTENT", now_s)
            return

        # Select candidate target: sanitized breadcrumb trail when enabled and
        # sufficiently populated; otherwise classic robot->person line backoff.
        ux = (rx - px) / d
        uy = (ry - py) / d
        self.blocked_backoff_m = None
        self.blocked_backoff = None
        tx: Optional[float] = None
        ty: Optional[float] = None
        yaw: Optional[float] = None
        selected_mode = "line"
        selected_trail_arc: Optional[float] = None

        obs_rejected = False
        if self.cfg.trail_following_enabled is True:
            obs_rejected = self._update_trail(px, py, rx, ry, msg_stamp_s)
            if not obs_rejected:
                self._last_target_body_xy = (float(target.x_m), float(target.y_m))
            trail_pick = self._sample_trail_from_tail(self.cfg.goal_offset_m)
            if trail_pick is not None:
                cand_x, cand_y, cand_yaw = trail_pick
                clear = self._clearance(cand_x, cand_y)
                self.map_clearance_m = clear
                if clear is None:
                    self._record_outcome("CANCEL_STALE_MAP")
                    self._cancel(CANCEL_STALE, "MAP_EMPTY", now_s)
                    return
                if clear >= self.cfg.min_clearance_m:
                    tx, ty, yaw = cand_x, cand_y, cand_yaw
                    selected_mode = "trail"
                    selected_trail_arc = self.cfg.goal_offset_m
                else:
                    tfb = self._find_trail_fallback(px, py, rx, ry, self.cfg.goal_offset_m)
                    if tfb is not None:
                        fbx, fby, fbyaw, s_used, fclear = tfb
                        tx, ty, yaw = fbx, fby, fbyaw
                        selected_mode = "trail_fallback"
                        selected_trail_arc = s_used
                        self.map_clearance_m = fclear
                        self.blocked_backoff_m = float(s_used - self.cfg.goal_offset_m)
                        self.blocked_backoff = {
                            "original_x": float(cand_x),
                            "original_y": float(cand_y),
                            "original_clearance_m": float(clear),
                            "fallback_x": float(tx), "fallback_y": float(ty),
                            "fallback_clearance_m": float(fclear),
                            "distance_from_person_m": float(s_used),
                            "distance_from_robot_m": float(math.hypot(tx - rx, ty - ry)),
                            "lateral_deg": 0.0,
                            "guard_kind": GUARD_KIND,
                        }
            if obs_rejected and tx is None:
                # P1-2 / TASK-030.1 P2: when the current frame was rejected as
                # a depth spike or wall-pulled point and no valid trail target
                # was selected (short trail OR trail blocked simultaneously),
                # never fall through to line mode with the raw spike.
                self._record_outcome("HOLD_TRAIL_POINT_REJECTED")
                self._set_state(HOLD, "TARGET_BLOCKED", now_s)
                return

        if tx is None or ty is None:
            tx = px + self.cfg.goal_offset_m * ux
            ty = py + self.cfg.goal_offset_m * uy
            clear = self._clearance(tx, ty)
            self.map_clearance_m = clear
            if clear is None:
                self._record_outcome("CANCEL_STALE_MAP")
                self._cancel(CANCEL_STALE, "MAP_EMPTY", now_s)
                return
            if clear < self.cfg.min_clearance_m:
                fbx, fby, s_used, fclear = self._find_fallback(px, py, rx, ry, d)
                lateral_deg = 0.0
                if fbx is None and self.cfg.lateral_fallback_enabled is True:
                    fbx, fby, s_used, fclear, lateral_deg = self._find_lateral_fallback(px, py, rx, ry, d)
                if fbx is None:
                    if self.cfg.blocked_hold_instead_of_cancel is True:
                        self._record_outcome("HOLD_TARGET_BLOCKED")
                        self._set_state(HOLD, "TARGET_BLOCKED", now_s)
                        return
                    self._record_outcome("CANCEL_BLOCKED")
                    self._cancel(CANCEL_BLOCKED, "NO_FREE_TARGET_ALONG_LINE", now_s)
                    return
                tx, ty = fbx, fby
                selected_mode = "fallback"
                self.map_clearance_m = fclear
                self.blocked_backoff_m = float(s_used - self.cfg.goal_offset_m)
                self.blocked_backoff = {
                    "original_x": float(px + self.cfg.goal_offset_m * ux),
                    "original_y": float(py + self.cfg.goal_offset_m * uy),
                    "original_clearance_m": float(clear),
                    "fallback_x": float(tx), "fallback_y": float(ty),
                    "fallback_clearance_m": float(fclear),
                    "distance_from_person_m": float(s_used),
                    "distance_from_robot_m": float(math.hypot(tx - rx, ty - ry)),
                    "lateral_deg": float(lateral_deg),
                    "guard_kind": GUARD_KIND,
                }
            yaw = math.atan2(py - ty, px - tx)

        # A metre of noisy breadcrumb arc may give much less than a metre
        # of separation. Move back along the observed path, never past the
        # robot or through a returning person. Keep the stop if no fit exists.
        spacing_update = False
        self.goal_selection_mode = selected_mode
        if (self.cfg.trail_following_enabled
                and _segment_point_distance(rx, ry, tx, ty, px, py) < self.cfg.too_close_m):
            pick = None
            if (selected_trail_arc is not None and not obs_rejected
                    and math.hypot(tx - px, ty - py) < self.cfg.too_close_m
                    and (px - tx) * (tx - rx) + (py - ty) * (ty - ry) > 0.0):
                pick = self._spacing_target(rx, ry, px, py, selected_trail_arc)
            if pick is None:
                self._record_outcome("HOLD_GOAL_CROSSES_PERSON")
                self._set_state(HOLD, "DISTANCE_HOLD", now_s)
                return
            tx, ty, yaw, selected_trail_arc, self.map_clearance_m = pick
            self.goal_selection_mode = "trail_spacing"
            self.blocked_backoff = None
            self.blocked_backoff_m = selected_trail_arc - self.cfg.goal_offset_m
            prev = self.last_goal
            spacing_update = prev is not None and (
                _segment_point_distance(rx, ry, prev.x_m, prev.y_m, px, py) < self.cfg.too_close_m
                or not self._segment_clear(rx, ry, prev.x_m, prev.y_m))

        preview = None
        if (self.cfg.corner_coasting_enabled and self.cfg.trail_following_enabled
                and selected_mode == "trail" and not obs_rejected and not spacing_update
                and self._distance_stop_s is None and len(valid_people) == 1):
            preview = self._turn_preview(rx, ry, odom.yaw_rad, px, py, msg_stamp_s)
            if preview is not None:
                tx, ty, yaw, selected_trail_arc = preview
                self.map_clearance_m = self._clearance(tx, ty)
                self.goal_selection_mode = "turn_preview"

        # TASK-029.1: do not emit a shadow that the bridge's unchanged 0.60 m
        # short-path guard would certainly reject, and never advance last_goal
        # for such a non-issued target.  Once the person opens the gap this
        # frame is re-evaluated and the first valid target is emitted normally.
        if math.hypot(tx - rx, ty - ry) < self.cfg.min_goal_from_robot_m:
            self._trail_to_target_xy = []
            self._record_outcome("HOLD_GOAL_TOO_CLOSE_TO_ROBOT")
            self._set_state(HOLD, "GOAL_TOO_CLOSE_TO_ROBOT", now_s)
            return

        assert yaw is not None
        if self.cfg.trail_following_enabled is True:
            self._trail_to_target_xy = self._build_trail_to_target_xy(rx, ry, tx, ty, selected_trail_arc)
        resume = self._distance_stop_s is not None
        if resume:
            # Wait out the stop and navigation feedback cycle. Re-evaluate
            # from a new observation, including after intermediate odom holds.
            if (msg_stamp_s - self._distance_stop_s < 0.25 or obs_rejected
                    or now_s - msg_stamp_s > self.cfg.frame_max_age_s
                    or (self.goal_selection_mode != "trail_spacing"
                        and not self._safe_follow_prefix(rx, ry, tx, ty, px, py, selected_trail_arc))):
                self._trail_to_target_xy = []
                self._set_state(HOLD, "TARGET_BLOCKED", now_s)
                return
        self._set_state(FOLLOWING, "FOLLOWING", now_s)
        self._record_outcome("FOLLOWING")
        if self._maybe_emit_goal(tx, ty, yaw, msg_stamp_s, rx, ry,
                                 force=resume or spacing_update or preview is not None):
            self._distance_stop_s = None
            if spacing_update and not resume:
                self._spacing_update_stamp_s = float(msg_stamp_s)

    def _turn_preview(self, rx: float, ry: float, robot_yaw: float,
                      px: float, py: float, stamp_s: float):
        """Move the reference endpoint around a visible bend, not just its yaw."""
        old = self.last_goal
        if old is None or stamp_s - old.stamp_s < 0.35 or len(self._trail) < 3:
            return None
        bearing = _wrap_angle(math.atan2(py - ry, px - rx) - robot_yaw)
        if not math.radians(15) <= abs(bearing) < math.pi / 2:
            return None
        # Use a chord across several accepted steps rather than a single
        # lateral jump. A person already moving inward must not pull the turn.
        behind = self._point_at_arc_from_tail(0.45)
        if behind is None:
            return None
        tail = self._trail[-1]
        dx, dy = tail.x_m - behind[0], tail.y_m - behind[1]
        side = math.copysign(1.0, bearing)
        lateral = side * (math.cos(robot_yaw) * dy - math.sin(robot_yaw) * dx)
        if lateral < 0.15 or side * _wrap_angle(math.atan2(dy, dx) - robot_yaw - bearing) <= 0:
            return None
        old_error = abs(_wrap_angle(math.atan2(old.y_m - ry, old.x_m - rx)
                                    - math.atan2(py - ry, px - rx)))
        # Up to 10 cm of anticipation at the live 1 m offset. Check actual
        # separation, not just arc length, on noisy or tightly curved trails.
        margin = max(self.cfg.too_close_m, self.cfg.fallback_min_person_distance_m)
        weight = min(1.0, (abs(bearing) - math.radians(15)) / math.radians(15))
        offset = self.cfg.goal_offset_m
        arc = min(offset, max(margin, offset * (1.0 - 0.1 * weight)))
        while True:
            sample = self._sample_trail_from_tail(arc)
            if sample is None:
                return None
            x, y, yaw = sample
            error = abs(_wrap_angle(math.atan2(y - ry, x - rx) - math.atan2(py - ry, px - rx)))
            if (old_error - error >= math.radians(2)
                    and math.hypot(x - old.x_m, y - old.y_m) >= 0.12
                    and math.hypot(x - rx, y - ry) >= self.cfg.min_goal_from_robot_m
                    and _segment_point_distance(rx, ry, x, y, px, py) >= margin):
                if self._safe_follow_prefix(rx, ry, x, y, px, py, arc):
                    return x, y, yaw, arc
                return None
            if arc >= offset:
                return None
            arc = min(offset, arc + self.cfg.fallback_step_m)

    def _safe_follow_prefix(self, rx: float, ry: float, tx: float, ty: float,
                            px: float, py: float, arc: Optional[float]) -> bool:
        """Check the direct chord and each segment of the replacement path."""
        if not self._segment_clear(rx, ry, tx, ty):
            return False
        path = self._build_trail_to_target_xy(rx, ry, tx, ty, arc)
        if len(path) == 2:
            return _segment_point_distance(rx, ry, tx, ty, px, py) >= self.cfg.too_close_m
        path[0], path[-1] = [rx, ry], [tx, ty]
        return all(_segment_point_distance(*a, *b, px, py) >= self.cfg.too_close_m
                   and self._segment_clear(*a, *b) for a, b in zip(path, path[1:]))

    def _spacing_target(self, rx: float, ry: float, px: float, py: float, start_arc: float):
        total = self._trail_length()
        arc = start_arc
        min_step = max(self.cfg.min_goal_from_robot_m, self.cfg.fallback_robot_margin_m)
        while arc < total:
            arc = min(total, arc + self.cfg.fallback_step_m)
            sample = self._sample_trail_from_tail(arc)
            if sample is None:
                break
            x, y, yaw = sample
            if ((x - rx) * (px - rx) + (y - ry) * (py - ry) <= 0.0
                    or math.hypot(x - rx, y - ry) < min_step):
                break
            if (_segment_point_distance(rx, ry, x, y, px, py)
                    < max(self.cfg.fallback_min_person_distance_m, self.cfg.too_close_m)):
                continue
            # Bound the expensive cloud checks to one candidate per frame.
            if self._safe_follow_prefix(rx, ry, x, y, px, py, arc):
                return x, y, yaw, arc, self._clearance(x, y)
            break
        return None

    def _find_fallback(self, px: float, py: float, rx: float, ry: float, d: float):
        """Search along person->robot for the first point with positive proxy clearance.

        Allowed s (distance from person) is [goal_offset, d - robot_margin];
        every candidate must also be >= fallback_min_person_distance_m which
        is already satisfied by the 1.5 m start.  Returns (x,y,s,clearance) or
        (None,None,None,None).
        """
        s_max = d - self.cfg.fallback_robot_margin_m
        s = max(self.cfg.goal_offset_m, self.cfg.fallback_min_person_distance_m)
        if s_max < s:
            return None, None, None, None
        ux = (rx - px) / d
        uy = (ry - py) / d
        while s <= s_max + 1e-9:
            x = px + s * ux
            y = py + s * uy
            clearance = self._clearance(x, y)
            if clearance is not None and clearance >= self.cfg.min_clearance_m:
                return x, y, s, clearance
            s += self.cfg.fallback_step_m
        return None, None, None, None

    def _find_lateral_fallback(self, px: float, py: float, rx: float, ry: float, d: float):
        """Search symmetric arc candidates around the person when a chair blocks the line.

        Keeps the standoff radius from the person and lets scan_planner handle
        path obstacle avoidance to the clear landing spot beside the obstacle.
        """
        r_off = max(self.cfg.goal_offset_m, self.cfg.fallback_min_person_distance_m)
        min_robot_dist = max(self.cfg.fallback_robot_margin_m, self.cfg.min_goal_from_robot_m)
        base_ang = math.atan2(ry - py, rx - px)
        for deg in (20.0, -20.0, 40.0, -40.0, 60.0, -60.0, 80.0, -80.0):
            ang = base_ang + math.radians(deg)
            x = px + r_off * math.cos(ang)
            y = py + r_off * math.sin(ang)
            if math.hypot(x - rx, y - ry) < min_robot_dist:
                continue
            clearance = self._clearance(x, y)
            if clearance is not None and clearance >= self.cfg.min_clearance_m:
                return x, y, r_off, clearance, deg
        return None, None, None, None, 0.0

    # ------------------------------------------------------------ trail logic
    def _trail_length(self) -> float:
        total = 0.0
        for i in range(1, len(self._trail)):
            a, b = self._trail[i - 1], self._trail[i]
            total += math.hypot(b.x_m - a.x_m, b.y_m - a.y_m)
        return total

    def _trim_trail(self, rx: float, ry: float) -> None:
        if len(self._trail) <= 1:
            return
        # 1) Prune stale points far behind the robot's closest trail point.
        best_i = 0
        best_d = float("inf")
        for i, pt in enumerate(self._trail):
            dist = math.hypot(pt.x_m - rx, pt.y_m - ry)
            if dist < best_d:
                best_d = dist
                best_i = i
        keep_from = best_i
        behind_acc = 0.0
        while keep_from > 0:
            a, b = self._trail[keep_from - 1], self._trail[keep_from]
            seg = math.hypot(b.x_m - a.x_m, b.y_m - a.y_m)
            if behind_acc + seg > self.cfg.trail_behind_robot_margin_m:
                break
            behind_acc += seg
            keep_from -= 1
        if keep_from > 0:
            del self._trail[:keep_from]
        # 2) Enforce max retained arc length from the tail backward.
        acc = 0.0
        cut = 0
        for i in range(len(self._trail) - 1, 0, -1):
            a, b = self._trail[i - 1], self._trail[i]
            acc += math.hypot(b.x_m - a.x_m, b.y_m - a.y_m)
            if acc > self.cfg.trail_max_length_m:
                cut = i
                break
        if cut > 0:
            del self._trail[:cut]

    def _update_trail(self, px: float, py: float, rx: float, ry: float, stamp_s: float) -> bool:
        """Update breadcrumb trail with flyer/reloc/loop guards.

        Returns True iff the current observation was rejected as a spike or
        obstacle-pulled point (so callers must not feed the raw spike to line mode).
        """
        # 1) P1-1 (TASK-030.1): speed-compensated relocalization jump check.
        #    Normal 0.70 m/s cruising across a 0.25-0.45 s gap moves > 0.15 m
        #    and must NOT falsely wipe the trail.
        if self._last_eval_odom is not None:
            prev_t, prev_rx, prev_ry = self._last_eval_odom
            odom_dt = float(stamp_s) - prev_t
            jump_thresh = max(self.cfg.trail_odom_jump_reset_m, 1.2 * max(odom_dt, 0.0) + 0.10)
            if 0.0 < odom_dt < 0.5 and math.hypot(rx - prev_rx, ry - prev_ry) > jump_thresh:
                self._trail.clear()
                self._trail_suspect = None
                self._last_obs_map = None
                self.trail_odom_reset_count += 1
        self._last_eval_odom = (float(stamp_s), float(rx), float(ry))

        # 2) Optional static-map entry clearance check (disabled by default on
        #    live LiDAR /map_pointcloud because the tracked person's own body
        #    produces points at (px, py); target clearance 1 m behind the person
        #    is still enforced by _clearance(tx, ty) >= min_clearance_m).
        if self.cfg.trail_entry_min_clearance_m > 0.0:
            entry_clear = self._clearance(px, py)
            if entry_clear is None or entry_clear < self.cfg.trail_entry_min_clearance_m:
                self._trail_suspect = None
                self._trim_trail(rx, ry)
                return True

        if not self._trail:
            self._trail.append(TrailPoint(float(stamp_s), float(px), float(py)))
            self._last_obs_map = (float(stamp_s), float(px), float(py))
            self._trail_suspect = None
            return False

        tail = self._trail[-1]
        step = math.hypot(px - tail.x_m, py - tail.y_m)

        # P1-2 (TASK-030.1): evaluate frame-to-frame speed against the previous
        # accepted observation (not tail.stamp_s), catching sudden spikes after
        # standing still for > 1 s.
        if self._last_obs_map is not None:
            obs_dt = max(float(stamp_s) - self._last_obs_map[0], 1e-3)
            obs_step = math.hypot(px - self._last_obs_map[1], py - self._last_obs_map[2])
            obs_speed = obs_step / obs_dt
        else:
            obs_dt = max(float(stamp_s) - tail.stamp_s, 1e-3)
            obs_step = step
            obs_speed = step / obs_dt

        tail_dt = max(float(stamp_s) - tail.stamp_s, 1e-3)
        tail_speed = step / tail_dt
        is_flyer = (
            step > self.cfg.trail_max_step_m
            or obs_step > self.cfg.trail_max_step_m
            or obs_speed > self.cfg.trail_max_speed_mps
            or tail_speed > self.cfg.trail_max_speed_mps
        )
        if is_flyer:
            if (self._trail_suspect is not None
                    and math.hypot(px - self._trail_suspect[0], py - self._trail_suspect[1])
                    <= self.cfg.trail_flyer_cluster_radius_m):
                cnt = self._trail_suspect[2] + 1
                if cnt < self.cfg.trail_flyer_confirm_frames:
                    self._trail_suspect = (float(px), float(py), cnt)
                    self.trail_flyer_reject_count += 1
                    self._trim_trail(rx, ry)
                    return True
                self._trail_suspect = None
            else:
                self._trail_suspect = (float(px), float(py), 1)
                self.trail_flyer_reject_count += 1
                self._trim_trail(rx, ry)
                return True
        else:
            self._trail_suspect = None

        self._last_obs_map = (float(stamp_s), float(px), float(py))
        if step < self.cfg.trail_min_step_m:
            self._trim_trail(rx, ry)
            return False

        # 3) P2-1 (TASK-030.1): Loop pruning — scan ALL earlier matching points
        #    and keep the smallest prune_idx so wide hairpins leave no stub.
        arc_back = 0.0
        prune_idx: Optional[int] = None
        for k in range(len(self._trail) - 2, -1, -1):
            a, b = self._trail[k], self._trail[k + 1]
            arc_back += math.hypot(b.x_m - a.x_m, b.y_m - a.y_m)
            d_new = math.hypot(px - a.x_m, py - a.y_m)
            if d_new <= self.cfg.trail_loop_prune_radius_m:
                d_tail = math.hypot(tail.x_m - a.x_m, tail.y_m - a.y_m)
                if arc_back > 2.0 * self.cfg.trail_loop_prune_radius_m or d_new + 1e-6 < d_tail:
                    prune_idx = k
        if prune_idx is not None:
            del self._trail[prune_idx + 1:]
            self.trail_loop_prune_count += 1

        self._trail.append(TrailPoint(float(stamp_s), float(px), float(py)))
        self._trim_trail(rx, ry)
        return False

    def _point_at_arc_from_tail(self, arc_from_tail: float) -> Optional[Tuple[float, float, float]]:
        if len(self._trail) < 2 or arc_from_tail < 0.0:
            return None
        rem = float(arc_from_tail)
        for i in range(len(self._trail) - 1, 0, -1):
            p_prev = self._trail[i - 1]
            p_next = self._trail[i]
            dx = p_next.x_m - p_prev.x_m
            dy = p_next.y_m - p_prev.y_m
            seg = math.hypot(dx, dy)
            if seg <= 1e-9:
                continue
            if rem <= seg + 1e-9:
                frac = max(0.0, min(1.0, rem / seg))
                x = p_next.x_m - frac * dx
                y = p_next.y_m - frac * dy
                return x, y, math.atan2(dy, dx)
            rem -= seg
        return None

    def _sample_trail_from_tail(self, arc_from_tail: float) -> Optional[Tuple[float, float, float]]:
        base = self._point_at_arc_from_tail(arc_from_tail)
        if base is None:
            return None
        x, y, seg_yaw = base
        # P2-2 (TASK-030.1): compute heading over a ~0.40 m forward chord along
        # the trail to suppress +/-20 deg jitter on 0.12 m micro-segments.
        ahead = self._point_at_arc_from_tail(max(0.0, float(arc_from_tail) - 0.40))
        if ahead is not None:
            cdx = ahead[0] - x
            cdy = ahead[1] - y
            if math.hypot(cdx, cdy) >= 0.15:
                return x, y, math.atan2(cdy, cdx)
        return x, y, seg_yaw

    def _find_trail_fallback(self, px: float, py: float, rx: float, ry: float, start_s: float):
        total = self._trail_length()
        min_robot_dist = max(self.cfg.fallback_robot_margin_m, self.cfg.min_goal_from_robot_m)
        s = float(start_s) + self.cfg.fallback_step_m
        while s <= total + 1e-9:
            s_clamped = min(s, total)
            sample = self._sample_trail_from_tail(s_clamped)
            if sample is not None:
                x, y, yaw = sample
                # P2-2 (TASK-030.1): verify Euclidean distance to person too.
                if (math.hypot(x - rx, y - ry) >= min_robot_dist
                        and math.hypot(x - px, y - py) >= self.cfg.fallback_min_person_distance_m):
                    clearance = self._clearance(x, y)
                    if clearance is not None and clearance >= self.cfg.min_clearance_m:
                        return x, y, yaw, s_clamped, clearance
            s += self.cfg.fallback_step_m
        return None

    def _build_trail_to_target_xy(self, rx: float, ry: float, tx: float, ty: float,
                                  arc_from_tail: Optional[float]) -> List[List[float]]:
        """P2-3 (TASK-030.1): export a polyline from robot to (tx, ty) only."""
        pts: List[List[float]] = [[round(float(rx), 3), round(float(ry), 3)]]
        if arc_from_tail is not None and len(self._trail) >= 2:
            # Collect trail vertices from the robot-side prefix up to the cut.
            total = self._trail_length()
            target_from_head = max(0.0, total - float(arc_from_tail))
            best_i = min(range(len(self._trail)),
                         key=lambda idx: math.hypot(self._trail[idx].x_m - rx, self._trail[idx].y_m - ry))
            acc = 0.0
            for i in range(len(self._trail)):
                if i > 0:
                    acc += math.hypot(self._trail[i].x_m - self._trail[i - 1].x_m,
                                      self._trail[i].y_m - self._trail[i - 1].y_m)
                if i < best_i or acc > target_from_head - 0.05:
                    continue
                px_r, py_r = round(self._trail[i].x_m, 3), round(self._trail[i].y_m, 3)
                if math.hypot(px_r - pts[-1][0], py_r - pts[-1][1]) >= 0.05:
                    pts.append([px_r, py_r])
        end_pt = [round(float(tx), 3), round(float(ty), 3)]
        if math.hypot(end_pt[0] - pts[-1][0], end_pt[1] - pts[-1][1]) >= 0.02 or len(pts) < 2:
            pts.append(end_pt)
        return pts

    # ---------------------------------------------------------------- outbox
    def has_pending_trail_goal(self) -> bool:
        return self.cfg.trail_following_enabled and bool(self._goals)

    def pop_shadow_goals(self) -> List[GoalShadow]:
        out = list(self._goals)
        self._goals.clear()
        return out

    def _record_outcome(self, outcome: str) -> None:
        self.last_outcome = outcome
        self.outcome_counts[outcome] = self.outcome_counts.get(outcome, 0) + 1

    def status_dict(self, now_s: Optional[float] = None) -> Dict[str, object]:
        if now_s is not None and _finite(now_s):
            if self._last_track_stamp_s is not None:
                self.frame_age_ms = (float(now_s) - self._last_track_stamp_s) * 1000.0
            if self._map_stamp_s is not None:
                map_age = float(now_s) - self._map_stamp_s
                if -MAP_NEGATIVE_JITTER_S <= map_age < 0.0:
                    map_age = 0.0
                self.map_age_ms = map_age * 1000.0
        last = self.last_goal
        return {
            "enabled": bool(self.cfg.enabled),
            "dry_run": bool(self.cfg.dry_run),
            "state": self.state,
            "state_seq": int(self.state_seq),
            "state_reason": self.state_reason,
            "state_since_s": _finite_or_none(self.state_since_s),
            "locked_id": self.locked_id,
            "target_id": self.locked_id,
            "session_id": int(self.session_id),
            "locked_since_s": _finite_or_none(self.locked_since_s),
            "d_person": _finite_or_none(self.d_person_m),
            "d_person_m": _finite_or_none(self.d_person_m),
            "frame_age_ms": _finite_or_none(self.frame_age_ms),
            "odom_dt_ms": _finite_or_none(self.odom_dt_ms),
            "odom_bracket_gap_ms": _finite_or_none(self.odom_bracket_gap_ms),
            "map_age_ms": _finite_or_none(self.map_age_ms),
            "map_clearance_m": _finite_or_none(self.map_clearance_m),
            "odom_error": self._odom_error,
            "odom_reject_count": int(self.odom_reject_count),
            "map_invalid_reason": self._map_invalid_reason,
            "guard_kind": self.guard_kind,
            "blocked_backoff_m": _finite_or_none(self.blocked_backoff_m),
            "blocked_backoff": self.blocked_backoff,
            "would_be_goal_count": int(self.would_be_goal_count),
            "would_be_supersede_count": int(self.would_be_supersede_count),
            "would_be_supersede_note": "hypothetical; no planner feedback in shadow",
            "last_goal_shadow_xy": None if last is None else [float(last.x_m), float(last.y_m)],
            "last_goal_shadow_yaw": None if last is None else float(last.yaw_rad),
            "last_goal_source_stamp_s": _finite_or_none(self.last_goal_stamp_s),
            "lost_05s_counterfactual": int(self.lost_05s_counterfactual),
            "last_command": self.last_command,
            "last_command_result": self.last_command_result,
            "last_command_time_s": _finite_or_none(self.last_command_time_s),
            "auto_rearm_after_lost": bool(self.cfg.auto_rearm_after_lost),
            "trail_following_enabled": bool(self.cfg.trail_following_enabled),
            "goal_selection_mode": self.goal_selection_mode,
            "spacing_update_stamp_s": self._spacing_update_stamp_s,
            "distance_resume_pending": self._distance_stop_s is not None,
            "trail_point_count": len(self._trail),
            "trail_length_m": round(self._trail_length(), 3),
            "trail_flyer_reject_count": int(self.trail_flyer_reject_count),
            "trail_odom_reset_count": int(self.trail_odom_reset_count),
            "trail_loop_prune_count": int(self.trail_loop_prune_count),
            "trail_polyline_xy": [[round(p.x_m, 3), round(p.y_m, 3)] for p in self._trail],
            "trail_to_target_xy": [list(pt) for pt in self._trail_to_target_xy],
            "corner_coasting_enabled": bool(self.cfg.corner_coasting_enabled),
            "coast_spatial_reacquire_enabled": bool(self.cfg.coast_spatial_reacquire_enabled),
            "coasting_active": (self.state == COASTING_CORNER),
            "coasting_elapsed_s": (round(max(0.0, float(now_s) - self._coast_start_s), 3)
                                   if (self.state == COASTING_CORNER and self._coast_start_s is not None and now_s is not None)
                                   else 0.0),
            "coasting_dist_m": round(self._coast_last_dist_m, 3),
            "coast_anchor_index": self._coast_anchor_idx,
            "corner_coast_enter_count": int(self.corner_coast_enter_count),
            "corner_recapture_same_id_count": int(self.corner_recapture_same_id_count),
            "corner_recapture_cross_id_count": int(self.corner_recapture_cross_id_count),
            "corner_oncoming_reject_count": int(self.corner_oncoming_reject_count),
            "trigger_name": str(getattr(self.trigger, "name", type(self.trigger).__name__)),
            "trigger_is_placeholder": isinstance(self.trigger, FrontZoneStandTrigger),
        }


# --------------------------------------------------------------------------
# ROS1 thin wrapper (only run when this file is executed as a ROS node)
# --------------------------------------------------------------------------

def _get_float_param(name: str, default: float) -> float:
    import rospy
    return float(rospy.get_param(name, default))


def _load_node_config() -> Optional[PersonFollowConfig]:
    import rospy
    raw_enabled = rospy.get_param("~enabled", False)
    raw_dry_run = rospy.get_param("~dry_run", True)
    if raw_dry_run is not True:
        rospy.logfatal("person_follow_goal_node: phase-1 requires ~dry_run to be strictly True; refusing to start.")
        return None
    if raw_enabled is not True and raw_enabled is not False:
        rospy.logfatal("person_follow_goal_node: ~enabled must be a bool; refusing to start.")
        return None
    raw_auto_rearm = rospy.get_param("~auto_rearm_after_lost", False)
    if raw_auto_rearm is not True and raw_auto_rearm is not False:
        rospy.logfatal("person_follow_goal_node: ~auto_rearm_after_lost must be a bool; refusing to start.")
        return None
    raw_lateral_fb = rospy.get_param("~lateral_fallback_enabled", False)
    if raw_lateral_fb is not True and raw_lateral_fb is not False:
        rospy.logfatal("person_follow_goal_node: ~lateral_fallback_enabled must be a bool; refusing to start.")
        return None
    raw_blocked_hold = rospy.get_param("~blocked_hold_instead_of_cancel", False)
    if raw_blocked_hold is not True and raw_blocked_hold is not False:
        rospy.logfatal("person_follow_goal_node: ~blocked_hold_instead_of_cancel must be a bool; refusing to start.")
        return None
    raw_trail = rospy.get_param("~trail_following_enabled", False)
    if raw_trail is not True and raw_trail is not False:
        rospy.logfatal("person_follow_goal_node: ~trail_following_enabled must be a bool; refusing to start.")
        return None
    raw_corner_coast = rospy.get_param("~corner_coasting_enabled", False)
    if raw_corner_coast is not True and raw_corner_coast is not False:
        rospy.logfatal("person_follow_goal_node: ~corner_coasting_enabled must be a bool; refusing to start.")
        return None
    raw_coast_reacq = rospy.get_param("~coast_spatial_reacquire_enabled", False)
    if raw_coast_reacq is not True and raw_coast_reacq is not False:
        rospy.logfatal("person_follow_goal_node: ~coast_spatial_reacquire_enabled must be a bool; refusing to start.")
        return None
    cfg = PersonFollowConfig(
        enabled=(raw_enabled is True),
        dry_run=True,
        enroll_x_min_m=_get_float_param("~enroll_x_min_m", 1.2),
        enroll_x_max_m=_get_float_param("~enroll_x_max_m", 2.2),
        enroll_y_abs_max_m=_get_float_param("~enroll_y_abs_max_m", 0.5),
        confirm_duration_s=_get_float_param("~confirm_duration_s", 1.0),
        enroll_max_frame_gap_s=_get_float_param("~enroll_max_frame_gap_s", 0.25),
        frame_max_age_s=_get_float_param("~frame_max_age_s", 0.25),
        lost_timeout_s=_get_float_param("~lost_timeout_s", 0.3),
        counterfactual_lost_timeout_s=_get_float_param("~counterfactual_lost_timeout_s", 0.5),
        auto_rearm_after_lost=(raw_auto_rearm is True),
        auto_rearm_delay_s=_get_float_param("~auto_rearm_delay_s", 0.5),
        ambiguity_radius_m=_get_float_param("~ambiguity_radius_m", 0.6),
        too_close_m=_get_float_param("~too_close_m", 1.1),
        hold_max_m=_get_float_param("~hold_max_m", 1.6),
        follow_max_m=_get_float_param("~follow_max_m", 3.5),
        goal_offset_m=_get_float_param("~goal_offset_m", 1.5),
        goal_min_displacement_m=_get_float_param("~goal_min_displacement_m", 1.0),
        goal_min_interval_s=_get_float_param("~goal_min_interval_s", 1.0),
        min_goal_from_robot_m=_get_float_param("~min_goal_from_robot_m", 0.0),
        odom_history_s=_get_float_param("~odom_history_s", 2.0),
        odom_max_nearest_dt_s=_get_float_param("~odom_max_nearest_dt_s", 0.05),
        odom_max_bracket_gap_s=_get_float_param("~odom_max_bracket_gap_s", 0.20),
        odom_stale_timeout_s=_get_float_param("~odom_stale_timeout_s", 0.25),
        map_max_age_s=_get_float_param("~map_max_age_s", 0.25),
        min_clearance_m=_get_float_param("~min_clearance_m", 0.25),
        fallback_robot_margin_m=_get_float_param("~fallback_robot_margin_m", 0.45),
        fallback_min_person_distance_m=_get_float_param("~fallback_min_person_distance_m", 1.1),
        fallback_step_m=_get_float_param("~fallback_step_m", 0.04),
        lateral_fallback_enabled=(raw_lateral_fb is True),
        blocked_hold_instead_of_cancel=(raw_blocked_hold is True),
        trail_following_enabled=(raw_trail is True),
        trail_min_step_m=_get_float_param("~trail_min_step_m", 0.12),
        trail_max_step_m=_get_float_param("~trail_max_step_m", 0.60),
        trail_max_speed_mps=_get_float_param("~trail_max_speed_mps", 2.5),
        trail_flyer_confirm_frames=int(rospy.get_param("~trail_flyer_confirm_frames", 2)),
        trail_flyer_cluster_radius_m=_get_float_param("~trail_flyer_cluster_radius_m", 0.25),
        trail_entry_min_clearance_m=_get_float_param("~trail_entry_min_clearance_m", 0.0),
        trail_odom_jump_reset_m=_get_float_param("~trail_odom_jump_reset_m", 0.15),
        trail_loop_prune_radius_m=_get_float_param("~trail_loop_prune_radius_m", 0.35),
        trail_behind_robot_margin_m=_get_float_param("~trail_behind_robot_margin_m", 0.40),
        trail_max_length_m=_get_float_param("~trail_max_length_m", 6.0),
        corner_coasting_enabled=(raw_corner_coast is True),
        corner_coast_enter_s=_get_float_param("~corner_coast_enter_s", 0.25),
        corner_edge_bearing_deg=_get_float_param("~corner_edge_bearing_deg", 20.0),
        corner_min_trail_ahead_m=_get_float_param("~corner_min_trail_ahead_m", 0.35),
        corner_coast_max_duration_s=_get_float_param("~corner_coast_max_duration_s", 2.5),
        corner_coast_max_dist_m=_get_float_param("~corner_coast_max_dist_m", 1.4),
        corner_coast_end_tol_m=_get_float_param("~corner_coast_end_tol_m", 0.35),
        coast_spatial_reacquire_enabled=(raw_coast_reacq is True),
        coast_reacquire_confirm_frames=int(rospy.get_param("~coast_reacquire_confirm_frames", 3)),
        coast_reacquire_min_span_s=_get_float_param("~coast_reacquire_min_span_s", 0.15),
        coast_reacquire_ambiguity_radius_m=_get_float_param("~coast_reacquire_ambiguity_radius_m", 1.5),
        coast_oncoming_speed_mps=_get_float_param("~coast_oncoming_speed_mps", 0.35),
        status_period_s=_get_float_param("~status_period_s", 0.2),
    )
    cfg.validate()
    return cfg


def _ros_obs_to_person(obj: object, msg_frame_id: str) -> PersonObservation:
    header = getattr(obj, "header", None)
    frame = str(getattr(header, "frame_id", "") or msg_frame_id)
    pos = getattr(getattr(obj, "pose", None), "position", None)
    return PersonObservation(
        object_id=int(getattr(obj, "id", 0)),
        label=str(getattr(obj, "label", "")),
        is_valid=bool(getattr(obj, "is_valid", False)),
        frame_id=frame,
        x_m=float(getattr(pos, "x", float("nan"))),
        y_m=float(getattr(pos, "y", float("nan"))),
        score=float(getattr(obj, "score", 0.0)),
    )


def _ros_stamp_s(header: object) -> float:
    return float(header.stamp.to_sec())


def _clearance_python(points: Sequence[Tuple[float, float]], x: float, y: float) -> Optional[float]:
    """Pure-Python nearest-point distance; None for empty/non-finite input."""
    if not points or not (_finite(x) and _finite(y)):
        return None
    best = None
    for p in points:
        try:
            px, py = float(p[0]), float(p[1])
        except (TypeError, ValueError, IndexError):
            return None
        if not (_finite(px) and _finite(py)):
            return None
        d = math.hypot(px - float(x), py - float(y))
        if best is None or d < best:
            best = d
    return best


def _clearance_numpy(points: Sequence[Tuple[float, float]], x: float, y: float) -> Optional[float]:
    """Optional NumPy nearest-point path; same None-on-invalid contract."""
    if _np is None:
        return None
    arr = _np.asarray(points, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] == 0:
        return None
    if not (_finite(x) and _finite(y)):
        return None
    if not bool(_np.all(_np.isfinite(arr))):
        return None
    return float(_np.min(_np.hypot(arr[:, 0] - float(x), arr[:, 1] - float(y))))


def _map_parse_needed(state: str) -> bool:
    """The full point-cloud parse is needed only while armed or locked."""
    return state == ARMED or state in LOCKED_STATES


def _pointcloud_xy_for_state(state: str, msg: object) -> Optional[List[Tuple[float, float]]]:
    """Skip per-point cloud parsing entirely in IDLE and latched CANCEL states."""
    if not _map_parse_needed(state):
        return None
    return _pointcloud_xy(msg)


def _pointcloud_xy(msg: object, use_numpy: bool = True) -> List[Tuple[float, float]]:
    import struct
    fields = list(getattr(msg, "fields", []))
    offsets = {str(f.name): int(f.offset) for f in fields}
    if "x" not in offsets or "y" not in offsets:
        return []
    step = int(msg.point_step)
    data = bytes(msg.data)
    count = int(msg.width) * int(msg.height)
    xo, yo = offsets["x"], offsets["y"]
    if step <= 0 or count <= 0 or len(data) < count * step:
        return []
    if xo < 0 or yo < 0 or xo + 4 > step or yo + 4 > step:
        return []
    if use_numpy and _np is not None:
        try:
            dtype = _np.dtype({"names": ["x", "y"], "formats": ["<f4", "<f4"],
                               "offsets": [xo, yo], "itemsize": step})
            vals = _np.frombuffer(data, dtype=dtype, count=count)
            return [(float(a), float(b)) for a, b in zip(vals["x"].tolist(), vals["y"].tolist())]
        except Exception:
            pass  # fall through to the guaranteed pure-Python path
    pts: List[Tuple[float, float]] = []
    for i in range(count):
        base = i * step
        x = struct.unpack_from("<f", data, base + xo)[0]
        y = struct.unpack_from("<f", data, base + yo)[0]
        pts.append((float(x), float(y)))
    return pts


def main() -> None:
    import rospy
    from g1_perception_msgs.msg import TrackedObject3DArray
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import String

    rospy.init_node("person_follow_goal_node", anonymous=False)
    cfg = _load_node_config()
    if cfg is None:
        return
    if not cfg.enabled:
        rospy.loginfo("person_follow_goal_node disabled by default (~enabled:=false); no subscriptions/publishers created.")
        rospy.spin()
        return

    try:
        goal_topic = validate_shadow_topic(str(rospy.get_param("~goal_shadow_topic", DEFAULT_GOAL_SHADOW_TOPIC)))
        status_topic = validate_shadow_topic(str(rospy.get_param("~status_topic", DEFAULT_STATUS_TOPIC)))
        command_topic = validate_shadow_topic(str(rospy.get_param("~command_topic", DEFAULT_COMMAND_TOPIC)))
    except ValueError as exc:
        rospy.logfatal("person_follow_goal_node: unsafe topic parameter rejected: %s", exc)
        return

    core = PersonFollowCore(cfg, FrontZoneStandTrigger(cfg))
    # rospy callbacks may be delivered from different threads.  One re-entrant
    # lock covers every core.* access and the two bound ROS I/O helpers.
    core_lock = threading.RLock()
    goal_pub = rospy.Publisher(goal_topic, PoseStamped, queue_size=10)
    status_pub = rospy.Publisher(status_topic, String, queue_size=10)
    last_status_now = [0.0]

    def publish_status(now_s: float, force: bool = False) -> None:
        with core_lock:
            if not force and (now_s - last_status_now[0]) < cfg.status_period_s:
                return
            last_status_now[0] = float(now_s)
            try:
                status_pub.publish(String(data=json.dumps(core.status_dict(now_s), sort_keys=True,
                                                          separators=(",", ":"), ensure_ascii=False)))
            except Exception as exc:  # pragma: no cover - defensive ROS boundary
                rospy.logerr("person_follow_goal_node: status publish failed: %s", exc)

    def drain_goals() -> None:
        with core_lock:
            for g in core.pop_shadow_goals():
                msg = PoseStamped()
                msg.header.stamp = rospy.Time.from_sec(float(g.stamp_s))
                msg.header.frame_id = "map"
                msg.pose.position.x = float(g.x_m)
                msg.pose.position.y = float(g.y_m)
                msg.pose.position.z = 0.0
                msg.pose.orientation.x = 0.0
                msg.pose.orientation.y = 0.0
                msg.pose.orientation.z = math.sin(float(g.yaw_rad) / 2.0)
                msg.pose.orientation.w = math.cos(float(g.yaw_rad) / 2.0)
                goal_pub.publish(msg)

    def on_tracks(msg: TrackedObject3DArray) -> None:
        with core_lock:
            now = rospy.Time.now().to_sec()
            header = msg.header
            people = [_ros_obs_to_person(o, str(header.frame_id)) for o in msg.objects]
            prev_seq = core.state_seq
            core.on_tracks(people, str(header.frame_id), _ros_stamp_s(header), now)
            if core.state_seq != prev_seq or core.has_pending_trail_goal():
                publish_status(now, force=True)
                drain_goals()
            else:
                drain_goals()
                publish_status(now)

    def on_odom(msg: Odometry) -> None:
        with core_lock:
            now = rospy.Time.now().to_sec()
            q = msg.pose.pose.orientation
            p = msg.pose.pose.position
            sample = OdomSample(stamp_s=_ros_stamp_s(msg.header), x_m=float(p.x), y_m=float(p.y),
                                qx=float(q.x), qy=float(q.y), qz=float(q.z), qw=float(q.w),
                                frame_id=str(msg.header.frame_id), child_frame_id=str(msg.child_frame_id))
            prev_seq = core.state_seq
            core.on_odom(sample, now)
            # A deferred odom-bracket evaluation may emit a shadow goal or a cancel.
            if core.state_seq != prev_seq or core.has_pending_trail_goal():
                publish_status(now, force=True)
                drain_goals()
            else:
                drain_goals()
                publish_status(now)

    def on_map(msg: PointCloud2) -> None:
        with core_lock:
            try:
                pts = _pointcloud_xy_for_state(core.state, msg)
                if pts is None:
                    return  # IDLE / latched CANCEL_*: skip expensive per-point parsing.
                core.on_map_cloud(_ros_stamp_s(msg.header), str(msg.header.frame_id), pts)
            except Exception as exc:  # pragma: no cover - defensive ROS boundary
                rospy.logwarn("person_follow_goal_node: map cloud parse failed: %s", exc)
                core.on_map_cloud(0.0, "", [])

    def on_command(msg: String) -> None:
        with core_lock:
            now = rospy.Time.now().to_sec()
            result = core.on_command(str(msg.data), now)
            if not result.startswith("ACCEPTED"):
                rospy.logwarn("person_follow_goal_node: command rejected: %s", result)
            drain_goals()
            publish_status(now, force=True)

    def on_timer(_event: object) -> None:
        with core_lock:
            now = rospy.Time.now().to_sec()
            prev_seq = core.state_seq
            core.tick(now)
            if core.state_seq != prev_seq or core.has_pending_trail_goal():
                publish_status(now, force=True)
                drain_goals()
            else:
                drain_goals()
                publish_status(now)

    rospy.Subscriber("/perception/tracked_objects_3d", TrackedObject3DArray, on_tracks, queue_size=10)
    rospy.Subscriber("/odom", Odometry, on_odom, queue_size=50)
    rospy.Subscriber("/map_pointcloud", PointCloud2, on_map, queue_size=10)
    rospy.Subscriber(command_topic, String, on_command, queue_size=5)
    timer = rospy.Timer(rospy.Duration(0.05), on_timer)
    try:
        rospy.spin()
    finally:
        try:
            timer.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
