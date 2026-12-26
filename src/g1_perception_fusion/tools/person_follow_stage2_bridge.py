#!/usr/bin/env python3
"""TASK-027 phase-2A stage-2 bridge for the R258 person-follow stack.

The module deliberately keeps the safety state machine / ownership / timestamps
pure-Python and testable without ROS.  The ROS1 wrapper at the bottom is the only
place that imports rospy/rosgraph and creates real navigation publishers.

Execution still requires separate field approval.  ``main()`` requires BOTH private switches to be strictly
``True`` (``~stage2_live_enabled`` and ``~confirm_real_motion``), acquires the
single-writer lease, validates the speed session before creating ANY real
control publisher, and requires the stop publisher to be connected before it
will forward a goal.  Without those conditions there is no real control
publisher.  The default speed gate stays at 0.30 m/s; the explicit
``~allow_elevated_speed_limit`` field override (TASK-027.1) can only raise the
configured limits up to 0.70 m/s / 0.35 m/s lateral / 0.75 m/s overspeed.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

try:
    import fcntl as _fcntl
except Exception:  # Windows unit-test environments have no fcntl
    _fcntl = None


# ---------------------------------------------------------------------------
# Bridge ownership states (NOT the stage-1 FOLLOWING/HOLD/CANCEL states)
# ---------------------------------------------------------------------------
BRIDGE_IDLE = "IDLE"
BRIDGE_PENDING_ACK = "PENDING_ACK"
BRIDGE_OWNED_ACTIVE = "OWNED_ACTIVE"
BRIDGE_STOPPING = "STOPPING"
BRIDGE_YIELDED = "YIELDED"
BRIDGE_YIELDED_EXTERNAL_STOP = "YIELDED_EXTERNAL_STOP"
FAULT_OVERSPEED = "FAULT_OVERSPEED"
FAULT_SPEED_CAP_MISMATCH = "FAULT_SPEED_CAP_MISMATCH"
FAULT_STATES = frozenset((FAULT_OVERSPEED, FAULT_SPEED_CAP_MISMATCH))
LATCHED_STATES = frozenset((BRIDGE_YIELDED, BRIDGE_YIELDED_EXTERNAL_STOP)) | FAULT_STATES
STOPPING_OR_FAULT = frozenset((BRIDGE_STOPPING,)) | FAULT_STATES
# Only these HOLD reasons are explicitly allowed to NOT stop.  DISTANCE_HOLD
# must stop on its rising edge.  Unknown/missing HOLD reasons fail closed.
NO_STOP_HOLD_REASONS = frozenset((
    "WAITING_FOR_ODOM", "ODOM_BRACKET_INVALID", "LOST_PENDING",
    "GOAL_TOO_CLOSE_TO_ROBOT", "TARGET_BLOCKED",
))
DISTANCE_HOLD_REASON = "DISTANCE_HOLD"
TERMINAL_GOAL_REASONS = frozenset(("COMPLETED", "STOPPED", "SUPERSEDED"))
STAGE1_FSM_ACTIVE_STATES = frozenset(("GEN_NEW_TRAJ", "REPLAN_TRAJ", "EXEC_TRAJ",
                                        "EMERGENCY_STOP", "WAIT_BLOCKED"))
# TASK-027.1 follow-up: a goal shadow may be published by stage 1 immediately
# before its paired FOLLOWING status (or before a fresh pose arrives).  Only
# these transient check failures may be staged, for one shadow at a time,
# within the original shadow_max_age_ns window.
TRANSIENT_GOAL_SHADOW_REASONS = frozenset((
    "PERSON_STATUS_NOT_FOLLOWING", "SHORT_PATH_POSE_STALE", "COAST_WAIT_STATUS"))
COAST_STAMP_TOL_NS = 1_000_000
COAST_SYNC_TIMEOUT_S = 0.30
SPEED_PARAM_KEYS = ("max_vx", "max_vy", "manager_max_vel", "optimization_max_vel")
SPEED_PARAM_TOPICS = {
    "max_vx": "/closed_loop_controller/max_vx",
    "max_vy": "/closed_loop_controller/max_vy",
    "manager_max_vel": "/scan_planner_node/manager/max_vel",
    "optimization_max_vel": "/scan_planner_node/optimization/max_vel",
}
DEFAULT_LEASE_PATH = "/tmp/g1_nav_goal_owner.lease"
DEFAULT_SESSION_PATH = "/tmp/g1_person_follow_low_speed_session.json"
# Defaults are intentionally unchanged for TASK-027.1.  Only an explicit
# ~allow_elevated_speed_limit:=true may raise these hard caps.
SAFE_SPEED_LIMIT_MPS = 0.30
SAFE_MAX_VY_LIMIT_MPS = 0.30
SAFE_OVERSPEED_MPS = 0.35
ELEVATED_SPEED_LIMIT_CAP_MPS = 0.70
ELEVATED_MAX_VY_LIMIT_CAP_MPS = 0.35
ELEVATED_OVERSPEED_CAP_MPS = 0.75


def _finite(value: object) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _as_int(value: object) -> Optional[int]:
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_u64(value: object) -> Optional[int]:
    """Parse the decimal string/int used in goal/execution statuses.

    Missing/invalid values return None; callers treat that as not-ours/foreign
    or as a failed precondition.  "0" is a valid integer but is intentionally
    never an issued bridge stamp (epoch ns is non-zero).
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, str):
        s = value.strip()
        if not s or not s.isdigit():
            return None
        try:
            return int(s)
        except ValueError:
            return None
    return None


def _json_obj(raw: object) -> Optional[dict]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, (bytes, bytearray)):
        try:
            raw = raw.decode("utf-8")
        except Exception:
            return None
    if not isinstance(raw, str):
        return None
    try:
        value = json.loads(raw)
    except Exception:
        return None
    return value if isinstance(value, dict) else None


def split_stamp_ns(stamp_ns: int) -> Tuple[int, int]:
    """Exact integer split used when writing a ROS Time (never float seconds)."""
    return divmod(int(stamp_ns), 1_000_000_000)


def compose_stamp_ns(secs: int, nsecs: int) -> int:
    return int(secs) * 1_000_000_000 + int(nsecs)


def _quat_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def _angle_diff(a: float, b: float) -> float:
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


@dataclass(frozen=True)
class StartGateResult:
    ok: bool
    reason: str


def evaluate_start_gate(stage2_live_enabled: object, confirm_real_motion: object,
                        lease_acquired: bool, speed_guard_ok: bool) -> StartGateResult:
    """Strict, side-effect-free startup gate used before creating publishers."""
    if stage2_live_enabled is False and confirm_real_motion is False:
        return StartGateResult(False, "DISABLED_DEFAULT")
    if stage2_live_enabled is not True or confirm_real_motion is not True:
        return StartGateResult(False, "SWITCHES_NOT_STRICT_TRUE")
    if lease_acquired is not True:
        return StartGateResult(False, "LEASE_NOT_HELD")
    if speed_guard_ok is not True:
        return StartGateResult(False, "SPEED_GUARD_NOT_OK")
    return StartGateResult(True, "OK")


@dataclass(frozen=True)
class GuardResult:
    ok: bool
    reason: str


def evaluate_speed_guard(params: Mapping[str, object], token: object,
                         online_scan_pid: object, online_controller_pid: object,
                         boot_id: object, lease_held: bool = True,
                         max_speed_mps: float = SAFE_SPEED_LIMIT_MPS,
                         max_vy_limit_mps: float = SAFE_MAX_VY_LIMIT_MPS,
                         allow_elevated_speed_limit: bool = False) -> GuardResult:
    """Verify all four speed params against the current process token.

    By default max_speed and lateral limits are the original safe 0.30 m/s.
    With an explicit ``allow_elevated_speed_limit=True`` the field-approved
    caps are 0.70 m/s forward/manager/optimization, 0.35 m/s lateral.  This
    function never grants permission by itself: the ROS node obtains the flag
    only from the explicit private ``~allow_elevated_speed_limit`` parameter.
    Every value must still be present, finite, positive, equal to the token,
    and match the *actual online* node PIDs and boot id; a changed rosparam
    without a matching session token still fails.
    """
    if lease_held is not True:
        return GuardResult(False, "LEASE_NOT_HELD")
    if type(allow_elevated_speed_limit) is not bool:
        return GuardResult(False, "ELEVATED_SPEED_FLAG_NOT_BOOL")
    speed_cap = (ELEVATED_SPEED_LIMIT_CAP_MPS if allow_elevated_speed_limit
                 else SAFE_SPEED_LIMIT_MPS)
    vy_cap = (ELEVATED_MAX_VY_LIMIT_CAP_MPS if allow_elevated_speed_limit
              else SAFE_MAX_VY_LIMIT_MPS)
    if (not _finite(max_speed_mps) or float(max_speed_mps) <= 0.0
            or float(max_speed_mps) > speed_cap + 1e-9):
        return GuardResult(False, "SPEED_LIMIT_OVERRIDE_OUT_OF_RANGE")
    if (not _finite(max_vy_limit_mps) or float(max_vy_limit_mps) <= 0.0
            or float(max_vy_limit_mps) > vy_cap + 1e-9):
        return GuardResult(False, "MAX_VY_LIMIT_OVERRIDE_OUT_OF_RANGE")
    if not isinstance(params, dict):
        return GuardResult(False, "SPEED_PARAMS_MISSING")
    for key in SPEED_PARAM_KEYS:
        value = params.get(key)
        if not _finite(value):
            return GuardResult(False, "SPEED_PARAM_MISSING:" + key)
        v = float(value)
        limit = float(max_vy_limit_mps) if key == "max_vy" else float(max_speed_mps)
        if v <= 0.0 or v > limit + 1e-9:
            return GuardResult(False, "SPEED_PARAM_OVER_LIMIT:" + key)
    if not isinstance(token, dict):
        return GuardResult(False, "SESSION_TOKEN_MISSING")
    for key in SPEED_PARAM_KEYS:
        tv = token.get(key)
        if not _finite(tv) or abs(float(tv) - float(params[key])) > 1e-9:
            return GuardResult(False, "SESSION_TOKEN_SPEED_MISMATCH:" + key)
    scan_pid = _as_int(online_scan_pid)
    ctrl_pid = _as_int(online_controller_pid)
    t_scan = _as_int(token.get("scan_pid"))
    t_ctrl = _as_int(token.get("controller_pid"))
    if scan_pid is None or scan_pid <= 0:
        return GuardResult(False, "ONLINE_SCAN_PID_UNKNOWN")
    if ctrl_pid is None or ctrl_pid <= 0:
        return GuardResult(False, "ONLINE_CONTROLLER_PID_UNKNOWN")
    if t_scan != scan_pid:
        return GuardResult(False, "SESSION_TOKEN_SCAN_PID_MISMATCH")
    if t_ctrl != ctrl_pid:
        return GuardResult(False, "SESSION_TOKEN_CONTROLLER_PID_MISMATCH")
    if not isinstance(boot_id, str) or not boot_id or token.get("boot_id") != boot_id:
        return GuardResult(False, "SESSION_TOKEN_BOOT_ID_MISMATCH")
    if _as_int(token.get("lease_held")) is not None and int(token.get("lease_held")) != int(lease_held):
        return GuardResult(False, "SESSION_TOKEN_LEASE_MISMATCH")
    return GuardResult(True, "OK")


def read_speed_session_file(path: str) -> Optional[dict]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            value = json.load(fh)
        return value if isinstance(value, dict) else None
    except Exception:
        return None


class LeaseBackend:
    """Minimal lease interface; tests inject a fake, main uses FcntlFileLease."""

    @property
    def held(self) -> bool:  # pragma: no cover - protocol-like base
        return False

    def acquire(self) -> bool:  # pragma: no cover
        return False

    def release(self) -> None:  # pragma: no cover
        return None


class FcntlFileLease(LeaseBackend):
    """Linux single-writer lease using fcntl.flock (kept open until release).

    The lock file is NEVER unlinked while held; unlinking would let a second
    process create a new inode and acquire an independent lock.  Opening it
    does not truncate an existing lock file.  PID/heartbeat metadata are
    written only after LOCK_EX|LOCK_NB succeeds.
    """

    def __init__(self, path: str = DEFAULT_LEASE_PATH):
        self.path = str(path)
        self._fd: Optional[int] = None
        self._held = False

    @property
    def held(self) -> bool:
        return self._held

    def acquire(self) -> bool:
        if self._held:
            return True
        if _fcntl is None:
            return False
        try:
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        except OSError:
            return False
        try:
            _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return False
        self._fd = fd
        self._held = True
        try:
            payload = json.dumps({
                "pid": os.getpid(),
                "boot_id": _read_boot_id(),
                "started_monotonic_s": time.monotonic(),
                "heartbeat": "flock_held_no_ttl",
            }, sort_keys=True).encode("utf-8")
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, payload)
            try:
                os.fsync(fd)
            except OSError:
                pass
        except Exception:
            pass  # metadata is diagnostic; the kernel lock is the authority
        return True

    def release(self) -> None:
        fd, self._fd, self._held = self._fd, None, False
        if fd is None:
            return
        try:
            if _fcntl is not None:
                try:
                    _fcntl.flock(fd, _fcntl.LOCK_UN)
                except OSError:
                    pass
        finally:
            try:
                os.close(fd)
            except OSError:
                pass


def _read_boot_id() -> str:
    try:
        with open("/proc/sys/kernel/random/boot_id", "r", encoding="utf-8") as fh:
            return fh.read().strip()
    except Exception:
        return ""


@dataclass(frozen=True)
class Stage2BridgeConfig:
    status_max_age_ns: int = 250_000_000
    nav_status_max_age_ns: int = 1_000_000_000
    shadow_max_age_ns: int = 250_000_000
    pose_max_age_ns: int = 250_000_000
    pending_ack_timeout_ns: int = 1_000_000_000
    stop_cooldown_ns: int = 100_000_000
    stop_retry_interval_ns: int = 50_000_000
    # TASK-029.1: allow the old own goal's 5 Hz execution_status to drain
    # after a new own goal is acknowledged.  Strictly time-bounded; after
    # this grace an old active stamp still fails closed as ambiguous.
    handoff_grace_s: float = 1.0
    overspeed_mps: float = 0.35
    speed_limit_mps: float = 0.30
    max_vy_limit_mps: float = SAFE_MAX_VY_LIMIT_MPS
    min_goal_distance_m: float = 0.60
    hot_update_min_goal_distance_m: float = 0.25
    max_goal_distance_m: float = 5.0
    goal_same_pos_tol_m: float = 0.05
    goal_same_yaw_tol_rad: float = 0.05
    quaternion_norm_tol: float = 1e-3
    goal_queue_size: int = 10
    status_queue_size: int = 10
    stop_queue_size: int = 10
    command_empty_max_age_ns: int = 300_000_000
    allow_elevated_speed_limit: bool = False
    follow_hot_update_enabled: bool = False
    corner_coasting_enabled: bool = False
    corner_coast_watchdog_s: float = 2.6

    def validate(self) -> None:
        for name in ("status_max_age_ns", "nav_status_max_age_ns", "shadow_max_age_ns",
                     "pose_max_age_ns", "pending_ack_timeout_ns", "stop_cooldown_ns",
                     "stop_retry_interval_ns"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("invalid %s" % name)
        if type(self.allow_elevated_speed_limit) is not bool:
            raise ValueError("invalid allow_elevated_speed_limit")
        if type(self.follow_hot_update_enabled) is not bool:
            raise ValueError("invalid follow_hot_update_enabled")
        if type(self.corner_coasting_enabled) is not bool:
            raise ValueError("invalid corner_coasting_enabled")
        if (isinstance(self.corner_coast_watchdog_s, bool)
                or not _finite(self.corner_coast_watchdog_s)
                or not (0.5 <= self.corner_coast_watchdog_s <= 2.6)):
            raise ValueError("invalid corner_coast_watchdog_s")
        if (isinstance(self.handoff_grace_s, bool)
                or not _finite(self.handoff_grace_s) or self.handoff_grace_s < 0.0):
            raise ValueError("invalid handoff_grace_s")
        speed_cap = (ELEVATED_SPEED_LIMIT_CAP_MPS if self.allow_elevated_speed_limit
                     else SAFE_SPEED_LIMIT_MPS)
        vy_cap = (ELEVATED_MAX_VY_LIMIT_CAP_MPS if self.allow_elevated_speed_limit
                  else SAFE_MAX_VY_LIMIT_MPS)
        overspeed_cap = (ELEVATED_OVERSPEED_CAP_MPS if self.allow_elevated_speed_limit
                         else SAFE_OVERSPEED_MPS)
        if not (0.0 < self.overspeed_mps <= overspeed_cap + 1e-9):
            raise ValueError("invalid overspeed_mps")
        if not (0.0 < self.speed_limit_mps <= speed_cap + 1e-9):
            raise ValueError("invalid speed_limit_mps")
        if not (0.0 < self.max_vy_limit_mps <= vy_cap + 1e-9):
            raise ValueError("invalid max_vy_limit_mps")
        if not (0.0 < self.min_goal_distance_m < self.max_goal_distance_m):
            raise ValueError("invalid distance guards")
        if not (0.0 < self.hot_update_min_goal_distance_m <= self.min_goal_distance_m):
            raise ValueError("invalid hot_update_min_goal_distance_m")
        if self.stop_retry_interval_ns > self.stop_cooldown_ns:
            raise ValueError("stop retry interval exceeds cooldown")
        if not (0.0 < self.quaternion_norm_tol < 0.1):
            raise ValueError("invalid quaternion tolerance")


@dataclass(frozen=True)
class ShadowGoal:
    stamp_ns: int
    frame_id: str
    x_m: float
    y_m: float
    qx: float
    qy: float
    qz: float
    qw: float


@dataclass(frozen=True)
class OutboundGoal:
    issue_stamp_ns: int
    x_m: float
    y_m: float
    qx: float
    qy: float
    qz: float
    qw: float
    source_shadow_stamp_ns: int = 0
    source_target_id: Optional[int] = None


@dataclass(frozen=True)
class OutboundStop:
    stamp_ns: int
    reason: str = ""


@dataclass(frozen=True)
class OutboundHotUpdate:
    goal_key: str
    goal_source_stamp_ns: int
    goal_source_seq: int
    update_seq: int
    source_monotonic_s: float
    target_x: float
    target_y: float
    target_yaw: float
    poses: Tuple[Tuple[float, float], ...]

    def to_json(self) -> str:
        return json.dumps({
            "schema_version": 1,
            "goal_key": str(self.goal_key),
            "goal_source_stamp_ns": str(int(self.goal_source_stamp_ns)),
            "goal_source_seq": int(self.goal_source_seq),
            "update_seq": int(self.update_seq),
            "source_monotonic_s": float(self.source_monotonic_s),
            "target_x": float(self.target_x),
            "target_y": float(self.target_y),
            "target_yaw": float(self.target_yaw),
            "poses": [[float(x), float(y)] for x, y in self.poses],
        }, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class Stage2BridgeCore:
    """Ownership / arbitration / stop contract state machine (no ROS imports)."""

    def __init__(self, config: Optional[Stage2BridgeConfig] = None, *,
                 stage2_live_enabled: bool = True,
                 confirm_real_motion: bool = True,
                 lease_held: bool = True,
                 speed_guard_ok: bool = True,
                 speed_params: Optional[Mapping[str, object]] = None,
                 monotonic_fn=None):
        self.cfg = config or Stage2BridgeConfig()
        self.cfg.validate()
        self._monotonic_fn = monotonic_fn if monotonic_fn is not None else time.monotonic
        self.stage2_live_enabled = stage2_live_enabled is True
        self.confirm_real_motion = confirm_real_motion is True
        self.lease_held = lease_held is True
        self.speed_guard_ok = speed_guard_ok is True
        self.speed_guard_reason = "OK" if self.speed_guard_ok else "NOT_VALIDATED"
        self.speed_params: Dict[str, float] = {}
        if speed_params is not None:
            self._store_speed_params(speed_params)
        self.transport_ready = False
        self.hot_update_connected = False

        self.state = BRIDGE_IDLE
        self.state_reason = "STARTING"
        self.state_since_ns: Optional[int] = None
        self.foreign_owner_detected = False
        self.last_reject_reason: Optional[str] = None
        self.rejected_shadow_count = 0
        self.issued_goal_count = 0
        self.stop_sent_count = 0
        self.last_stop_stamp_ns: Optional[int] = None
        self.last_cmd_vel_mps: Optional[float] = None
        self.last_cmd_vel_rx_ns: Optional[int] = None
        self.last_goal_seq: Optional[int] = None

        self.person_status: Optional[dict] = None
        self.person_status_rx_ns: Optional[int] = None
        self.execution_status: Optional[dict] = None
        self.execution_status_rx_ns: Optional[int] = None
        self.controller_status: Optional[dict] = None
        self.controller_status_rx_ns: Optional[int] = None

        self.pending_issue_stamp_ns: Optional[int] = None
        self.pending_since_ns: Optional[int] = None
        self.active_issue_stamp_ns: Optional[int] = None
        self.active_goal_key: Optional[str] = None
        self.active_goal_source_seq: Optional[int] = None
        self.follow_update_seq: int = 0
        self.issued_hot_update_count: int = 0
        self.previous_active_issue_stamp_ns: Optional[int] = None
        self.handoff_ack_ns: Optional[int] = None
        self.active_exec_seen = False
        self.retired_issue_stamps: List[int] = []
        self.own_stop_stamps: List[int] = []

        self.last_issued_stamp_ns: int = 0
        self.last_shadow_stamp_ns: Optional[int] = None
        self.last_issued_target: Optional[Tuple[float, float, float]] = None
        self._last_issued_shadow_ns: Optional[int] = None
        # One latest staged goal shadow (TASK-027.1 follow-up).  It is never
        # an issued goal/claim; it expires strictly at the source shadow's
        # original shadow_max_age_ns deadline or on any invalidating event.
        self.pending_shadow: Optional[ShadowGoal] = None
        self.pending_shadow_norm: float = 1.0
        self.pending_shadow_reason: Optional[str] = None
        self.pending_shadow_deadline_ns: int = 0
        self.pending_shadow_person_seq: Optional[int] = None
        self.last_stop_cutoff_guard_ns: int = 0
        self.cooldown_until_ns: int = 0
        self.stop_acknowledged = False
        self._stop_retry_epoch_ns: int = 0
        self._out_goals: List[OutboundGoal] = []
        self._out_hot_updates: List[OutboundHotUpdate] = []
        self._out_stops: List[OutboundStop] = []
        self._last_person_state_key: Optional[Tuple[object, ...]] = None
        self._distance_hold_stop_seq: Optional[int] = None
        self._coast_started_mono: Optional[float] = None
        self._last_coast_issued_stamp_ns: Optional[int] = None
        self._coast_expected_stamp_ns: Optional[int] = None
        self._coast_unacked_since_mono: Optional[float] = None
        self._shutdown = False

    # ------------------------------------------------------------------ state
    def _set_state(self, new_state: str, reason: str, now_ns: int) -> None:
        if new_state in LATCHED_STATES or new_state in STOPPING_OR_FAULT:
            self._clear_pending_shadow()
        if new_state != self.state or reason != self.state_reason:
            self.state = new_state
            self.state_reason = reason
            self.state_since_ns = int(now_ns)

    def _reject(self, reason: str) -> None:
        self.last_reject_reason = reason
        self.rejected_shadow_count += 1

    def _clear_pending_shadow(self) -> None:
        self.pending_shadow = None
        self.pending_shadow_norm = 1.0
        self.pending_shadow_reason = None
        self.pending_shadow_deadline_ns = 0
        self.pending_shadow_person_seq = None

    def _remember_retired(self, stamp: Optional[int]) -> None:
        if stamp is None:
            return
        try:
            value = int(stamp)
        except (TypeError, ValueError):
            return
        if value <= 0:
            return
        if value not in self.retired_issue_stamps:
            self.retired_issue_stamps.append(value)
        while len(self.retired_issue_stamps) > 128:
            self.retired_issue_stamps.pop(0)

    def _known_own_stamps(self) -> set:
        known = set(self.retired_issue_stamps)
        if self.active_issue_stamp_ns is not None:
            known.add(self.active_issue_stamp_ns)
        if self.pending_issue_stamp_ns is not None:
            known.add(self.pending_issue_stamp_ns)
        if self.previous_active_issue_stamp_ns is not None:
            known.add(self.previous_active_issue_stamp_ns)
        return known

    def _has_claim(self) -> bool:
        return self.pending_issue_stamp_ns is not None or self.active_issue_stamp_ns is not None

    def _retire_claims(self) -> None:
        for value in (self.pending_issue_stamp_ns, self.active_issue_stamp_ns,
                      self.previous_active_issue_stamp_ns):
            self._remember_retired(value)
        self.pending_issue_stamp_ns = None
        self.pending_since_ns = None
        self.active_issue_stamp_ns = None
        self.active_goal_key = None
        self.active_goal_source_seq = None
        self.follow_update_seq = 0
        self.previous_active_issue_stamp_ns = None
        self._coast_started_mono = None
        self._last_coast_issued_stamp_ns = None
        self._coast_expected_stamp_ns = None
        self._coast_unacked_since_mono = None
        self._last_issued_shadow_ns = None

    # ------------------------------------------------------------ outbox/IO
    def pop_outbound_goals(self) -> List[OutboundGoal]:
        out = list(self._out_goals)
        self._out_goals.clear()
        return out

    def pop_outbound_hot_updates(self) -> List[OutboundHotUpdate]:
        out = list(self._out_hot_updates)
        self._out_hot_updates.clear()
        return out

    def pop_outbound_stops(self) -> List[OutboundStop]:
        out = list(self._out_stops)
        self._out_stops.clear()
        return out

    def note_goal_published(self, sequence: Optional[int]) -> None:
        self.last_goal_seq = _as_int(sequence)

    def set_transport_ready(self, goal_connected: bool, stop_connected: bool,
                            hot_update_connected: bool = False) -> None:
        # The ROS layer decides exactly how the stop subscriber set is
        # confirmed; the pure core only needs an explicit readiness signal.
        self.transport_ready = bool(goal_connected) and bool(stop_connected)
        self.hot_update_connected = bool(hot_update_connected)

    def set_lease_held(self, held: bool) -> None:
        self.lease_held = held is True

    # ------------------------------------------------------------ time helpers
    def _person_status_fresh(self, now_ns: int) -> bool:
        if self.person_status is None or self.person_status_rx_ns is None:
            return False
        age = int(now_ns) - self.person_status_rx_ns
        return 0 <= age <= self.cfg.status_max_age_ns

    def _nav_streams_fresh(self, now_ns: int) -> bool:
        if self.execution_status is None or self.execution_status_rx_ns is None:
            return False
        if self.controller_status is None or self.controller_status_rx_ns is None:
            return False
        age_e = int(now_ns) - self.execution_status_rx_ns
        age_c = int(now_ns) - self.controller_status_rx_ns
        return (0 <= age_e <= self.cfg.nav_status_max_age_ns
                and 0 <= age_c <= self.cfg.nav_status_max_age_ns)

    def _valid_following_status(self, now_ns: int) -> bool:
        if not self._person_status_fresh(now_ns):
            return False
        p = self.person_status
        assert p is not None
        if not (p.get("enabled") is True and p.get("dry_run") is True and p.get("locked_id") is not None):
            return False
        st = p.get("state")
        if st == "FOLLOWING":
            return True
        if (st == "COASTING_CORNER"
                and self.cfg.corner_coasting_enabled is True
                and self.state == BRIDGE_OWNED_ACTIVE
                and self._can_send_hot_update()):
            if self._coast_started_mono is None:
                return True
            return (float(self._monotonic_fn()) - self._coast_started_mono) <= self.cfg.corner_coast_watchdog_s
        return False

    def _can_send_hot_update(self) -> bool:
        return (self.cfg.follow_hot_update_enabled is True
                and self.state == BRIDGE_OWNED_ACTIVE
                and bool(self.active_goal_key)
                and self.active_issue_stamp_ns is not None
                and self.active_goal_source_seq is not None
                and self.active_goal_source_seq >= 0
                and self.hot_update_connected)

    def _build_hot_update_poses(self, target_x: float, target_y: float) -> Tuple[Tuple[float, float], ...]:
        pts: List[Tuple[float, float]] = []
        e = self.execution_status or {}
        pose = e.get("pose")
        if isinstance(pose, (list, tuple)) and len(pose) >= 2 and all(_finite(v) for v in pose[:2]):
            pts.append((float(pose[0]), float(pose[1])))
        p = self.person_status or {}
        raw_poly = p.get("trail_to_target_xy")
        if isinstance(raw_poly, (list, tuple)):
            for item in raw_poly:
                if (isinstance(item, (list, tuple)) and len(item) >= 2
                        and _finite(item[0]) and _finite(item[1])):
                    pt = (float(item[0]), float(item[1]))
                    if not pts or math.hypot(pt[0] - pts[-1][0], pt[1] - pts[-1][1]) >= 0.05:
                        pts.append(pt)
        end = (float(target_x), float(target_y))
        if not pts:
            pts.append((end[0] - 0.1, end[1]))
        if math.hypot(end[0] - pts[-1][0], end[1] - pts[-1][1]) >= 0.02 or len(pts) < 2:
            pts.append(end)
        else:
            pts[-1] = end
        if len(pts) > 200:
            step = max(1, (len(pts) - 2) // 198)
            pts = [pts[0]] + pts[1:-1:step][:198] + [pts[-1]]
        return tuple(pts)

    # ---------------------------------------------------------- shadow goals
    def _issue_goal(self, now_ns: int, shadow: ShadowGoal, norm: float) -> None:
        qx, qy, qz, qw = shadow.qx / norm, shadow.qy / norm, shadow.qz / norm, shadow.qw / norm
        yaw = _quat_yaw(qx, qy, qz, qw)
        self._last_issued_shadow_ns = shadow.stamp_ns
        if self._can_send_hot_update():
            assert self.active_goal_key is not None
            assert self.active_issue_stamp_ns is not None
            assert self.active_goal_source_seq is not None
            self.follow_update_seq += 1
            self.issued_hot_update_count += 1
            self.last_issued_target = (float(shadow.x_m), float(shadow.y_m), float(yaw))
            self.last_shadow_stamp_ns = int(shadow.stamp_ns)
            if self._coast_started_mono is not None or self._coast_expected_stamp_ns is not None:
                self._last_coast_issued_stamp_ns = int(shadow.stamp_ns)
                self._coast_expected_stamp_ns = None
                self._coast_unacked_since_mono = None
            self._out_hot_updates.append(OutboundHotUpdate(
                goal_key=str(self.active_goal_key),
                goal_source_stamp_ns=int(self.active_issue_stamp_ns),
                goal_source_seq=int(self.active_goal_source_seq),
                update_seq=int(self.follow_update_seq),
                source_monotonic_s=float(self._monotonic_fn()),
                target_x=float(shadow.x_m),
                target_y=float(shadow.y_m),
                target_yaw=float(yaw),
                poses=self._build_hot_update_poses(shadow.x_m, shadow.y_m),
            ))
            return
        # Preserve an old active issue while the newly issued one is unacked.
        if self.state == BRIDGE_OWNED_ACTIVE and self.active_issue_stamp_ns is not None:
            self.previous_active_issue_stamp_ns = self.active_issue_stamp_ns
        issue_stamp = max(int(now_ns), int(self.last_issued_stamp_ns) + 1,
                          int(self.last_stop_cutoff_guard_ns))
        self.last_issued_stamp_ns = issue_stamp
        self.last_issued_target = (float(shadow.x_m), float(shadow.y_m), float(yaw))
        self.last_shadow_stamp_ns = int(shadow.stamp_ns)
        self.pending_issue_stamp_ns = issue_stamp
        self.pending_since_ns = int(now_ns)
        self.follow_update_seq = 0
        self.state = BRIDGE_PENDING_ACK
        self.state_reason = "GOAL_SENT"
        self.state_since_ns = int(now_ns)
        self.issued_goal_count += 1
        self._out_goals.append(OutboundGoal(
            issue_stamp_ns=int(issue_stamp), x_m=float(shadow.x_m), y_m=float(shadow.y_m),
            qx=float(qx), qy=float(qy), qz=float(qz), qw=float(qw),
            source_shadow_stamp_ns=int(shadow.stamp_ns)))

    def _issue_precondition_reasons(self, now_ns: int) -> List[str]:
        """All issue preconditions in the original priority order.

        Returning the full ordered list lets the narrow pending-shadow path
        prove that *only* the transient checks are blocking.  The old
        first-reason helper below is retained unchanged in behaviour.
        """
        if self.state not in (BRIDGE_IDLE, BRIDGE_OWNED_ACTIVE):
            return ["BRIDGE_STATE:" + self.state]
        reasons: List[str] = []
        if int(now_ns) < int(self.cooldown_until_ns):
            reasons.append("STOP_COOLDOWN")
        if not self.transport_ready:
            reasons.append("TRANSPORT_NOT_READY")
        if not self.speed_guard_ok:
            reasons.append("SPEED_GUARD_NOT_OK")
        if not self._valid_following_status(now_ns):
            p = self.person_status or {}
            if p.get("state") == "COASTING_CORNER":
                if self.state != BRIDGE_OWNED_ACTIVE:
                    reasons.append("COASTING_CORNER_REQUIRES_OWNED_ACTIVE")
                elif not self._can_send_hot_update():
                    reasons.append("COAST_HOT_UPDATE_DISCONNECTED")
                else:
                    reasons.append("CORNER_COAST_WATCHDOG_TIMEOUT")
            else:
                reasons.append("PERSON_STATUS_NOT_FOLLOWING")
        if not self._nav_streams_fresh(now_ns):
            reasons.append("NAV_STATUS_STALE")
        else:
            e = self.execution_status
            assert e is not None
            nav_active = e.get("navigation_active") is True
            have_target = e.get("have_target") is True
            fsm = e.get("fsm_state")
            source = _parse_u64(e.get("goal_source_stamp_ns"))
            fsm_active = fsm in STAGE1_FSM_ACTIVE_STATES
            if self.state == BRIDGE_IDLE:
                if nav_active or have_target or fsm != "WAIT_TARGET":
                    reasons.append("NAV_NOT_IDLE")
            else:  # OWNED_ACTIVE: only our currently-owned issue is allowed
                if source is None or source != self.active_issue_stamp_ns:
                    reasons.append("NAV_TARGET_NOT_OWNED")
                if not (nav_active or have_target or fsm_active):
                    reasons.append("NAV_NOT_ACTIVE")
                if self._can_send_hot_update():
                    if (fsm not in ("EXEC_TRAJ", "REPLAN_TRAJ")
                            or e.get("obstacle_wait") is True):
                        reasons.append("HOT_UPDATE_NAV_NOT_EXEC")
        return reasons

    def _issue_precondition_reason(self, now_ns: int) -> Optional[str]:
        reasons = self._issue_precondition_reasons(now_ns)
        return reasons[0] if reasons else None

    def _shadow_block_reasons(self, now_ns: int, shadow: ShadowGoal,
                              norm: float) -> List[str]:
        """Evaluate preconditions + short-path/idempotence without mutation.

        Shape is checked by on_goal_shadow before this is called.  A list is
        returned so the pending path can distinguish a transient status/pose
        delay from any real safety rejection.
        """
        reasons = list(self._issue_precondition_reasons(now_ns))
        if any(reason not in TRANSIENT_GOAL_SHADOW_REASONS for reason in reasons):
            return reasons
        # Pair both delivery orders, including a pullback still in flight at
        # recapture. A future shadow waits for its own status, never the old path.
        p_cur = self.person_status or {}
        must_pair = p_cur.get("state") == "COASTING_CORNER" or self._coast_expected_stamp_ns is not None
        trail_update = (p_cur.get("state") == "FOLLOWING"
                        and p_cur.get("trail_following_enabled") is True
                        and self._can_send_hot_update())
        if must_pair and not self._can_send_hot_update():
            return ["COAST_HOT_UPDATE_DISCONNECTED"]
        if must_pair or trail_update:
            stamp_ns = self._status_goal_stamp(p_cur)
            if stamp_ns is None or shadow.stamp_ns < stamp_ns - COAST_STAMP_TOL_NS:
                return ["COAST_SHADOW_STAMP_MISMATCH"]
            if shadow.stamp_ns > stamp_ns + COAST_STAMP_TOL_NS:
                return ["COAST_WAIT_STATUS"]
        if must_pair:
            if (self._coast_expected_stamp_ns is not None
                    and shadow.stamp_ns < self._coast_expected_stamp_ns - COAST_STAMP_TOL_NS):
                return ["COAST_SHADOW_STAMP_MISMATCH"]
            raw_poly = p_cur.get("trail_to_target_xy")
            if not isinstance(raw_poly, (list, tuple)) or not raw_poly:
                return ["COAST_SHADOW_ENDPOINT_MISMATCH"]
            tail_pt = raw_poly[-1]
            if (not isinstance(tail_pt, (list, tuple)) or len(tail_pt) < 2
                    or not _finite(tail_pt[0]) or not _finite(tail_pt[1])
                    or math.hypot(float(shadow.x_m) - float(tail_pt[0]),
                                  float(shadow.y_m) - float(tail_pt[1])) > 0.05):
                return ["COAST_SHADOW_ENDPOINT_MISMATCH"]
        e = self.execution_status
        # If execution_status is missing here, _issue_precondition_reasons
        # already returned NAV_STATUS_STALE (non-transient) above.
        if e is None:
            return reasons
        if e.get("pose_valid") is not True:
            reasons.append("SHORT_PATH_POSE_INVALID")
        else:
            pose = e.get("pose")
            if (not isinstance(pose, (list, tuple)) or len(pose) < 2
                    or not all(_finite(p) for p in pose[:2])):
                reasons.append("SHORT_PATH_POSE_INVALID")
            else:
                pose_age_ns = int(now_ns) - int(self.execution_status_rx_ns or 0)
                if pose_age_ns < 0 or pose_age_ns > self.cfg.pose_max_age_ns:
                    reasons.append("SHORT_PATH_POSE_STALE")
                else:
                    px, py = float(pose[0]), float(pose[1])
                    distance = math.hypot(float(shadow.x_m) - px,
                                          float(shadow.y_m) - py)
                    base_min = (self.cfg.hot_update_min_goal_distance_m
                                if self._can_send_hot_update()
                                else self.cfg.min_goal_distance_m)
                    effective_min = (base_min
                                     + self.cfg.speed_limit_mps * (pose_age_ns / 1e9))
                    if distance < effective_min:
                        reasons.append("SHORT_PATH_TOO_CLOSE")
                    elif distance > self.cfg.max_goal_distance_m:
                        reasons.append("GOAL_TOO_FAR")
        # Entry may reuse the final visible XY with a new frozen route. A
        # matched, owned refresh must reach the hot channel to arm sync. For
        # shadow-first delivery defer duplicate detection until status arrives.
        entry_refresh = (self.cfg.corner_coasting_enabled and self._can_send_hot_update()
                         and self._last_coast_issued_stamp_ns is None
                         and (p_cur.get("state") == "COASTING_CORNER"
                              or (p_cur.get("state") == "HOLD"
                                  and p_cur.get("state_reason") == "LOST_PENDING")))
        if self.last_issued_target is not None and not entry_refresh:
            lx, ly, lyaw = self.last_issued_target
            yaw = _quat_yaw(shadow.qx / norm, shadow.qy / norm,
                            shadow.qz / norm, shadow.qw / norm)
            if (math.hypot(shadow.x_m - lx, shadow.y_m - ly)
                    < self.cfg.goal_same_pos_tol_m
                    and _angle_diff(yaw, lyaw) < self.cfg.goal_same_yaw_tol_rad):
                reasons.append("GOAL_IDEMPOTENT_DUPLICATE")
        return reasons

    def _try_pending_shadow(self, now_ns: int) -> bool:
        """Re-evaluate the one staged shadow after fresh status/pose input."""
        shadow = self.pending_shadow
        if shadow is None:
            return False
        now = int(now_ns)
        if self._stop_if_coast_sync_expired(now):
            return False
        if now > int(self.pending_shadow_deadline_ns):
            reason = self.pending_shadow_reason or "SHADOW_STALE"
            self._clear_pending_shadow()
            self._reject(reason)
            return False
        reasons = self._shadow_block_reasons(now, shadow, self.pending_shadow_norm)
        if not reasons:
            norm = self.pending_shadow_norm
            self._clear_pending_shadow()
            self._issue_goal(now, shadow, norm)
            return True
        if all(reason in TRANSIENT_GOAL_SHADOW_REASONS for reason in reasons):
            self.pending_shadow_reason = reasons[0]
            return False
        self._clear_pending_shadow()
        self._reject(reasons[0])
        return False

    def _stage_pending_shadow(self, now_ns: int, shadow: ShadowGoal,
                              norm: float, reason: str) -> None:
        person = self.person_status or {}
        seq = person.get("state_seq")
        self.pending_shadow = shadow
        self.pending_shadow_norm = norm
        self.pending_shadow_reason = reason
        self.pending_shadow_deadline_ns = int(shadow.stamp_ns) + self.cfg.shadow_max_age_ns
        self.pending_shadow_person_seq = seq if isinstance(seq, int) and not isinstance(seq, bool) else None

    def _pending_shadow_on_person_status(self, now_ns: int, p: Mapping[str, object]) -> None:
        """Invalidate/advance pending shadow from a newly accepted status."""
        if self.pending_shadow is None:
            return
        state = p.get("state")
        reason = p.get("state_reason")
        seq = p.get("state_seq")
        baseline = self.pending_shadow_person_seq
        seq_increased = (isinstance(seq, int) and not isinstance(seq, bool)
                         and (baseline is None or seq > baseline))
        if state == "COASTING_CORNER":
            # Reuse the same stamp/endpoint and freshness checks as direct delivery.
            if self._valid_following_status(now_ns):
                self._try_pending_shadow(now_ns)
            else:
                self._clear_pending_shadow()
            return
        invalidating = (
            state in ("IDLE", "ARMED")
            or (isinstance(state, str) and state.startswith("CANCEL_"))
            or (state == "HOLD" and reason == DISTANCE_HOLD_REASON)
        )
        if invalidating and seq_increased:
            # A new terminal/cancelled/armed/distance-hold status is a hard
            # invalidation.  Never let this old target revive on later relock.
            self._clear_pending_shadow()
            return
        if state == "FOLLOWING" and self._valid_following_status(now_ns):
            self._try_pending_shadow(now_ns)

    def on_goal_shadow(self, now_ns: int, shadow: ShadowGoal) -> bool:
        now = int(now_ns)
        if self._stop_if_coast_sync_expired(now):
            return False
        if not isinstance(shadow, ShadowGoal):
            self._reject("BAD_SHADOW_TYPE")
            return False
        vals = (shadow.x_m, shadow.y_m, shadow.qx, shadow.qy, shadow.qz, shadow.qw)
        if not all(_finite(v) for v in vals):
            self._reject("SHADOW_NONFINITE")
            return False
        if not isinstance(shadow.frame_id, str) or shadow.frame_id != "map":
            self._reject("SHADOW_FRAME_NOT_MAP")
            return False
        if isinstance(shadow.stamp_ns, bool) or not isinstance(shadow.stamp_ns, int) or shadow.stamp_ns <= 0:
            self._reject("SHADOW_STAMP_INVALID")
            return False
        norm = math.sqrt(shadow.qx * shadow.qx + shadow.qy * shadow.qy
                         + shadow.qz * shadow.qz + shadow.qw * shadow.qw)
        if not _finite(norm) or abs(norm - 1.0) > self.cfg.quaternion_norm_tol:
            self._reject("SHADOW_QUATERNION_INVALID")
            return False
        age = now - int(shadow.stamp_ns)
        if age < 0 or age > self.cfg.shadow_max_age_ns:
            self._reject("SHADOW_STALE")
            return False
        if self.last_stop_stamp_ns is not None and shadow.stamp_ns <= self.last_stop_stamp_ns:
            self._reject("SHADOW_BEFORE_STOP")
            return False
        if self.last_shadow_stamp_ns is not None and shadow.stamp_ns <= self.last_shadow_stamp_ns:
            self._reject("SHADOW_STAMP_NOT_INCREASING")
            return False
        # Consume the stamp now.  A shadow rejected for cooldown, short path or
        # any other per-frame reason must not be resurrected later just because
        # the bridge becomes ready again.
        self.last_shadow_stamp_ns = int(shadow.stamp_ns)
        # A new valid shadow replaces any older pending one.  Old pending was
        # never issued, and must never survive a newer candidate.
        self._clear_pending_shadow()
        reasons = self._shadow_block_reasons(now, shadow, norm)
        if not reasons:
            self._issue_goal(now, shadow, norm)
            return True
        if all(reason in TRANSIENT_GOAL_SHADOW_REASONS for reason in reasons):
            if (reasons[0] == "COAST_WAIT_STATUS"
                    and ((self.person_status or {}).get("state") == "COASTING_CORNER"
                         or self._coast_expected_stamp_ns is not None)):
                self._expect_coast_goal(shadow.stamp_ns)
            self._stage_pending_shadow(now, shadow, norm, reasons[0])
            return False
        self._reject(reasons[0])
        return False

    # ---------------------------------------------------------- status inputs
    def _required_person_status_ok(self, p: Mapping[str, object]) -> bool:
        if not isinstance(p.get("state"), str) or not isinstance(p.get("state_reason"), str):
            return False
        if not isinstance(p.get("enabled"), bool) or not isinstance(p.get("dry_run"), bool):
            return False
        if not isinstance(p.get("locked_id"), (int, type(None))):
            return False
        if isinstance(p.get("locked_id"), bool):
            return False
        seq = p.get("state_seq")
        if isinstance(seq, bool) or not isinstance(seq, int):
            return False
        return True

    def _status_invalid_stop(self, now_ns: int) -> None:
        if self.state in LATCHED_STATES:
            return
        if self._has_claim():
            self._trigger_stop(now_ns, "PERSON_STATUS_INVALID")

    @staticmethod
    def _status_goal_stamp(p: Mapping[str, object]) -> Optional[int]:
        stamp = p.get("last_goal_source_stamp_s")
        return int(round(float(stamp) * 1e9)) if _finite(stamp) else None

    def _expect_coast_goal(self, stamp_ns: int) -> None:
        # Newer announcements supersede the target, never the original deadline.
        if self._coast_expected_stamp_ns is None:
            self._coast_unacked_since_mono = float(self._monotonic_fn())
            self._coast_expected_stamp_ns = stamp_ns
        else:
            self._coast_expected_stamp_ns = max(self._coast_expected_stamp_ns, stamp_ns)

    def _stop_if_coast_sync_expired(self, now_ns: int) -> bool:
        since = self._coast_unacked_since_mono
        if (since is not None and self._has_claim()
                and float(self._monotonic_fn()) - since > COAST_SYNC_TIMEOUT_S):
            reason = ("SPACING_GOAL_SYNC_LOST" if _finite((self.person_status or {}).get("spacing_update_stamp_s"))
                      else "COAST_GOAL_SYNC_LOST")
            self._trigger_stop(now_ns, reason)
            return True
        return False

    def on_person_status(self, now_ns: int, raw_status: object) -> None:
        now = int(now_ns)
        p = _json_obj(raw_status)
        if p is None or not self._required_person_status_ok(p):
            # Invalid/partial status is not a licence to keep an active goal.
            if self.state not in LATCHED_STATES:
                self.person_status = None
                self.person_status_rx_ns = None
                self._status_invalid_stop(now)
            return
        if self.person_status is not None:
            old_seq = self.person_status.get("state_seq")
            if isinstance(old_seq, int) and p["state_seq"] < old_seq:
                return  # older/out-of-order status on the same topic
        self.person_status = p
        self.person_status_rx_ns = now

        # TASK-032.2 (P1): Check independent 2.6 s corner-coast watchdog BEFORE
        # _pending_shadow_on_person_status() so an expired coast window with a
        # late FOLLOWING status can NEVER leak a hot_update on the stop tick.
        if (self.state not in LATCHED_STATES
                and self.state not in STOPPING_OR_FAULT
                and self._has_claim()
                and self.cfg.corner_coasting_enabled is True
                and self._coast_started_mono is not None
                and (float(self._monotonic_fn()) - self._coast_started_mono) > self.cfg.corner_coast_watchdog_s):
            self._trigger_stop(now, "CORNER_COAST_WATCHDOG_TIMEOUT")
            return

        # The first FOLLOWING/HOLD after a coast can be the first status to
        # advertise a pullback. Check it before promoting any pending shadow.
        if self._stop_if_coast_sync_expired(now):
            return
        if (self._has_claim() and self.cfg.corner_coasting_enabled
                and (p["state"] == "COASTING_CORNER" or self._coast_started_mono is not None
                     or self._coast_expected_stamp_ns is not None)):
            stamp_ns = self._status_goal_stamp(p)
            issued = self._last_coast_issued_stamp_ns
            if stamp_ns is not None and (issued is None or stamp_ns > issued + COAST_STAMP_TOL_NS):
                self._expect_coast_goal(stamp_ns)

        # A forced spacing pullback uses the same bounded pairing timeout
        # as a coast pullback. Normal streaming updates have no such timer.
        spacing = p.get("spacing_update_stamp_s")
        if self._has_claim() and _finite(spacing):
            expected = int(round(float(spacing) * 1e9))
            if (self._last_issued_shadow_ns is None
                    or expected > self._last_issued_shadow_ns + COAST_STAMP_TOL_NS):
                if not self._can_send_hot_update():
                    self._trigger_stop(now, "SPACING_UPDATE_UNAVAILABLE")
                    return
                self._expect_coast_goal(expected)

        self._pending_shadow_on_person_status(now, p)

        if self.state in LATCHED_STATES or self.state in STOPPING_OR_FAULT:
            return
        if not self._has_claim():
            return

        st = p["state"]
        reason = p["state_reason"]
        seq = p["state_seq"]
        if st == "FOLLOWING":
            if not (p["enabled"] is True and p["dry_run"] is True and p["locked_id"] is not None):
                self._trigger_stop(now, "FOLLOWING_STATUS_INVALID")
                return
            self._coast_started_mono = None
            # Only signing a paired hot update or retiring the claim clears
            # an outstanding pullback, even when the person is already visible.
            self._last_coast_issued_stamp_ns = None
            return
        if st == "COASTING_CORNER" and self.cfg.corner_coasting_enabled is True:
            # P1-1: COASTING_CORNER strictly requires OWNED_ACTIVE + hot-update channel.
            if self.state != BRIDGE_OWNED_ACTIVE or not self._can_send_hot_update():
                self._trigger_stop(now, "COAST_HOT_UPDATE_DISCONNECTED")
                return
            if not (p["enabled"] is True and p["dry_run"] is True and p["locked_id"] is not None):
                self._trigger_stop(now, "COASTING_STATUS_INVALID")
                return
            mono_now = float(self._monotonic_fn())
            if self._coast_started_mono is None:
                self._coast_started_mono = mono_now
            elif (mono_now - self._coast_started_mono) > self.cfg.corner_coast_watchdog_s:
                self._trigger_stop(now, "CORNER_COAST_WATCHDOG_TIMEOUT")
                return
            return
        if st == "HOLD":
            if reason in NO_STOP_HOLD_REASONS:
                return
            if reason == DISTANCE_HOLD_REASON:
                # Rising-edge single stop per HOLD episode.  Repeated 5 Hz
                # status frames with the same state_seq are not new edges.
                if self._distance_hold_stop_seq != seq:
                    self._distance_hold_stop_seq = seq
                    self._trigger_stop(now, "DISTANCE_HOLD")
                    # This goal has been retired. A fresh observation after
                    # the stop may legitimately select the same footprint.
                    self.last_issued_target = None
                return
            # Unknown/missing HOLD reason: fail closed, never guess.
            self._trigger_stop(now, "UNKNOWN_HOLD_REASON:" + str(reason))
            return
        # CANCEL_*, and also IDLE/ARMED/ENROLLED/disarm/relock or any unknown
        # state while we still hold an active/pending goal: stop.
        self._trigger_stop(now, "PERSON_STATE:" + str(st))

    def on_controller_status(self, now_ns: int, raw_status: object) -> None:
        c = _json_obj(raw_status)
        if c is None or not isinstance(c.get("mode"), str):
            self.controller_status = None
            self.controller_status_rx_ns = None
            return
        self.controller_status = c
        self.controller_status_rx_ns = int(now_ns)

    def _terminal_reason(self, e: Mapping[str, object]) -> Optional[str]:
        # The real execution_status uses goal_wait_reason and termination_reason
        # (fsm_state never contains COMPLETED/STOPPED/SUPERSEDED).
        for key in ("goal_wait_reason", "termination_reason"):
            value = e.get(key)
            if isinstance(value, str) and value in TERMINAL_GOAL_REASONS:
                return value
        return None

    def on_execution_status(self, now_ns: int, raw_status: object) -> None:
        # A fresh pose can unblock a staged shadow whose only remaining
        # blocker was the 250 ms pose-age check.  The state machine runs in
        # the original order first; the staged-shadow retry is strictly
        # read-only until it either issues or rejects.
        self._on_execution_status_impl(int(now_ns), raw_status)
        self._try_pending_shadow(int(now_ns))

    def _on_execution_status_impl(self, now_ns: int, raw_status: object) -> None:
        now = int(now_ns)
        e = _json_obj(raw_status)
        valid = (e is not None and isinstance(e.get("fsm_state"), str)
                 and isinstance(e.get("navigation_active"), bool)
                 and isinstance(e.get("have_target"), bool)
                 and isinstance(e.get("pose_valid"), bool)
                 and isinstance(e.get("pose"), (list, tuple)) and len(e["pose"]) >= 2
                 and all(_finite(v) for v in e["pose"][:2]))
        if not valid:
            self.execution_status = None
            self.execution_status_rx_ns = None
            if self.state not in LATCHED_STATES and self._has_claim():
                self._trigger_stop(now, "EXEC_STATUS_INVALID")
            return
        self.execution_status = e
        self.execution_status_rx_ns = now
        if self.state in LATCHED_STATES:
            return

        nav_active = e["navigation_active"] is True
        have_target = e["have_target"] is True
        fsm = e["fsm_state"]
        source = _parse_u64(e.get("goal_source_stamp_ns"))
        terminal = self._terminal_reason(e)
        known = self._known_own_stamps()
        active_signal = nav_active or have_target or (fsm in STAGE1_FSM_ACTIVE_STATES)
        inactive_terminal = (not nav_active and not have_target and terminal in TERMINAL_GOAL_REASONS)

        if self.state == BRIDGE_IDLE:
            if active_signal:
                if source is not None and source in known:
                    # An old own goal is unexpectedly still active after we
                    # left ownership.  Never let that become a new default
                    # success path; ask it to stop again (unless stopping is
                    # already in progress).
                    self._trigger_stop(now, "STALE_OWN_GOAL_STILL_ACTIVE")
                else:
                    self.foreign_owner_detected = True
                    self._yield(now, "FOREIGN_EXEC_STATUS")
            return

        if self.state == BRIDGE_PENDING_ACK:
            if active_signal and source not in known:
                self.foreign_owner_detected = True
                self._yield(now, "FOREIGN_EXEC_STATUS")
            # A late terminal status for the previous active issue must not
            # clear or confirm the newly pending issue.
            return

        if self.state == BRIDGE_OWNED_ACTIVE:
            if active_signal and source not in known:
                self.foreign_owner_detected = True
                self._yield(now, "FOREIGN_EXEC_STATUS")
                return
            if active_signal and source == self.active_issue_stamp_ns:
                self.active_exec_seen = True
                self.previous_active_issue_stamp_ns = None
                return
            if (active_signal and source == self.previous_active_issue_stamp_ns
                    and not self.active_exec_seen
                    and self.handoff_ack_ns is not None
                    and 0 <= now - self.handoff_ack_ns
                    <= int(round(self.cfg.handoff_grace_s * 1e9))):
                # Normal handover telemetry: the planner's 5 Hz execution
                # status may still report the previous own goal for a few
                # hundred milliseconds after the new goal's context ACK.
                return
            if active_signal and source != self.active_issue_stamp_ns:
                # Another own/retired issue is active while this one is still
                # believed owned.  Do not claim it; fail closed toward stop.
                self._trigger_stop(now, "OWNERSHIP_AMBIGUOUS")
                return
            if inactive_terminal and source == self.active_issue_stamp_ns:
                if terminal == "COMPLETED":
                    if self._coast_started_mono is not None or self._coast_expected_stamp_ns is not None:
                        self._clear_pending_shadow()
                    self._retire_claims()
                    self._set_state(BRIDGE_IDLE, "GOAL_COMPLETED", now)
                elif terminal == "STOPPED":
                    # Not caused by this bridge's STOPPING state: external stop.
                    self._yield(now, "EXTERNAL_STOPPED_IN_EXEC_STATUS", external_stop=True)
                elif terminal == "SUPERSEDED":
                    self.foreign_owner_detected = True
                    self._yield(now, "EXTERNAL_SUPERSEDED_IN_EXEC_STATUS")
            return

        if self.state in STOPPING_OR_FAULT:
            if active_signal and source not in known:
                self.foreign_owner_detected = True
                self._yield(now, "FOREIGN_EXEC_STATUS")
                return
            if inactive_terminal:
                self.stop_acknowledged = True
            return

    def on_goal_context(self, now_ns: int, raw_context: object) -> None:
        now = int(now_ns)
        ctx = _json_obj(raw_context)
        if ctx is None:
            return
        source = _parse_u64(ctx.get("goal_source_stamp_ns"))
        key = ctx.get("goal_key", ctx.get("key"))
        if not isinstance(key, str):
            key = "" if key is None else str(key)
        if self.state in (BRIDGE_IDLE, BRIDGE_STOPPING, BRIDGE_PENDING_ACK,
                          BRIDGE_OWNED_ACTIVE) or self.state in FAULT_STATES:
            if (self.state == BRIDGE_PENDING_ACK and source is not None
                    and source == self.pending_issue_stamp_ns):
                # Exact acknowledgement of the one in-flight issue.
                old = self.active_issue_stamp_ns
                if old is not None:
                    self._remember_retired(old)
                self.active_issue_stamp_ns = int(source)
                self.active_goal_key = key
                self.active_goal_source_seq = _as_int(ctx.get("goal_source_seq"))
                self.follow_update_seq = 0
                self.previous_active_issue_stamp_ns = old
                self.handoff_ack_ns = now
                self.active_exec_seen = False
                self.pending_issue_stamp_ns = None
                self.pending_since_ns = None
                self._set_state(BRIDGE_OWNED_ACTIVE, "GOAL_CONTEXT_ACK", now)
                return
            if source is not None and source in self._known_own_stamps():
                # Late duplicate/old own context: never foreign, never a new
                # acknowledgement, never an active-key overwrite.
                return
            if self.state in (BRIDGE_YIELDED, BRIDGE_YIELDED_EXTERNAL_STOP):
                return
            self.foreign_owner_detected = True
            self._yield(now, "FOREIGN_GOAL_CONTEXT")
            return
        # Already latched YIELDED/YIELDED_EXTERNAL_STOP: record only.
        if self.state not in (BRIDGE_YIELDED, BRIDGE_YIELDED_EXTERNAL_STOP):
            if source is None or source not in self._known_own_stamps():
                self.foreign_owner_detected = True
                self._yield(now, "FOREIGN_GOAL_CONTEXT")

    # -------------------------------------------------------------- stopping
    def _enqueue_stop(self, now_ns: int, reason: str, *, start_episode: bool) -> None:
        stamp = max(int(now_ns), int(self.last_stop_stamp_ns or 0) + 1)
        if start_episode:
            self.cooldown_until_ns = max(int(self.cooldown_until_ns),
                                         int(now_ns) + self.cfg.stop_cooldown_ns)
            self._stop_retry_epoch_ns = int(now_ns)
            self.stop_acknowledged = False
        self.last_stop_stamp_ns = stamp
        self.last_stop_cutoff_guard_ns = max(self.last_stop_cutoff_guard_ns,
                                             stamp + self.cfg.stop_cooldown_ns)
        self.stop_sent_count += 1
        self.own_stop_stamps.append(stamp)
        while len(self.own_stop_stamps) > 128:
            self.own_stop_stamps.pop(0)
        self._out_stops.append(OutboundStop(stamp_ns=stamp, reason=reason))

    def _trigger_stop(self, now_ns: int, reason: str, new_state: str = BRIDGE_STOPPING) -> None:
        if self.state in LATCHED_STATES:
            return
        already_episode = self.state in STOPPING_OR_FAULT
        if already_episode and new_state == BRIDGE_STOPPING:
            return
        self._clear_pending_shadow()
        self._out_goals.clear()
        self._out_hot_updates.clear()
        self._retire_claims()
        self._enqueue_stop(now_ns, reason, start_episode=not already_episode)
        self._set_state(new_state, reason, now_ns)

    def _latch_fault(self, now_ns: int, state: str, reason: str) -> None:
        if state not in FAULT_STATES:
            raise ValueError(state)
        if self.state in (BRIDGE_YIELDED, BRIDGE_YIELDED_EXTERNAL_STOP):
            return
        had_claim = self._has_claim()
        already_episode = self.state in STOPPING_OR_FAULT
        if had_claim:
            self._retire_claims()
            self._enqueue_stop(now_ns, reason, start_episode=not already_episode)
        self._set_state(state, reason, now_ns)

    def _yield(self, now_ns: int, reason: str, *, external_stop: bool = False) -> None:
        # Never send /task/stop for a foreign owner (or an external stop).
        self._retire_claims()
        target = BRIDGE_YIELDED_EXTERNAL_STOP if external_stop else BRIDGE_YIELDED
        self._set_state(target, reason, now_ns)

    def on_external_stop(self, now_ns: int, stop_stamp_ns: Optional[int]) -> None:
        now = int(now_ns)
        stamp = _as_int(stop_stamp_ns)
        if stamp is not None and stamp in self.own_stop_stamps:
            return  # our own /task/stop echo; not an external override
        # Any stop not issued by us is latched.  Even when idle this prevents a
        # later FOLLOWING shadow from auto-resuming after someone pressed stop.
        self._yield(now, "EXTERNAL_TASK_STOP", external_stop=True)

    def on_cmd_vel(self, now_ns: int, linear_x_mps: float, linear_y_mps: float) -> None:
        if not (_finite(linear_x_mps) and _finite(linear_y_mps)):
            return
        speed = math.hypot(float(linear_x_mps), float(linear_y_mps))
        self.last_cmd_vel_mps = speed
        self.last_cmd_vel_rx_ns = int(now_ns)
        if self.state in (BRIDGE_PENDING_ACK, BRIDGE_OWNED_ACTIVE):
            if speed > self.cfg.overspeed_mps:
                self._latch_fault(now_ns, FAULT_OVERSPEED, "CMD_VEL_OVER_0_35_MPS")

    def _store_speed_params(self, params: Mapping[str, object]) -> None:
        stored: Dict[str, float] = {}
        for k in SPEED_PARAM_KEYS:
            v = params.get(k) if isinstance(params, Mapping) else None
            if _finite(v):
                stored[k] = float(v)
        self.speed_params = stored

    def apply_speed_guard(self, now_ns: int, ok: bool, reason: str,
                          params: Optional[Mapping[str, object]] = None) -> None:
        self.speed_guard_ok = ok is True
        self.speed_guard_reason = str(reason)
        if params is not None:
            self._store_speed_params(params)
        if self.speed_guard_ok:
            return
        if self.state in (BRIDGE_YIELDED, BRIDGE_YIELDED_EXTERNAL_STOP):
            return
        if self.state in STOPPING_OR_FAULT:
            # A guard failure always becomes its dedicated latched fault.  It
            # must not re-issue a new stop for every periodic sample.
            self._set_state(FAULT_SPEED_CAP_MISMATCH, "SPEED_GUARD:" + self.speed_guard_reason, now_ns)
            return
        self._latch_fault(now_ns, FAULT_SPEED_CAP_MISMATCH,
                          "SPEED_GUARD:" + self.speed_guard_reason)

    def _enqueue_stop_retry(self, now_ns: int) -> None:
        if self.last_stop_stamp_ns is None:
            return
        if int(now_ns) - int(self.last_stop_stamp_ns) < self.cfg.stop_retry_interval_ns:
            return
        self._enqueue_stop(now_ns, self.state_reason, start_episode=False)

    def tick(self, now_ns: int) -> None:
        """20 Hz watchdog; safe to call from callback or an independent timer."""
        now = int(now_ns)
        if (self.pending_shadow is not None
                and now > int(self.pending_shadow_deadline_ns)):
            reason = self.pending_shadow_reason or "SHADOW_STALE"
            self._clear_pending_shadow()
            self._reject(reason)
        if self.state == BRIDGE_STOPPING:
            if (not self.stop_acknowledged and self.last_stop_stamp_ns is not None
                    and now - self.last_stop_stamp_ns >= self.cfg.stop_retry_interval_ns
                    and now < self.cooldown_until_ns):
                self._enqueue_stop_retry(now)
            if now >= self.cooldown_until_ns:
                self._set_state(BRIDGE_IDLE, "STOP_COOLDOWN_DONE", now)
            return
        if self.state in FAULT_STATES:
            if (not self.stop_acknowledged and self.last_stop_stamp_ns is not None
                    and now - self.last_stop_stamp_ns >= self.cfg.stop_retry_interval_ns):
                self._enqueue_stop_retry(now)
            return
        if self.state in (BRIDGE_PENDING_ACK, BRIDGE_OWNED_ACTIVE):
            if not self._person_status_fresh(now):
                self._trigger_stop(now, "STATUS_STALE")
                return
            if self.state == BRIDGE_PENDING_ACK and self.pending_since_ns is not None:
                if now - self.pending_since_ns > self.cfg.pending_ack_timeout_ns:
                    self._trigger_stop(now, "PENDING_ACK_TIMEOUT")
                    return
            if not self._nav_streams_fresh(now):
                self._trigger_stop(now, "NAV_STATUS_STALE")
                return
            if (self.cfg.corner_coasting_enabled is True
                    and self._coast_started_mono is not None
                    and (float(self._monotonic_fn()) - self._coast_started_mono) > self.cfg.corner_coast_watchdog_s):
                self._trigger_stop(now, "CORNER_COAST_WATCHDOG_TIMEOUT")
                return
            if self._stop_if_coast_sync_expired(now):
                return
            # Do not wait for the next callback if the latest person status
            # already says this is not a valid following state.
            if not self._valid_following_status(now):
                p = self.person_status or {}
                if p.get("state") != "HOLD":
                    self._trigger_stop(now, "PERSON_STATUS_NOT_FOLLOWING")

    def on_shutdown(self, now_ns: int) -> None:
        if self._has_claim() and self.state not in LATCHED_STATES:
            self._trigger_stop(now_ns, "PROCESS_SHUTDOWN")

    # ---------------------------------------------------------------- status
    def status_dict(self, now_ns: Optional[int] = None) -> Dict[str, object]:
        now = int(now_ns) if now_ns is not None else None
        def age_ms(rx: Optional[int]) -> Optional[float]:
            if now is None or rx is None:
                return None
            return (now - rx) / 1e6
        e = self.execution_status or {}
        p = self.person_status or {}
        active_stamp = self.active_issue_stamp_ns if self.active_issue_stamp_ns is not None else self.pending_issue_stamp_ns
        goal_key = self.active_goal_key
        return {
            "bridge_state": self.state,
            "state_reason": self.state_reason,
            "stage2_live_enabled": bool(self.stage2_live_enabled),
            "confirm_real_motion": bool(self.confirm_real_motion),
            "lease_held": bool(self.lease_held),
            "speed_guard_ok": bool(self.speed_guard_ok),
            "speed_guard_reason": self.speed_guard_reason,
            "speed_params": dict(self.speed_params),
            "allow_elevated_speed_limit": bool(self.cfg.allow_elevated_speed_limit),
            "speed_limit_mps": self.cfg.speed_limit_mps,
            "max_vy_limit_mps": self.cfg.max_vy_limit_mps,
            "overspeed_mps": self.cfg.overspeed_mps,
            "active_issue_stamp_ns": active_stamp,
            "active_goal_key": goal_key,
            "pending_issue_stamp_ns": self.pending_issue_stamp_ns,
            "previous_active_issue_stamp_ns": self.previous_active_issue_stamp_ns,
            "handoff_ack_ns": self.handoff_ack_ns,
            "active_exec_seen": bool(self.active_exec_seen),
            "handoff_grace_s": self.cfg.handoff_grace_s,
            "last_issued_stamp_ns": int(self.last_issued_stamp_ns),
            "last_shadow_stamp_ns": self.last_shadow_stamp_ns,
            "pending_shadow_stamp_ns": (None if self.pending_shadow is None
                                        else int(self.pending_shadow.stamp_ns)),
            "pending_shadow_reason": self.pending_shadow_reason,
            "pending_shadow_deadline_ns": int(self.pending_shadow_deadline_ns),
            "cooldown_until_ns": int(self.cooldown_until_ns),
            "last_stop_stamp_ns": self.last_stop_stamp_ns,
            "last_stop_cutoff_guard_ns": int(self.last_stop_cutoff_guard_ns),
            "stop_acknowledged": bool(self.stop_acknowledged),
            "foreign_owner_detected": bool(self.foreign_owner_detected),
            "issued_goal_count": int(self.issued_goal_count),
            "issued_hot_update_count": int(self.issued_hot_update_count),
            "follow_hot_update_enabled": bool(self.cfg.follow_hot_update_enabled),
            "hot_update_connected": bool(self.hot_update_connected),
            "corner_coasting_enabled": bool(self.cfg.corner_coasting_enabled),
            "corner_coast_active": (self._coast_started_mono is not None),
            "corner_coast_elapsed_s": (round(max(0.0, float(self._monotonic_fn()) - self._coast_started_mono), 3)
                                       if self._coast_started_mono is not None else 0.0),
            "active_goal_source_seq": self.active_goal_source_seq,
            "follow_update_seq": int(self.follow_update_seq),
            "stop_sent_count": int(self.stop_sent_count),
            "last_cmd_vel_mps": self.last_cmd_vel_mps,
            "rejected_shadow_count": int(self.rejected_shadow_count),
            "last_reject_reason": self.last_reject_reason,
            "transport_ready": bool(self.transport_ready),
            "last_goal_seq": self.last_goal_seq,
            "person_state": p.get("state"),
            "person_state_reason": p.get("state_reason"),
            "person_locked_id": p.get("locked_id"),
            "person_state_seq": p.get("state_seq"),
            "person_status_age_ms": age_ms(self.person_status_rx_ns),
            "execution_status_age_ms": age_ms(self.execution_status_rx_ns),
            "controller_status_age_ms": age_ms(self.controller_status_rx_ns),
            "nav_fsm_state": e.get("fsm_state"),
            "nav_navigation_active": e.get("navigation_active"),
            "nav_have_target": e.get("have_target"),
            "nav_goal_source_stamp_ns": e.get("goal_source_stamp_ns"),
            "nav_goal_key": e.get("goal_key"),
            "nav_goal_wait_reason": e.get("goal_wait_reason"),
            "nav_termination_reason": e.get("termination_reason"),
        }


# ---------------------------------------------------------------------------
# ROS1 thin wrapper (only imported/executed when this file is run as a node)
# ---------------------------------------------------------------------------

def _ros_node_pid(node_name: str) -> Optional[int]:
    """Read a ROS1 node's OS PID via the node XML-RPC getPid API.

    Verified in TASK-027 step 1 against the live G1 stack (rosnode info prints
    a Pid row from this same node API).  It avoids fragile /proc name scans.
    """
    try:
        import xmlrpc.client
        from rosgraph import Master
        uri = Master("/person_follow_stage2_bridge_probe").lookupNode(node_name)
        if not isinstance(uri, str) or not uri:
            return None
        proxy = xmlrpc.client.ServerProxy(uri, allow_none=True)
        code, _msg, pid = proxy.getPid("/person_follow_stage2_bridge_probe")
        if code != 1:
            return None
        return int(pid) if int(pid) > 0 else None
    except Exception:
        return None


def _ros_boot_id() -> str:
    try:
        with open("/proc/sys/kernel/random/boot_id", "r", encoding="utf-8") as fh:
            return fh.read().strip()
    except Exception:
        return ""


def _read_speed_params_ros() -> Dict[str, object]:
    import rospy
    out: Dict[str, object] = {}
    for key, param in SPEED_PARAM_TOPICS.items():
        try:
            out[key] = rospy.get_param(param, None)
        except Exception:
            out[key] = None
    return out


def _probe_speed_guard(lease: LeaseBackend, session_path: str,
                       max_speed_mps: float,
                       max_vy_limit_mps: float = SAFE_MAX_VY_LIMIT_MPS,
                       allow_elevated_speed_limit: bool = False
                       ) -> Tuple[GuardResult, Dict[str, object]]:
    params = _read_speed_params_ros()
    token = read_speed_session_file(session_path)
    scan_pid = _ros_node_pid("/scan_planner_node")
    ctrl_pid = _ros_node_pid("/closed_loop_controller")
    boot = _ros_boot_id()
    result = evaluate_speed_guard(params, token, scan_pid, ctrl_pid, boot,
                                  lease_held=lease.held, max_speed_mps=max_speed_mps,
                                  max_vy_limit_mps=max_vy_limit_mps,
                                  allow_elevated_speed_limit=allow_elevated_speed_limit)
    return result, params


def main() -> None:
    import rospy
    import threading
    from geometry_msgs.msg import PoseStamped, Twist
    from std_msgs.msg import String

    rospy.init_node("person_follow_stage2_bridge", anonymous=False)

    raw_live = rospy.get_param("~stage2_live_enabled", False)
    raw_confirm = rospy.get_param("~confirm_real_motion", False)
    switch_gate = evaluate_start_gate(raw_live, raw_confirm, lease_acquired=False,
                                      speed_guard_ok=False)
    if switch_gate.reason == "DISABLED_DEFAULT":
        rospy.loginfo("person_follow_stage2_bridge disabled by default; no subscriptions/control publishers created.")
        return
    if switch_gate.reason != "DISABLED_DEFAULT" and not (raw_live is True and raw_confirm is True):
        rospy.logfatal("person_follow_stage2_bridge: BOTH ~stage2_live_enabled and ~confirm_real_motion must be strictly True.")
        return

    lease_path = str(rospy.get_param("~lease_path", DEFAULT_LEASE_PATH))
    session_path = str(rospy.get_param("~low_speed_session_file", DEFAULT_SESSION_PATH))
    raw_allow_elevated = rospy.get_param("~allow_elevated_speed_limit", False)
    raw_hot_update = rospy.get_param("~follow_hot_update_enabled", False)
    raw_corner_coast = rospy.get_param("~corner_coasting_enabled", False)
    try:
        cfg = Stage2BridgeConfig(
            speed_limit_mps=float(rospy.get_param("~speed_limit_mps", SAFE_SPEED_LIMIT_MPS)),
            max_vy_limit_mps=float(rospy.get_param("~max_vy_limit_mps", SAFE_MAX_VY_LIMIT_MPS)),
            overspeed_mps=float(rospy.get_param("~overspeed_mps", SAFE_OVERSPEED_MPS)),
            handoff_grace_s=float(rospy.get_param("~handoff_grace_s", 1.0)),
            allow_elevated_speed_limit=raw_allow_elevated,
            follow_hot_update_enabled=raw_hot_update,
            corner_coasting_enabled=raw_corner_coast,
            corner_coast_watchdog_s=float(rospy.get_param("~corner_coast_watchdog_s", 2.6)),
        )
        cfg.validate()
    except Exception as exc:
        rospy.logfatal("person_follow_stage2_bridge: invalid speed limit parameters: %s", exc)
        return
    if cfg.allow_elevated_speed_limit is True:
        rospy.logwarn("person_follow_stage2_bridge: EXPLICIT elevated speed limit allowed "
                      "(speed_limit_mps=%.3f max_vy_limit_mps=%.3f overspeed_mps=%.3f)",
                      cfg.speed_limit_mps, cfg.max_vy_limit_mps, cfg.overspeed_mps)
    lease = FcntlFileLease(lease_path)
    try:
        if not lease.acquire():
            rospy.logfatal("person_follow_stage2_bridge: single-writer lease unavailable; refusing to start.")
            return
        speed_res, speed_params = _probe_speed_guard(
            lease, session_path, cfg.speed_limit_mps, cfg.max_vy_limit_mps,
            cfg.allow_elevated_speed_limit)
        gate = evaluate_start_gate(raw_live, raw_confirm, lease.held, speed_res.ok)
        if not gate.ok:
            rospy.logfatal("person_follow_stage2_bridge: startup safety gate rejected: %s (%s)",
                           gate.reason, speed_res.reason)
            return

        # Only after switches + lease + speed session are all verified.
        core = Stage2BridgeCore(cfg, stage2_live_enabled=True, confirm_real_motion=True,
                                lease_held=lease.held, speed_guard_ok=True,
                                speed_params=speed_params)
        core_lock = threading.RLock()
        bridge_pub = rospy.Publisher("/person_follow/bridge_status", String, queue_size=10)
        goal_pub = rospy.Publisher("/move_base_simple/goal", PoseStamped, queue_size=cfg.goal_queue_size)
        stop_pub = rospy.Publisher("/task/stop", PoseStamped, queue_size=cfg.stop_queue_size)
        hot_update_pub = (rospy.Publisher("/navigation/follow_target_update", String, queue_size=4)
                          if cfg.follow_hot_update_enabled is True else None)
        last_status_ns = [0]
        last_speed_probe_ns = [0]

        def stamp_time(ns: int) -> rospy.Time:
            secs, nsecs = split_stamp_ns(ns)
            return rospy.Time(secs=secs, nsecs=nsecs)

        def now_ns() -> int:
            return int(rospy.Time.now().to_nsec())

        def publish_bridge_status(now: int, force: bool = False) -> None:
            with core_lock:
                if not force and now - last_status_ns[0] < 200_000_000:
                    return
                last_status_ns[0] = int(now)
                try:
                    bridge_pub.publish(String(data=json.dumps(core.status_dict(now), sort_keys=True,
                                                              separators=(",", ":"), ensure_ascii=False)))
                except Exception as exc:  # pragma: no cover - defensive ROS boundary
                    rospy.logerr("person_follow_stage2_bridge: status publish failed: %s", exc)

        def drain_outbox() -> None:
            with core_lock:
                # Stops first: a safety stop never waits behind a goal.
                for stop in core.pop_outbound_stops():
                    msg = PoseStamped()
                    msg.header.stamp = stamp_time(stop.stamp_ns)
                    msg.header.frame_id = "map"
                    stop_pub.publish(msg)
                for goal in core.pop_outbound_goals():
                    msg = PoseStamped()
                    msg.header.stamp = stamp_time(goal.issue_stamp_ns)
                    if int(msg.header.stamp.to_nsec()) != int(goal.issue_stamp_ns):
                        rospy.logfatal("person_follow_stage2_bridge: issue stamp precision check failed")
                        continue
                    msg.header.frame_id = "map"
                    msg.pose.position.x = float(goal.x_m)
                    msg.pose.position.y = float(goal.y_m)
                    msg.pose.position.z = 0.0
                    msg.pose.orientation.x = float(goal.qx)
                    msg.pose.orientation.y = float(goal.qy)
                    msg.pose.orientation.z = float(goal.qz)
                    msg.pose.orientation.w = float(goal.qw)
                    goal_pub.publish(msg)
                    # rospy overwrites msg.header.seq during publish(); record the
                    # value actually sent for auxiliary logging only.
                    core.note_goal_published(msg.header.seq)
                for upd in core.pop_outbound_hot_updates():
                    if hot_update_pub is not None:
                        hot_update_pub.publish(String(data=upd.to_json()))

        def on_person_status(msg: String) -> None:
            with core_lock:
                now = now_ns()
                core.on_person_status(now, str(msg.data))
                drain_outbox()
                publish_bridge_status(now)

        def on_goal_shadow(msg: PoseStamped) -> None:
            with core_lock:
                now = now_ns()
                q = msg.pose.orientation
                shadow = ShadowGoal(stamp_ns=int(msg.header.stamp.to_nsec()),
                                    frame_id=str(msg.header.frame_id),
                                    x_m=float(msg.pose.position.x), y_m=float(msg.pose.position.y),
                                    qx=float(q.x), qy=float(q.y), qz=float(q.z), qw=float(q.w))
                core.on_goal_shadow(now, shadow)
                drain_outbox()
                publish_bridge_status(now)

        def on_goal_context(msg: String) -> None:
            with core_lock:
                now = now_ns()
                core.on_goal_context(now, str(msg.data))
                drain_outbox()
                publish_bridge_status(now)

        def on_execution_status(msg: String) -> None:
            with core_lock:
                now = now_ns()
                core.on_execution_status(now, str(msg.data))
                drain_outbox()
                publish_bridge_status(now)

        def on_controller_status(msg: String) -> None:
            with core_lock:
                core.on_controller_status(now_ns(), str(msg.data))

        def on_cmd_vel(msg: Twist) -> None:
            with core_lock:
                now = now_ns()
                core.on_cmd_vel(now, float(msg.linear.x), float(msg.linear.y))
                drain_outbox()
                publish_bridge_status(now)

        def on_task_stop(msg: PoseStamped) -> None:
            with core_lock:
                now = now_ns()
                core.on_external_stop(now, int(msg.header.stamp.to_nsec()))
                drain_outbox()
                publish_bridge_status(now)

        def on_timer(_event: object) -> None:
            with core_lock:
                now = now_ns()
                if now - last_speed_probe_ns[0] >= 1_000_000_000:
                    last_speed_probe_ns[0] = now
                    res, params = _probe_speed_guard(
                        lease, session_path, cfg.speed_limit_mps, cfg.max_vy_limit_mps,
                        cfg.allow_elevated_speed_limit)
                    core.apply_speed_guard(now, res.ok, res.reason, params)
                goal_conn = goal_pub.get_num_connections() > 0
                stop_conn = stop_pub.get_num_connections() >= 2
                hot_conn = (hot_update_pub.get_num_connections() > 0
                            if hot_update_pub is not None else False)
                core.set_transport_ready(goal_conn, stop_conn, hot_conn)
                core.tick(now)
                drain_outbox()
                publish_bridge_status(now)

        rospy.Subscriber("/person_follow/status", String, on_person_status, queue_size=10)
        rospy.Subscriber("/person_follow/goal_shadow", PoseStamped, on_goal_shadow, queue_size=10)
        rospy.Subscriber("/navigation/goal_context", String, on_goal_context, queue_size=10)
        rospy.Subscriber("/navigation/execution_status", String, on_execution_status, queue_size=10)
        rospy.Subscriber("/navigation/controller_status", String, on_controller_status, queue_size=10)
        rospy.Subscriber("/control/cmd_vel", Twist, on_cmd_vel, queue_size=50)
        rospy.Subscriber("/task/stop", PoseStamped, on_task_stop, queue_size=10)
        timer = rospy.Timer(rospy.Duration(0.05), on_timer)

        def on_shutdown() -> None:
            try:
                with core_lock:
                    now = now_ns()
                    core.on_shutdown(now)
                    drain_outbox()
            except Exception:
                pass

        rospy.on_shutdown(on_shutdown)
        try:
            rospy.spin()
        finally:
            try:
                timer.shutdown()
            except Exception:
                pass
            with core_lock:
                core.on_shutdown(now_ns())
                drain_outbox()
    finally:
        lease.release()


if __name__ == "__main__":
    main()
