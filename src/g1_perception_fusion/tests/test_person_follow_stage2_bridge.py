"""TASK-027 phase-2A unit tests for the stage-2 person-follow bridge.

Pure Python only: no ROS master, no robot, no real goal/stop publisher is ever
created by these tests.  They pin the safety gates (switches, lease, 4 speed
params, PID/boot session token, watchdog, ownership and the /task/stop carve).
"""

import ast
import json
import math
import sys
import threading
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import person_follow_stage2_bridge as pf


NS = 1_000_000_000
T0 = 100 * NS
SPEED_PARAMS = {
    "max_vx": 0.30, "max_vy": 0.25,
    "manager_max_vel": 0.30, "optimization_max_vel": 0.30,
}
SPEED_TOKEN = dict(SPEED_PARAMS, scan_pid=111, controller_pid=222, boot_id="boot-test")
ELEVATED_SPEED_PARAMS = {
    "max_vx": 0.70, "max_vy": 0.35,
    "manager_max_vel": 0.70, "optimization_max_vel": 0.70,
}
ELEVATED_SPEED_TOKEN = dict(ELEVATED_SPEED_PARAMS, scan_pid=111,
                            controller_pid=222, boot_id="boot-test")


def pstatus(seq=1, state="FOLLOWING", reason="FOLLOWING", enabled=True,
            dry_run=True, locked_id=7):
    return {"state": state, "state_reason": reason,
            "enabled": enabled, "dry_run": dry_run,
            "locked_id": locked_id, "state_seq": seq, "target_id": locked_id}


def ctrl_status():
    return {"mode": "EXEC_TRAJ", "goal_context_key": "goal-key",
            "source_monotonic_s": 123.4}


def exec_status(source="0", active=False, have_target=False, fsm="WAIT_TARGET",
                wait="NONE", term="NONE", pose=(0.0, 0.0, 0.0),
                pose_valid=True, key="", seq=0):
    return {"fsm_state": fsm, "navigation_active": active,
            "have_target": have_target, "goal_source_stamp_ns": str(source),
            "goal_source_seq": seq, "goal_key": key,
            "goal_wait_reason": wait, "termination_reason": term,
            "pose_valid": pose_valid, "pose": list(pose)}


def shadow(now, x=1.0, y=0.5, yaw=0.0, stamp_ns=None, frame="map", qscale=1.0):
    if stamp_ns is None:
        stamp_ns = now - 50_000_000
    qz = math.sin(yaw / 2.0) * qscale
    qw = math.cos(yaw / 2.0) * qscale
    return pf.ShadowGoal(stamp_ns=int(stamp_ns), frame_id=frame,
                         x_m=float(x), y_m=float(y), qx=0.0, qy=0.0,
                         qz=qz, qw=qw)


def make_core(now=T0, cfg=None, **kwargs):
    if cfg is None:
        cfg = pf.Stage2BridgeConfig()
    kwargs.setdefault("speed_params", SPEED_PARAMS)
    core = pf.Stage2BridgeCore(cfg, **kwargs)
    core.set_transport_ready(True, True)
    core.on_person_status(now, json.dumps(pstatus(1)))
    core.on_controller_status(now, json.dumps(ctrl_status()))
    core.on_execution_status(now, json.dumps(exec_status()))
    return core


def issue_goal(core, now, x=1.0, y=0.5, yaw=0.0, stamp_ns=None):
    ok = core.on_goal_shadow(now, shadow(now, x=x, y=y, yaw=yaw, stamp_ns=stamp_ns))
    out = core.pop_outbound_goals()
    return ok, (out[0] if out else None)


def ack_goal(core, now, issue_stamp, key="goal-key", active=True, pose=(0.0, 0.0, 0.0)):
    core.on_goal_context(now, json.dumps({"goal_source_stamp_ns": str(issue_stamp),
                                          "goal_key": key}))
    core.on_controller_status(now, json.dumps(ctrl_status()))
    if active:
        core.on_execution_status(now, json.dumps(exec_status(
            source=str(issue_stamp), active=True, have_target=True, fsm="EXEC_TRAJ",
            key=key, pose=pose)))
    return core.state


def make_owned(now=T0, x=1.0, y=0.5):
    core = make_core(now)
    ok, goal = issue_goal(core, now, x=x, y=y)
    assert ok and goal is not None
    ack_goal(core, now, goal.issue_stamp_ns)
    return core, goal


class StartupAndGuardTests(unittest.TestCase):
    def test_start_gate_requires_strict_both_switches(self):
        self.assertFalse(pf.evaluate_start_gate(False, False, False, False).ok)
        self.assertEqual(pf.evaluate_start_gate(False, False, False, False).reason,
                         "DISABLED_DEFAULT")
        for live, confirm in ((True, False), (False, True), (1, True), (True, "true"),
                              (None, None), (0, 0)):
            res = pf.evaluate_start_gate(live, confirm, True, True)
            self.assertFalse(res.ok, (live, confirm))
        self.assertEqual(pf.evaluate_start_gate(True, True, False, True).reason,
                         "LEASE_NOT_HELD")
        self.assertEqual(pf.evaluate_start_gate(True, True, True, False).reason,
                         "SPEED_GUARD_NOT_OK")
        self.assertTrue(pf.evaluate_start_gate(True, True, True, True).ok)

    def test_speed_guard_all_four_params(self):
        ok = pf.evaluate_speed_guard(SPEED_PARAMS, SPEED_TOKEN, 111, 222, "boot-test")
        self.assertTrue(ok.ok, ok.reason)
        for key in pf.SPEED_PARAM_KEYS:
            params = dict(SPEED_PARAMS)
            params[key] = 0.300001
            res = pf.evaluate_speed_guard(params, dict(SPEED_TOKEN, **params),
                                           111, 222, "boot-test")
            self.assertFalse(res.ok, key)
            self.assertIn(key, res.reason)
        # Only lowering max_vx is not enough: max_vy 0.35 still passes 0.30.
        params = dict(SPEED_PARAMS, max_vx=0.30, max_vy=0.35)
        token = dict(SPEED_TOKEN, **params)
        res = pf.evaluate_speed_guard(params, token, 111, 222, "boot-test")
        self.assertFalse(res.ok)
        self.assertIn("max_vy", res.reason)
        zero = dict(SPEED_PARAMS, max_vx=0.0)
        self.assertFalse(pf.evaluate_speed_guard(zero, dict(SPEED_TOKEN, **zero),
                                                  111, 222, "boot-test").ok)

    def test_speed_guard_token_pids_boot_id_and_lease(self):
        for changed in ({"scan_pid": 112}, {"controller_pid": 223},
                        {"boot_id": "other-boot"}, {"manager_max_vel": 0.20}):
            token = dict(SPEED_TOKEN, **changed)
            res = pf.evaluate_speed_guard(SPEED_PARAMS, token, 111, 222, "boot-test")
            self.assertFalse(res.ok, changed)
        self.assertFalse(pf.evaluate_speed_guard(SPEED_PARAMS, None, 111, 222, "boot-test").ok)
        self.assertFalse(pf.evaluate_speed_guard(SPEED_PARAMS, SPEED_TOKEN, None, 222, "boot-test").ok)
        self.assertFalse(pf.evaluate_speed_guard(SPEED_PARAMS, SPEED_TOKEN, 111, None, "boot-test").ok)
        self.assertFalse(pf.evaluate_speed_guard(SPEED_PARAMS, SPEED_TOKEN, 111, 222,
                                                  "boot-test", lease_held=False).ok)
        # token with the old singular max_vel does not satisfy the two checks
        old_token = {k: v for k, v in SPEED_TOKEN.items()
                     if k not in ("manager_max_vel", "optimization_max_vel")}
        old_token["max_vel"] = 0.30
        self.assertFalse(pf.evaluate_speed_guard(SPEED_PARAMS, old_token, 111, 222,
                                                  "boot-test").ok)

    def test_injected_lease_backend_mutual_exclusion(self):
        class FakeLease(pf.LeaseBackend):
            def __init__(self, state):
                self.state = state

            @property
            def held(self):
                return self.state["held"]

            def acquire(self):
                if self.state["held"]:
                    return False
                self.state["held"] = True
                return True

            def release(self):
                self.state["held"] = False

        state = {"held": False}
        first, second = FakeLease(state), FakeLease(state)
        self.assertTrue(first.acquire())
        self.assertFalse(second.acquire())
        self.assertTrue(pf.evaluate_start_gate(True, True, first.held, True).ok)
        first.release()
        self.assertTrue(second.acquire())
        second.release()

    def test_integer_timestamp_round_trip_never_float_seconds(self):
        for value in (1, 999_999_999, NS, 1_798_078_966_256_253_123,
                      1_798_078_966_299_999_999):
            secs, nsecs = pf.split_stamp_ns(value)
            self.assertGreaterEqual(secs, 0)
            self.assertGreaterEqual(nsecs, 0)
            self.assertLess(nsecs, NS)
            self.assertEqual(pf.compose_stamp_ns(secs, nsecs), value)
        source = Path(pf.__file__).read_text(encoding="utf-8")
        self.assertNotIn("from_sec(issue", source)
        self.assertNotIn("from_sec(goal", source)
        self.assertIn("split_stamp_ns(ns)", source)

    def test_main_uses_one_rlock_and_gates_before_real_publishers(self):
        source = Path(pf.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        main = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "main")
        self.assertEqual(source.count("threading.RLock()"), 1)
        self.assertIn("core_lock = threading.RLock()", source)
        names = {"on_person_status", "on_goal_shadow", "on_goal_context",
                 "on_execution_status", "on_controller_status", "on_cmd_vel",
                 "on_task_stop", "on_timer", "publish_bridge_status", "drain_outbox", "on_shutdown"}
        for fn in ast.walk(main):
            if isinstance(fn, ast.FunctionDef) and fn.name in names:
                has_lock = any(
                    isinstance(n, ast.With) and any(
                        isinstance(it.context_expr, ast.Name) and it.context_expr.id == "core_lock"
                        for it in n.items)
                    for n in ast.walk(fn))
                self.assertTrue(has_lock, fn.name)
        segment = ast.get_source_segment(source, main)
        first_pub = segment.index("rospy.Publisher(")
        for required in ("evaluate_start_gate(", "FcntlFileLease(", "lease.acquire(",
                         "_probe_speed_guard(", "evaluate_start_gate("):
            self.assertLess(segment.index(required), first_pub, required)
        self.assertLess(segment.index("DISABLED_DEFAULT"), first_pub)

    def test_speed_session_file_missing_or_garbage_fails(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(pf.read_speed_session_file(str(Path(d) / "missing.json")))
            p = Path(d) / "bad.json"
            p.write_text("{not json", encoding="utf-8")
            self.assertIsNone(pf.read_speed_session_file(str(p)))
            p.write_text("[]", encoding="utf-8")
            self.assertIsNone(pf.read_speed_session_file(str(p)))


class ElevatedSpeedLimitTests(unittest.TestCase):
    def test_safe_defaults_unchanged_and_elevated_caps_need_explicit_flag(self):
        cfg = pf.Stage2BridgeConfig()
        self.assertFalse(cfg.allow_elevated_speed_limit)
        self.assertEqual(cfg.speed_limit_mps, 0.30)
        self.assertEqual(cfg.max_vy_limit_mps, 0.30)
        self.assertEqual(cfg.overspeed_mps, 0.35)
        cfg.validate()
        # Default guard still rejects the field 0.70/0.35 configuration.
        res = pf.evaluate_speed_guard(ELEVATED_SPEED_PARAMS, ELEVATED_SPEED_TOKEN,
                                      111, 222, "boot-test")
        self.assertFalse(res.ok)
        self.assertIn("SPEED_PARAM_OVER_LIMIT", res.reason)
        # Passing the raised limits without the explicit flag is rejected too.
        res = pf.evaluate_speed_guard(
            ELEVATED_SPEED_PARAMS, ELEVATED_SPEED_TOKEN, 111, 222, "boot-test",
            max_speed_mps=0.70, max_vy_limit_mps=0.35)
        self.assertFalse(res.ok)
        # Non-bool flag is not silently treated as true.
        self.assertFalse(pf.evaluate_speed_guard(
            ELEVATED_SPEED_PARAMS, ELEVATED_SPEED_TOKEN, 111, 222, "boot-test",
            max_speed_mps=0.70, max_vy_limit_mps=0.35,
            allow_elevated_speed_limit="true").ok)
        # Config gates: a raised value without the flag never validates.
        with self.assertRaises(ValueError):
            pf.Stage2BridgeConfig(speed_limit_mps=0.70).validate()
        with self.assertRaises(ValueError):
            pf.Stage2BridgeConfig(max_vy_limit_mps=0.35,
                                  overspeed_mps=0.35).validate()
        with self.assertRaises(ValueError):
            pf.Stage2BridgeConfig(overspeed_mps=0.75).validate()
        # Explicit flag allows exactly the field-approved set.
        cfg = pf.Stage2BridgeConfig(
            speed_limit_mps=0.70, max_vy_limit_mps=0.35, overspeed_mps=0.75,
            allow_elevated_speed_limit=True)
        cfg.validate()
        # Hard caps: over any of 0.70 / 0.35 / 0.75 is rejected.
        for bad in (
            dict(speed_limit_mps=0.7001, max_vy_limit_mps=0.35, overspeed_mps=0.75),
            dict(speed_limit_mps=0.70, max_vy_limit_mps=0.3501, overspeed_mps=0.75),
            dict(speed_limit_mps=0.70, max_vy_limit_mps=0.35, overspeed_mps=0.7501),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    pf.Stage2BridgeConfig(allow_elevated_speed_limit=True, **bad).validate()

    def test_elevated_guard_accepts_field_limits_and_still_checks_everything(self):
        res = pf.evaluate_speed_guard(
            ELEVATED_SPEED_PARAMS, ELEVATED_SPEED_TOKEN, 111, 222, "boot-test",
            max_speed_mps=0.70, max_vy_limit_mps=0.35,
            allow_elevated_speed_limit=True)
        self.assertTrue(res.ok, res.reason)
        # The same params without explicit allow are rejected by cap enforcement.
        res = pf.evaluate_speed_guard(
            ELEVATED_SPEED_PARAMS, ELEVATED_SPEED_TOKEN, 111, 222, "boot-test",
            max_speed_mps=0.70, max_vy_limit_mps=0.35,
            allow_elevated_speed_limit=False)
        self.assertFalse(res.ok)
        # Over the elevated caps is still rejected even with the flag.
        for key in ("max_vx", "manager_max_vel", "optimization_max_vel"):
            params = dict(ELEVATED_SPEED_PARAMS, **{key: 0.7005})
            token = dict(ELEVATED_SPEED_TOKEN, **params)
            res = pf.evaluate_speed_guard(
                params, token, 111, 222, "boot-test", max_speed_mps=0.70,
                max_vy_limit_mps=0.35, allow_elevated_speed_limit=True)
            self.assertFalse(res.ok, key)
            self.assertIn("SPEED_PARAM_OVER_LIMIT:" + key, res.reason)
        params = dict(ELEVATED_SPEED_PARAMS, max_vy=0.3505)
        res = pf.evaluate_speed_guard(
            params, dict(ELEVATED_SPEED_TOKEN, **params), 111, 222, "boot-test",
            max_speed_mps=0.70, max_vy_limit_mps=0.35,
            allow_elevated_speed_limit=True)
        self.assertFalse(res.ok)
        self.assertIn("max_vy", res.reason)
        # Limits above the hard caps can never be passed in as an override.
        res = pf.evaluate_speed_guard(
            ELEVATED_SPEED_PARAMS, ELEVATED_SPEED_TOKEN, 111, 222, "boot-test",
            max_speed_mps=0.7001, max_vy_limit_mps=0.35,
            allow_elevated_speed_limit=True)
        self.assertFalse(res.ok)
        self.assertIn("OVERRIDE_OUT_OF_RANGE", res.reason)
        # Token/PID/boot/lease interlocks remain active at the raised limits.
        res = pf.evaluate_speed_guard(
            ELEVATED_SPEED_PARAMS, dict(ELEVATED_SPEED_TOKEN, max_vx=0.69),
            111, 222, "boot-test", max_speed_mps=0.70, max_vy_limit_mps=0.35,
            allow_elevated_speed_limit=True)
        self.assertFalse(res.ok)
        self.assertIn("SESSION_TOKEN_SPEED_MISMATCH", res.reason)
        res = pf.evaluate_speed_guard(
            ELEVATED_SPEED_PARAMS, ELEVATED_SPEED_TOKEN, 111, 222, "boot-test",
            max_speed_mps=0.70, max_vy_limit_mps=0.35,
            allow_elevated_speed_limit=True, lease_held=False)
        self.assertFalse(res.ok)

    def test_elevated_runtime_overspeed_and_param_drift(self):
        cfg = pf.Stage2BridgeConfig(
            speed_limit_mps=0.70, max_vy_limit_mps=0.35, overspeed_mps=0.75,
            allow_elevated_speed_limit=True)
        core = make_core(T0, cfg=cfg, speed_params=ELEVATED_SPEED_PARAMS)
        ok, goal = issue_goal(core, T0)
        self.assertTrue(ok, core.last_reject_reason)
        ack_goal(core, T0, goal.issue_stamp_ns)
        # 0.74 m/s is below the field permitted overspeed threshold 0.75.
        core.on_cmd_vel(T0 + 10, 0.74, 0.0)
        self.assertEqual(core.state, pf.BRIDGE_OWNED_ACTIVE)
        self.assertEqual(core.pop_outbound_stops(), [])
        core.on_cmd_vel(T0 + 20, 0.76, 0.0)
        self.assertEqual(core.state, pf.FAULT_OVERSPEED)
        self.assertEqual(len(core.pop_outbound_stops()), 1)
        s = core.status_dict(T0 + 20)
        self.assertTrue(s["allow_elevated_speed_limit"])
        self.assertEqual(s["speed_limit_mps"], 0.70)
        self.assertEqual(s["max_vy_limit_mps"], 0.35)
        self.assertEqual(s["overspeed_mps"], 0.75)
        # A runtime speed parameter drift to 0.71 is rejected at the raised cap
        # and the core latches FAULT_SPEED_CAP_MISMATCH + stop.
        bad = dict(ELEVATED_SPEED_PARAMS, max_vx=0.71)
        res = pf.evaluate_speed_guard(
            bad, dict(ELEVATED_SPEED_TOKEN, **bad), 111, 222, "boot-test",
            max_speed_mps=0.70, max_vy_limit_mps=0.35,
            allow_elevated_speed_limit=True)
        self.assertFalse(res.ok)
        self.assertIn("SPEED_PARAM_OVER_LIMIT:max_vx", res.reason)
        core2 = make_core(T0, cfg=cfg, speed_params=ELEVATED_SPEED_PARAMS)
        ok, goal = issue_goal(core2, T0)
        self.assertTrue(ok, core2.last_reject_reason)
        ack_goal(core2, T0, goal.issue_stamp_ns)
        core2.apply_speed_guard(T0 + 20, res.ok, res.reason, bad)
        self.assertEqual(core2.state, pf.FAULT_SPEED_CAP_MISMATCH)
        self.assertEqual(len(core2.pop_outbound_stops()), 1)

    def test_short_path_margin_uses_actual_070_field_limit(self):
        cfg = pf.Stage2BridgeConfig(
            speed_limit_mps=0.70, max_vy_limit_mps=0.35, overspeed_mps=0.75,
            allow_elevated_speed_limit=True)
        # pose age 0.25 s -> 0.60 + 0.70*0.25 = 0.775 m: 0.75 m is rejected.
        t = T0 + 250_000_000
        core = make_core(T0, cfg=cfg, speed_params=ELEVATED_SPEED_PARAMS)
        core.on_person_status(t, json.dumps(pstatus(2)))
        ok = core.on_goal_shadow(t, shadow(t, x=0.75, y=0.0, stamp_ns=t - 20_000_000))
        self.assertFalse(ok)
        self.assertEqual(core.last_reject_reason, "SHORT_PATH_TOO_CLOSE")
        # 0.80 m clears the same speed*age margin.
        core2 = make_core(T0, cfg=cfg, speed_params=ELEVATED_SPEED_PARAMS)
        core2.on_person_status(t, json.dumps(pstatus(2)))
        ok, goal = issue_goal(core2, t, x=0.80, y=0.0, stamp_ns=t - 20_000_000)
        self.assertTrue(ok, core2.last_reject_reason)
        self.assertIsNotNone(goal)


class OwnershipTests(unittest.TestCase):
    def test_issue_and_ack_with_seq_overwrite_and_integer_stamp(self):
        core = make_core(T0)
        self.assertTrue(core.transport_ready)
        shadow_stamp = T0 - 100_000_000
        ok = core.on_goal_shadow(T0, shadow(T0, x=1.0, y=0.5, stamp_ns=shadow_stamp))
        self.assertTrue(ok, core.last_reject_reason)
        self.assertEqual(core.state, pf.BRIDGE_PENDING_ACK)
        goals = core.pop_outbound_goals()
        self.assertEqual(len(goals), 1)
        g = goals[0]
        self.assertEqual(g.issue_stamp_ns, T0)  # fresh now, not the old shadow stamp
        self.assertGreater(g.issue_stamp_ns, shadow_stamp)
        self.assertEqual(core.pending_issue_stamp_ns, g.issue_stamp_ns)
        self.assertEqual(core.issued_goal_count, 1)
        # rospy overwrites header.seq during publish(); the core records the
        # post-publish sequence for logs and matches ownership by exact stamp.
        core.note_goal_published(987654)
        self.assertEqual(core.last_goal_seq, 987654)
        core.on_goal_context(T0, json.dumps({"goal_source_stamp_ns": str(g.issue_stamp_ns),
                                             "goal_source_seq": 987654, "goal_key": "key-A"}))
        self.assertEqual(core.state, pf.BRIDGE_OWNED_ACTIVE)
        self.assertEqual(core.active_issue_stamp_ns, g.issue_stamp_ns)
        self.assertEqual(core.active_goal_key, "key-A")
        self.assertIsNone(core.pending_issue_stamp_ns)
        self.assertEqual(core.pop_outbound_stops(), [])

    def test_goal_context_stamp_matching_is_exact(self):
        core = make_core(T0)
        ok, g = issue_goal(core, T0)
        self.assertTrue(ok)
        # One nanosecond different is not ours: no fuzzy match allowed.
        core.on_goal_context(T0 + 1, json.dumps({"goal_source_stamp_ns": str(g.issue_stamp_ns - 1),
                                                 "goal_key": "wrong"}))
        self.assertEqual(core.state, pf.BRIDGE_YIELDED)
        self.assertTrue(core.foreign_owner_detected)
        self.assertEqual(core.pop_outbound_stops(), [])

    def test_pending_ack_refuses_new_shadow(self):
        core = make_core(T0)
        ok, g = issue_goal(core, T0)
        self.assertTrue(ok)
        before = core.pending_issue_stamp_ns
        ok2 = core.on_goal_shadow(T0, shadow(T0, x=2.0, y=0.5,
                                            stamp_ns=T0 - 10_000_000))
        self.assertFalse(ok2)
        self.assertEqual(core.state, pf.BRIDGE_PENDING_ACK)
        self.assertEqual(core.pending_issue_stamp_ns, before)
        self.assertEqual(core.pop_outbound_goals(), [])
        self.assertGreater(core.rejected_shadow_count, 0)

    def test_previous_active_issue_late_context_and_old_completion_do_not_clear_new_pending(self):
        core = make_core(T0)
        ok1, g1 = issue_goal(core, T0)
        self.assertTrue(ok1)
        ack_goal(core, T0 + 10_000_000, g1.issue_stamp_ns, key="key-1")
        self.assertEqual(core.state, pf.BRIDGE_OWNED_ACTIVE)
        t = T0 + 1_000_000_000
        core.on_person_status(t, json.dumps(pstatus(2)))
        core.on_controller_status(t, json.dumps(ctrl_status()))
        core.on_execution_status(t, json.dumps(exec_status(
            source=str(g1.issue_stamp_ns), active=True, have_target=True,
            fsm="EXEC_TRAJ", key="key-1", pose=(0.0, 0.0, 0.0))))
        ok2, g2 = issue_goal(core, t, x=2.0, y=0.5, stamp_ns=t - 50_000_000)
        self.assertTrue(ok2, core.last_reject_reason)
        self.assertEqual(core.state, pf.BRIDGE_PENDING_ACK)
        self.assertEqual(core.pending_issue_stamp_ns, g2.issue_stamp_ns)
        self.assertEqual(core.previous_active_issue_stamp_ns, g1.issue_stamp_ns)
        # Late old-goal context: must be ignored, not treated as external.
        core.on_goal_context(t + 1, json.dumps({"goal_source_stamp_ns": str(g1.issue_stamp_ns),
                                                 "goal_key": "old-key"}))
        self.assertEqual(core.state, pf.BRIDGE_PENDING_ACK)
        self.assertFalse(core.foreign_owner_detected)
        # Late old-goal terminal execution status: must not clear new pending.
        core.on_execution_status(t + 2, json.dumps(exec_status(
            source=str(g1.issue_stamp_ns), active=False, have_target=False,
            fsm="WAIT_TARGET", wait="COMPLETED", term="COMPLETED", key="key-1")))
        self.assertEqual(core.state, pf.BRIDGE_PENDING_ACK)
        self.assertEqual(core.pending_issue_stamp_ns, g2.issue_stamp_ns)
        # New exact context acknowledges the new issue.
        core.on_goal_context(t + 3, json.dumps({"goal_source_stamp_ns": str(g2.issue_stamp_ns),
                                                 "goal_key": "key-2"}))
        self.assertEqual(core.state, pf.BRIDGE_OWNED_ACTIVE)
        self.assertEqual(core.active_issue_stamp_ns, g2.issue_stamp_ns)
        self.assertEqual(core.active_goal_key, "key-2")
        # Even after ack, a late old own context is ignored.
        core.on_goal_context(t + 4, json.dumps({"goal_source_stamp_ns": str(g1.issue_stamp_ns),
                                                 "goal_key": "old-key"}))
        self.assertEqual(core.state, pf.BRIDGE_OWNED_ACTIVE)
        self.assertEqual(core.active_issue_stamp_ns, g2.issue_stamp_ns)

    def test_external_goal_context_zero_stop_pending_and_owned(self):
        for already_owned in (False, True):
            with self.subTest(already_owned=already_owned):
                core = make_core(T0)
                ok, g = issue_goal(core, T0)
                self.assertTrue(ok)
                if already_owned:
                    ack_goal(core, T0 + 1, g.issue_stamp_ns)
                core.on_goal_context(T0 + 2, json.dumps({
                    "goal_source_stamp_ns": str(g.issue_stamp_ns + 999),
                    "goal_key": "foreign-key"}))
                self.assertEqual(core.state, pf.BRIDGE_YIELDED)
                self.assertTrue(core.foreign_owner_detected)
                self.assertEqual(core.pop_outbound_stops(), [])
                # A later FOLLOWING shadow can never revive it.
                self.assertFalse(core.on_goal_shadow(T0 + 3, shadow(
                    T0 + 3, x=2.0, y=0.5, stamp_ns=T0 + 2)))
                self.assertEqual(core.pop_outbound_goals(), [])

    def test_internal_zero_goal_context_yields(self):
        core = make_core(T0)
        ok, g = issue_goal(core, T0)
        self.assertTrue(ok)
        ack_goal(core, T0 + 1, g.issue_stamp_ns)
        core.on_goal_context(T0 + 2, json.dumps({"goal_source_stamp_ns": "0",
                                                 "goal_key": "internal-task"}))
        self.assertEqual(core.state, pf.BRIDGE_YIELDED)
        self.assertEqual(core.pop_outbound_stops(), [])

    def test_external_active_at_start_yields_without_goal_or_stop(self):
        core = make_core(T0)
        core.on_execution_status(T0, json.dumps(exec_status(
            source="123456789", active=True, have_target=True, fsm="EXEC_TRAJ",
            key="foreign", pose=(0.0, 0.0, 0.0))))
        self.assertEqual(core.state, pf.BRIDGE_YIELDED)
        self.assertTrue(core.foreign_owner_detected)
        self.assertEqual(core.pop_outbound_goals(), [])
        self.assertEqual(core.pop_outbound_stops(), [])
        self.assertFalse(core.on_goal_shadow(T0, shadow(T0)))
        self.assertEqual(core.pop_outbound_goals(), [])

    def test_init_is_not_foreign_and_waits_for_wait_target(self):
        core = make_core(T0)
        core.on_execution_status(T0, json.dumps(exec_status(
            source="0", active=False, have_target=False, fsm="INIT")))
        self.assertEqual(core.state, pf.BRIDGE_IDLE)
        self.assertFalse(core.foreign_owner_detected)
        self.assertFalse(core.on_goal_shadow(T0, shadow(T0)))
        self.assertEqual(core.pop_outbound_goals(), [])
        core.on_execution_status(T0 + 1, json.dumps(exec_status()))
        ok, g = issue_goal(core, T0 + 2, stamp_ns=T0 - 20_000_000)
        self.assertTrue(ok, core.last_reject_reason)

    def test_completion_lives_in_wait_reason_not_fsm_state(self):
        core = make_core(T0)
        ok, g = issue_goal(core, T0)
        ack_goal(core, T0 + 1, g.issue_stamp_ns)
        # A fake fsm_state value must NOT be treated as completion.
        core.on_execution_status(T0 + 2, json.dumps(exec_status(
            source=str(g.issue_stamp_ns), active=False, have_target=False,
            fsm="COMPLETED", wait="NONE", term="NONE", key="goal-key")))
        self.assertEqual(core.state, pf.BRIDGE_OWNED_ACTIVE)
        # Real fields complete the goal.
        core.on_execution_status(T0 + 3, json.dumps(exec_status(
            source=str(g.issue_stamp_ns), active=False, have_target=False,
            fsm="WAIT_TARGET", wait="COMPLETED", term="COMPLETED", key="goal-key")))
        self.assertEqual(core.state, pf.BRIDGE_IDLE)
        self.assertEqual(core.active_issue_stamp_ns, None)

    def test_external_stopped_and_superseded_in_exec_status_yield(self):
        for wait in ("STOPPED", "SUPERSEDED"):
            with self.subTest(wait=wait):
                core, g = make_owned()
                core.on_execution_status(T0 + 10, json.dumps(exec_status(
                    source=str(g.issue_stamp_ns), active=False, have_target=False,
                    fsm="WAIT_TARGET", wait=wait, term=wait, key="goal-key")))
                self.assertIn(core.state, (pf.BRIDGE_YIELDED, pf.BRIDGE_YIELDED_EXTERNAL_STOP))
                self.assertEqual(core.pop_outbound_stops(), [])


class StopGuardTests(unittest.TestCase):
    def test_cancel_states_all_trigger_stop_when_owned(self):
        for cancel_state in ("CANCEL_MANUAL", "CANCEL_TOO_CLOSE", "CANCEL_LOST",
                             "CANCEL_AMBIGUOUS", "CANCEL_FAR", "CANCEL_STALE",
                             "CANCEL_BLOCKED"):
            with self.subTest(cancel_state=cancel_state):
                core, g = make_owned()
                core.on_person_status(T0 + 10, json.dumps(pstatus(
                    2, state=cancel_state, reason=cancel_state)))
                self.assertEqual(core.state, pf.BRIDGE_STOPPING)
                stops = core.pop_outbound_stops()
                self.assertEqual(len(stops), 1)
                self.assertEqual(stops[0].stamp_ns, T0 + 10)
                self.assertGreater(core.stop_sent_count, 0)
                self.assertIsNotNone(core.last_stop_stamp_ns)

    def test_disarm_idle_leaving_following_stops(self):
        core, g = make_owned()
        core.on_person_status(T0 + 1, json.dumps(pstatus(2, state="IDLE", reason="DISARMED")))
        self.assertEqual(core.state, pf.BRIDGE_STOPPING)
        self.assertEqual(len(core.pop_outbound_stops()), 1)

    def test_hold_no_stop_allowlist_and_distance_hold_edge(self):
        for reason in ("WAITING_FOR_ODOM", "ODOM_BRACKET_INVALID", "LOST_PENDING"):
            with self.subTest(reason=reason):
                core, g = make_owned()
                core.on_person_status(T0 + 1, json.dumps(pstatus(
                    2, state="HOLD", reason=reason)))
                self.assertEqual(core.state, pf.BRIDGE_OWNED_ACTIVE)
                self.assertEqual(core.pop_outbound_stops(), [])
                core.on_person_status(T0 + 2, json.dumps(pstatus(
                    3, state="CANCEL_LOST", reason="CANCEL_LOST")))
                self.assertEqual(core.state, pf.BRIDGE_STOPPING)
                self.assertEqual(len(core.pop_outbound_stops()), 1)
        core, g = make_owned()
        core.on_person_status(T0 + 1, json.dumps(pstatus(
            2, state="HOLD", reason="DISTANCE_HOLD")))
        self.assertEqual(core.state, pf.BRIDGE_STOPPING)
        self.assertEqual(len(core.pop_outbound_stops()), 1)
        # Repeating the same HOLD frame (same state_seq) must not spam stops.
        core.on_person_status(T0 + 2, json.dumps(pstatus(
            2, state="HOLD", reason="DISTANCE_HOLD")))
        core.tick(T0 + 10)
        # only the normal retry within cooldown may be seen; distinguish by reason
        for s in core.pop_outbound_stops():
            self.assertEqual(s.reason, "DISTANCE_HOLD")

    def test_unknown_hold_reason_fails_closed(self):
        core, g = make_owned()
        core.on_person_status(T0 + 1, json.dumps(pstatus(
            2, state="HOLD", reason="FUTURE_UNKNOWN_REASON")))
        self.assertEqual(core.state, pf.BRIDGE_STOPPING)
        self.assertEqual(len(core.pop_outbound_stops()), 1)

    def test_pending_ack_cancel_and_timeout(self):
        core = make_core(T0)
        ok, g = issue_goal(core, T0)
        self.assertTrue(ok)
        core.on_person_status(T0 + 10, json.dumps(pstatus(2, state="CANCEL_MANUAL",
                                                            reason="CANCEL_MANUAL")))
        self.assertEqual(core.state, pf.BRIDGE_STOPPING)
        self.assertEqual(len(core.pop_outbound_stops()), 1)

        core = make_core(T0)
        ok, g = issue_goal(core, T0)
        self.assertTrue(ok)
        # Keep person/navigation streams alive while the ack never arrives.
        for t in (T0 + 400_000_000, T0 + 800_000_000, T0 + 1_000_000_000):
            core.on_person_status(t, json.dumps(pstatus(1)))
            core.on_controller_status(t, json.dumps(ctrl_status()))
            core.on_execution_status(t, json.dumps(exec_status()))
        core.tick(T0 + 1_001_000_000)
        self.assertEqual(core.state, pf.BRIDGE_STOPPING)
        stops = core.pop_outbound_stops()
        self.assertTrue(stops)
        self.assertIn("PENDING_ACK_TIMEOUT", stops[0].reason)

    def test_pending_ack_external_goal_context_yields_zero_stop(self):
        core = make_core(T0)
        ok, g = issue_goal(core, T0)
        self.assertTrue(ok)
        core.pop_outbound_goals()
        core.on_goal_context(T0 + 10, json.dumps({"goal_source_stamp_ns": str(g.issue_stamp_ns + 1),
                                                  "goal_key": "other"}))
        self.assertEqual(core.state, pf.BRIDGE_YIELDED)
        self.assertEqual(core.pop_outbound_stops(), [])

    def test_external_stop_latches_and_blocks_future_following_shadow(self):
        core, g = make_owned()
        core.on_external_stop(T0 + 10, 123456789)
        self.assertEqual(core.state, pf.BRIDGE_YIELDED_EXTERNAL_STOP)
        self.assertEqual(core.pop_outbound_stops(), [])
        # new FOLLOWING + fresh shadow must not auto-send after external stop
        core.on_person_status(T0 + 1_100_000_000, json.dumps(pstatus(2)))
        core.on_controller_status(T0 + 1_100_000_000, json.dumps(ctrl_status()))
        core.on_execution_status(T0 + 1_100_000_000, json.dumps(exec_status()))
        ok = core.on_goal_shadow(T0 + 1_100_000_000, shadow(T0 + 1_100_000_000))
        self.assertFalse(ok)
        self.assertEqual(core.pop_outbound_goals(), [])
        self.assertEqual(core.state, pf.BRIDGE_YIELDED_EXTERNAL_STOP)

    def test_own_task_stop_echo_is_ignored(self):
        core, g = make_owned()
        core.on_person_status(T0 + 10, json.dumps(pstatus(2, state="CANCEL_MANUAL",
                                                          reason="CANCEL_MANUAL")))
        stops = core.pop_outbound_stops()
        self.assertEqual(len(stops), 1)
        core.on_external_stop(T0 + 20, stops[0].stamp_ns)
        self.assertEqual(core.state, pf.BRIDGE_STOPPING)

    def test_stop_retry_cooldown_and_fresh_monotonic_issue_stamp(self):
        core, g1 = make_owned()
        old_issue = g1.issue_stamp_ns
        core.on_person_status(T0 + 10, json.dumps(pstatus(2, state="CANCEL_MANUAL",
                                                          reason="CANCEL_MANUAL")))
        stops = core.pop_outbound_stops()
        self.assertEqual(len(stops), 1)
        stop_stamp = stops[0].stamp_ns
        self.assertEqual(core.state, pf.BRIDGE_STOPPING)
        core.tick(T0 + 60_000_000)  # retry after 50 ms, still within 100 ms cooldown
        retries = core.pop_outbound_stops()
        self.assertEqual(len(retries), 1)
        self.assertGreater(retries[0].stamp_ns, stop_stamp)
        # stop acknowledgement terminal clears retry; cooldown still applies
        core.on_execution_status(T0 + 70_000_000, json.dumps(exec_status(
            source=str(old_issue), active=False, have_target=False, fsm="WAIT_TARGET",
            wait="STOPPED", term="STOPPED")))
        self.assertTrue(core.stop_acknowledged)
        core.tick(T0 + 80_000_000)
        self.assertEqual(core.pop_outbound_stops(), [])
        self.assertEqual(core.state, pf.BRIDGE_STOPPING)
        core.tick(T0 + 110_000_000)
        self.assertEqual(core.state, pf.BRIDGE_IDLE)
        t = T0 + 200_000_000
        core.on_person_status(t, json.dumps(pstatus(3)))
        core.on_controller_status(t, json.dumps(ctrl_status()))
        core.on_execution_status(t, json.dumps(exec_status()))
        ok, g2 = issue_goal(core, t, x=2.0, y=0.5)
        self.assertTrue(ok, core.last_reject_reason)
        self.assertGreater(g2.issue_stamp_ns, old_issue)
        self.assertGreater(g2.issue_stamp_ns, retries[0].stamp_ns)

    def test_status_stale_timer_and_nav_status_stale_timer(self):
        core, g = make_owned()
        core.tick(T0 + 251_000_000)  # no fresh person status -> >250 ms
        self.assertEqual(core.state, pf.BRIDGE_STOPPING)
        self.assertEqual(len(core.pop_outbound_stops()), 1)
        self.assertIn("STATUS_STALE", core.state_reason)

        core, g = make_owned()
        t = T0 + 1_001_000_000
        core.on_person_status(t, json.dumps(pstatus(2)))  # person status alive only
        core.tick(t)  # exec/controller streams are >1 s old
        self.assertEqual(core.state, pf.BRIDGE_STOPPING)
        self.assertEqual(len(core.pop_outbound_stops()), 1)
        self.assertIn("NAV_STATUS_STALE", core.state_reason)

    def test_overspeed_and_speed_guard_drift_latch_fault_and_stop(self):
        core, g = make_owned()
        core.on_cmd_vel(T0 + 10, 0.36, 0.0)
        self.assertEqual(core.state, pf.FAULT_OVERSPEED)
        self.assertEqual(core.last_cmd_vel_mps, 0.36)
        self.assertEqual(len(core.pop_outbound_stops()), 1)

        core, g = make_owned()
        core.on_cmd_vel(T0 + 10, 0.34, 0.0)  # below 0.35: no fault
        self.assertEqual(core.state, pf.BRIDGE_OWNED_ACTIVE)
        core.apply_speed_guard(T0 + 20, False, "SPEED_PARAM_OVER_LIMIT:max_vx", SPEED_PARAMS)
        self.assertEqual(core.state, pf.FAULT_SPEED_CAP_MISMATCH)
        self.assertEqual(len(core.pop_outbound_stops()), 1)

    def test_shutdown_stops_only_with_claim(self):
        core, g = make_owned()
        core.on_shutdown(T0 + 1)
        self.assertEqual(core.state, pf.BRIDGE_STOPPING)
        self.assertEqual(len(core.pop_outbound_stops()), 1)
        idle = make_core(T0)
        idle.on_shutdown(T0 + 1)
        self.assertEqual(idle.state, pf.BRIDGE_IDLE)
        self.assertEqual(idle.pop_outbound_stops(), [])


class ShadowGuardTests(unittest.TestCase):
    def test_short_path_pose_freshness_and_dynamic_margin(self):
        core = make_core(T0)
        # too close to the current pose -> no issue
        ok, g = issue_goal(core, T0, x=0.5, y=0.0)
        self.assertFalse(ok)
        self.assertEqual(core.last_reject_reason, "SHORT_PATH_TOO_CLOSE")
        self.assertEqual(core.pop_outbound_goals(), [])
        # The rejected shadow's stamp is consumed; a newer valid target can pass.
        ok, g = issue_goal(core, T0, x=1.0, y=0.5, stamp_ns=T0 - 10_000_000)
        self.assertTrue(ok, core.last_reject_reason)
        # Too far > 5 m
        core2 = make_core(T0)
        ok, _ = issue_goal(core2, T0, x=6.0, y=0.0)
        self.assertFalse(ok)
        self.assertEqual(core2.last_reject_reason, "GOAL_TOO_FAR")
        # Pose older than 250 ms is fail-closed even though pose_valid True
        core3 = make_core(T0)
        core3.on_person_status(T0 + 300_000_000, json.dumps(pstatus(2)))
        ok = core3.on_goal_shadow(T0 + 300_000_000,
                                  shadow(T0 + 300_000_000, x=1.0, y=0.5,
                                         stamp_ns=T0 + 250_000_000))
        self.assertFalse(ok)
        # A stale pose alone is one of the two transient reasons: the goal is
        # staged (not immediately rejected) until its 250 ms source age runs
        # out; tick() then expires it with the original reason.
        self.assertIsNotNone(core3.pending_shadow)
        self.assertIsNone(core3.last_reject_reason)
        core3.tick(T0 + 500_000_001)
        self.assertEqual(core3.last_reject_reason, "SHORT_PATH_POSE_STALE")
        self.assertEqual(core3.rejected_shadow_count, 1)
        self.assertIsNone(core3.pending_shadow)
        # max_speed * pose_age is added to the 0.60 m guard
        core4 = make_core(T0)
        core4.on_person_status(T0 + 250_000_000, json.dumps(pstatus(2)))
        ok = core4.on_goal_shadow(T0 + 250_000_000,
                                  shadow(T0 + 250_000_000, x=0.63, y=0.0,
                                         stamp_ns=T0 + 230_000_000))
        self.assertFalse(ok)
        self.assertEqual(core4.last_reject_reason, "SHORT_PATH_TOO_CLOSE")

    def test_shadow_validation_frame_nan_quat_and_staleness(self):
        core = make_core(T0)
        bads = [
            shadow(T0, frame="odom"),
            shadow(T0, x=float("nan")),
            shadow(T0, yaw=0.1, qscale=1.2),
            shadow(T0, stamp_ns=T0 - 300_000_000),
        ]
        for s in bads:
            self.assertFalse(core.on_goal_shadow(T0, s))
        self.assertEqual(core.pop_outbound_goals(), [])
        self.assertGreater(core.rejected_shadow_count, 0)
        # The too-old stamp did not consume the slot; a fresh valid shadow can pass.
        ok, g = issue_goal(core, T0, x=1.0, y=0.5, stamp_ns=T0 - 10_000_000)
        self.assertTrue(ok, core.last_reject_reason)

    def test_idempotent_duplicate_target_and_new_yaw(self):
        core, g1 = make_owned(T0)
        core.pop_outbound_goals()
        t = T0 + 1_000_000_000
        core.on_person_status(t, json.dumps(pstatus(2)))
        core.on_controller_status(t, json.dumps(ctrl_status()))
        core.on_execution_status(t, json.dumps(exec_status(
            source=str(g1.issue_stamp_ns), active=True, have_target=True,
            fsm="EXEC_TRAJ", key="goal-key", pose=(0.0, 0.0, 0.0))))
        # same position/yaw but a newer shadow stamp -> idempotent duplicate
        ok = core.on_goal_shadow(t, shadow(t, x=1.0, y=0.5, yaw=0.0,
                                           stamp_ns=t - 50_000_000))
        self.assertFalse(ok)
        self.assertEqual(core.last_reject_reason, "GOAL_IDEMPOTENT_DUPLICATE")
        self.assertEqual(core.pop_outbound_goals(), [])
        # changed yaw > 0.05 rad with a newer stamp -> new goal
        ok, g2 = issue_goal(core, t, x=1.0, y=0.5, yaw=0.2,
                            stamp_ns=t - 40_000_000)
        self.assertTrue(ok, core.last_reject_reason)
        self.assertIsNotNone(g2)
        self.assertNotEqual(g2.issue_stamp_ns, g1.issue_stamp_ns)

    def test_duplicate_shadow_stamp_and_late_shadow_after_cancel_rejected(self):
        core = make_core(T0)
        ok, g = issue_goal(core, T0)
        self.assertTrue(ok)
        # Same source stamp again (newer target or not): strictly increasing
        # shadow stamp is mandatory, even before ownership-state checks.
        ok2 = core.on_goal_shadow(T0, shadow(T0, x=2.0, y=0.5,
                                            stamp_ns=T0 - 50_000_000))
        self.assertFalse(ok2)
        self.assertEqual(core.last_reject_reason, "SHADOW_STAMP_NOT_INCREASING")

        core2, g2 = make_owned()
        core2.on_person_status(T0 + 10, json.dumps(pstatus(
            2, state="CANCEL_MANUAL", reason="CANCEL_MANUAL")))
        self.assertEqual(core2.state, pf.BRIDGE_STOPPING)
        core2.pop_outbound_stops()
        # A newer shadow arriving after the cancel edge (cross-topic disorder)
        # is rejected while STOPPING and cannot re-issue the old goal.
        ok3 = core2.on_goal_shadow(T0 + 20_000_000, shadow(
            T0 + 20_000_000, x=2.0, y=0.5, stamp_ns=T0 + 10_000_000))
        self.assertFalse(ok3)
        self.assertEqual(core2.state, pf.BRIDGE_STOPPING)
        self.assertEqual(core2.pop_outbound_goals(), [])
        self.assertIn("BRIDGE_STATE", core2.last_reject_reason)


class PendingShadowTests(unittest.TestCase):
    def _staged(self):
        """Stage one shadow while the last cached status is still ARMED."""
        core = make_core(T0)
        core.on_person_status(T0, json.dumps(pstatus(
            2, state="ARMED", reason="WAITING_FOR_ENROLLMENT", locked_id=None)))
        ok = core.on_goal_shadow(T0, shadow(T0, x=1.0, y=0.5, stamp_ns=T0))
        self.assertFalse(ok)
        self.assertIsNotNone(core.pending_shadow)
        self.assertEqual(core.issued_goal_count, 0)
        self.assertEqual(core.pop_outbound_goals(), [])
        self.assertEqual(core.rejected_shadow_count, 0)
        return core

    def test_goal_shadow_before_following_status_issues_within_250ms(self):
        core = self._staged()
        self.assertEqual(core.rejected_shadow_count, 0)
        self.assertIsNone(core.last_reject_reason)
        self.assertEqual(core.pending_shadow_reason, "PERSON_STATUS_NOT_FOLLOWING")
        core.on_person_status(T0 + 100_000_000, json.dumps(pstatus(
            3, state="FOLLOWING", reason="FOLLOWING", locked_id=7)))
        self.assertEqual(core.state, pf.BRIDGE_PENDING_ACK)
        self.assertEqual(core.issued_goal_count, 1)
        self.assertIsNone(core.pending_shadow)
        goals = core.pop_outbound_goals()
        self.assertEqual(len(goals), 1)
        self.assertEqual(goals[0].x_m, 1.0)
        self.assertEqual(goals[0].y_m, 0.5)
        self.assertEqual(goals[0].issue_stamp_ns, T0 + 100_000_000)
        self.assertEqual(core.pending_issue_stamp_ns, goals[0].issue_stamp_ns)
        self.assertEqual(core.rejected_shadow_count, 0)

    def test_pending_shadow_expires_at_source_shadow_250ms_and_counts_rejected(self):
        core = self._staged()
        core.tick(T0 + 250_000_000)  # exactly at the source age boundary
        self.assertIsNotNone(core.pending_shadow)
        self.assertEqual(core.rejected_shadow_count, 0)
        core.tick(T0 + 250_000_001)
        self.assertIsNone(core.pending_shadow)
        self.assertEqual(core.rejected_shadow_count, 1)
        self.assertEqual(core.last_reject_reason, "PERSON_STATUS_NOT_FOLLOWING")
        self.assertEqual(core.issued_goal_count, 0)
        self.assertEqual(core.pop_outbound_goals(), [])
        # A later FOLLOWING status must not revive the expired target.
        core.on_person_status(T0 + 300_000_000, json.dumps(pstatus(
            3, state="FOLLOWING", reason="FOLLOWING", locked_id=7)))
        self.assertEqual(core.issued_goal_count, 0)
        self.assertIsNone(core.pending_shadow)
        self.assertEqual(core.pop_outbound_goals(), [])

    def test_fresh_pose_issues_pending_shadow_that_was_pose_stale(self):
        core = make_core(T0)
        t = T0 + 300_000_000
        core.on_person_status(t, json.dumps(pstatus(2)))
        ok = core.on_goal_shadow(t, shadow(
            t, x=1.0, y=0.5, stamp_ns=T0 + 250_000_000))
        self.assertFalse(ok)
        self.assertIsNotNone(core.pending_shadow)
        self.assertEqual(core.pending_shadow_reason, "SHORT_PATH_POSE_STALE")
        self.assertEqual(core.issued_goal_count, 0)
        self.assertEqual(core.pop_outbound_goals(), [])
        # Fresh execution_status (pose + controller streams) arrives within
        # the original 250 ms source-shadow lifetime.
        core.on_execution_status(t + 10_000_000, json.dumps(exec_status()))
        self.assertEqual(core.issued_goal_count, 1)
        self.assertEqual(core.pending_issue_stamp_ns, t + 10_000_000)
        self.assertIsNone(core.pending_shadow)
        goals = core.pop_outbound_goals()
        self.assertEqual(len(goals), 1)
        self.assertEqual(goals[0].x_m, 1.0)
        self.assertEqual(core.pop_outbound_stops(), [])

    def test_cancel_distance_hold_idle_armed_clear_without_revival(self):
        cases = {
            "CANCEL_LOST": pstatus(3, state="CANCEL_LOST", reason="CANCEL_LOST",
                                   locked_id=None),
            "DISTANCE_HOLD": pstatus(3, state="HOLD", reason="DISTANCE_HOLD",
                                     locked_id=None),
            "IDLE": pstatus(3, state="IDLE", reason="DISARMED", locked_id=None),
            "ARMED": pstatus(3, state="ARMED", reason="WAITING_FOR_ENROLLMENT",
                             locked_id=None),
        }
        for label, st in cases.items():
            with self.subTest(label=label):
                core = self._staged()
                core.on_person_status(T0 + 10_000_000, json.dumps(st))
                self.assertIsNone(core.pending_shadow)
                self.assertEqual(core.issued_goal_count, 0)
                # Subsequent FOLLOWING inside the old 250 ms window cannot
                # revive the cleared target.
                core.on_person_status(T0 + 20_000_000, json.dumps(pstatus(
                    4, state="FOLLOWING", reason="FOLLOWING", locked_id=7)))
                self.assertEqual(core.issued_goal_count, 0)
                self.assertIsNone(core.pending_shadow)
                self.assertEqual(core.pop_outbound_goals(), [])

    def test_external_goal_context_and_fault_clear_pending(self):
        core = self._staged()
        core.on_goal_context(T0 + 10_000_000, json.dumps({
            "goal_source_stamp_ns": str(T0 + 999_999),
            "goal_key": "foreign-goal"}))
        self.assertIsNone(core.pending_shadow)
        self.assertEqual(core.state, pf.BRIDGE_YIELDED)
        self.assertEqual(core.pop_outbound_goals(), [])
        self.assertEqual(core.pop_outbound_stops(), [])
        core.on_person_status(T0 + 20_000_000, json.dumps(pstatus(
            3, state="FOLLOWING", reason="FOLLOWING", locked_id=7)))
        self.assertEqual(core.issued_goal_count, 0)
        self.assertEqual(core.pop_outbound_goals(), [])

        core = self._staged()
        core.apply_speed_guard(T0 + 10_000_000, False, "SPEED_DRIFT", SPEED_PARAMS)
        self.assertIsNone(core.pending_shadow)
        self.assertEqual(core.state, pf.FAULT_SPEED_CAP_MISMATCH)
        self.assertEqual(core.pop_outbound_goals(), [])
        core.on_person_status(T0 + 20_000_000, json.dumps(pstatus(
            3, state="FOLLOWING", reason="FOLLOWING", locked_id=7)))
        self.assertEqual(core.issued_goal_count, 0)
        self.assertEqual(core.pop_outbound_goals(), [])

    def test_newer_shadow_overwrites_old_pending(self):
        core = self._staged()
        old_stamp = T0
        new_stamp = T0 + 50_000_000
        ok = core.on_goal_shadow(new_stamp, shadow(
            new_stamp, x=2.0, y=0.0, stamp_ns=new_stamp))
        self.assertFalse(ok)
        self.assertIsNotNone(core.pending_shadow)
        self.assertEqual(core.pending_shadow.stamp_ns, new_stamp)
        self.assertNotEqual(core.pending_shadow.stamp_ns, old_stamp)
        self.assertEqual(core.pending_shadow.x_m, 2.0)
        self.assertEqual(core.issued_goal_count, 0)
        core.on_person_status(T0 + 100_000_000, json.dumps(pstatus(
            3, state="FOLLOWING", reason="FOLLOWING", locked_id=7)))
        self.assertEqual(core.issued_goal_count, 1)
        goals = core.pop_outbound_goals()
        self.assertEqual(len(goals), 1)
        self.assertEqual(goals[0].x_m, 2.0)
        self.assertEqual(core.pending_shadow, None)

    def test_only_transient_failures_are_staged(self):
        core = make_core(T0)
        core.on_person_status(T0, json.dumps(pstatus(
            2, state="ARMED", reason="WAITING_FOR_ENROLLMENT", locked_id=None)))
        # Not-following is transient, but a simultaneous short-path failure is
        # a real static rejection: it must NOT be staged for a later retry.
        ok = core.on_goal_shadow(T0, shadow(T0, x=0.5, y=0.0, stamp_ns=T0))
        self.assertFalse(ok)
        self.assertIsNone(core.pending_shadow)
        self.assertEqual(core.rejected_shadow_count, 1)
        self.assertEqual(core.last_reject_reason, "PERSON_STATUS_NOT_FOLLOWING")
        self.assertEqual(core.issued_goal_count, 0)
        # A condition that was already fresh-pose-too-close with FOLLOWING is
        # rejected immediately as well (covered by the existing guard test).


class HandoffGraceTests(unittest.TestCase):
    """TASK-029.1: old own-goal telemetry during a new goal handover."""

    def _handoff(self):
        core = make_core(T0)
        ok1, g1 = issue_goal(core, T0, x=1.0, y=0.5)
        self.assertTrue(ok1)
        ack_goal(core, T0 + 10_000_000, g1.issue_stamp_ns, key="key-1")
        self.assertEqual(core.state, pf.BRIDGE_OWNED_ACTIVE)
        t = T0 + 1_000_000_000
        core.on_person_status(t, json.dumps(pstatus(2)))
        core.on_controller_status(t, json.dumps(ctrl_status()))
        core.on_execution_status(t, json.dumps(exec_status(
            source=str(g1.issue_stamp_ns), active=True, have_target=True,
            fsm="EXEC_TRAJ", key="key-1")))
        ok2, g2 = issue_goal(core, t, x=2.0, y=0.5, stamp_ns=t - 50_000_000)
        self.assertTrue(ok2, core.last_reject_reason)
        self.assertEqual(core.previous_active_issue_stamp_ns, g1.issue_stamp_ns)
        ack_t = t + 3
        core.on_goal_context(ack_t, json.dumps({
            "goal_source_stamp_ns": str(g2.issue_stamp_ns), "goal_key": "key-2"}))
        self.assertEqual(core.state, pf.BRIDGE_OWNED_ACTIVE)
        self.assertEqual(core.active_issue_stamp_ns, g2.issue_stamp_ns)
        self.assertEqual(core.previous_active_issue_stamp_ns, g1.issue_stamp_ns)
        self.assertEqual(core.handoff_ack_ns, ack_t)
        self.assertFalse(core.active_exec_seen)
        self.assertEqual(core.pop_outbound_stops(), [])
        return core, g1, g2, ack_t

    def test_old_own_active_within_grace_does_not_kill_new_goal(self):
        core, g1, g2, ack_t = self._handoff()
        for age_ns in (20_000_000, 500_000_000, 1_000_000_000):
            core.on_execution_status(ack_t + age_ns, json.dumps(exec_status(
                source=str(g1.issue_stamp_ns), active=True, have_target=True,
                fsm="EXEC_TRAJ", key="key-1")))
            self.assertEqual(core.state, pf.BRIDGE_OWNED_ACTIVE)
            self.assertEqual(core.active_issue_stamp_ns, g2.issue_stamp_ns)
            self.assertEqual(core.state_reason, "GOAL_CONTEXT_ACK")
            self.assertFalse(core.active_exec_seen)
            self.assertEqual(core.pop_outbound_stops(), [])
            self.assertEqual(core.stop_sent_count, 0)

    def test_old_own_active_after_grace_still_stops(self):
        core, g1, _g2, ack_t = self._handoff()
        core.on_execution_status(ack_t + 1_000_000_001, json.dumps(exec_status(
            source=str(g1.issue_stamp_ns), active=True, have_target=True,
            fsm="EXEC_TRAJ", key="key-1")))
        self.assertEqual(core.state, pf.BRIDGE_STOPPING)
        self.assertEqual(core.state_reason, "OWNERSHIP_AMBIGUOUS")
        self.assertTrue(core.pop_outbound_stops())

    def test_foreign_active_within_grace_still_yields_zero_stop(self):
        core, _g1, _g2, ack_t = self._handoff()
        core.on_execution_status(ack_t + 20_000_000, json.dumps(exec_status(
            source="999999999", active=True, have_target=True,
            fsm="EXEC_TRAJ", key="external-key")))
        self.assertEqual(core.state, pf.BRIDGE_YIELDED)
        self.assertTrue(core.foreign_owner_detected)
        self.assertEqual(core.pop_outbound_stops(), [])

    def test_old_own_active_after_new_active_seen_still_stops(self):
        core, g1, g2, ack_t = self._handoff()
        core.on_execution_status(ack_t + 5_000_000, json.dumps(exec_status(
            source=str(g2.issue_stamp_ns), active=True, have_target=True,
            fsm="EXEC_TRAJ", key="key-2")))
        self.assertTrue(core.active_exec_seen)
        self.assertIsNone(core.previous_active_issue_stamp_ns)
        core.on_execution_status(ack_t + 10_000_000, json.dumps(exec_status(
            source=str(g1.issue_stamp_ns), active=True, have_target=True,
            fsm="EXEC_TRAJ", key="key-1")))
        self.assertEqual(core.state, pf.BRIDGE_STOPPING)
        self.assertEqual(core.state_reason, "OWNERSHIP_AMBIGUOUS")
        self.assertTrue(core.pop_outbound_stops())

    def test_goal_too_close_hold_is_non_stopping_while_owned(self):
        for reason in ("GOAL_TOO_CLOSE_TO_ROBOT", "TARGET_BLOCKED"):
            with self.subTest(reason=reason):
                core, g = make_owned()
                core.on_person_status(T0 + 10_000_000, json.dumps(pstatus(
                    2, state="HOLD", reason=reason)))
                self.assertEqual(core.state, pf.BRIDGE_OWNED_ACTIVE)
                self.assertEqual(core.active_issue_stamp_ns, g.issue_stamp_ns)
                self.assertEqual(core.pop_outbound_stops(), [])


class ConcurrencyAndSmallTests(unittest.TestCase):
    def test_concurrent_callbacks_under_one_rlock(self):
        core, g = make_owned(T0)
        lock = threading.RLock()
        errors = []
        popped_goals = []
        popped_stops = []
        n_threads = 8
        barrier = threading.Barrier(n_threads)

        def worker(worker_id):
            try:
                barrier.wait(timeout=5)
                for j in range(80):
                    with lock:
                        mode = j % 6
                        if mode == 0:
                            core.tick(T0)
                        elif mode == 1:
                            core.on_person_status(T0, json.dumps(pstatus(1)))
                        elif mode == 2:
                            core.on_controller_status(T0, json.dumps(ctrl_status()))
                        elif mode == 3:
                            core.on_execution_status(T0, json.dumps(exec_status(
                                source=str(g.issue_stamp_ns), active=True, have_target=True,
                                fsm="EXEC_TRAJ", key="goal-key")))
                        elif mode == 4:
                            core.on_cmd_vel(T0, 0.1, 0.0)
                        else:
                            core.on_goal_context(T0, json.dumps({
                                "goal_source_stamp_ns": str(g.issue_stamp_ns),
                                "goal_key": "goal-key"}))
                        popped_goals.extend(core.pop_outbound_goals())
                        popped_stops.extend(core.pop_outbound_stops())
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,), daemon=True)
                   for i in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        self.assertEqual(errors, [])
        self.assertTrue(all(not t.is_alive() for t in threads))
        self.assertEqual(core.state, pf.BRIDGE_OWNED_ACTIVE)
        self.assertEqual([g.seq for g in popped_goals],
                         list(dict.fromkeys(g.seq for g in popped_goals)))
        self.assertEqual(len(popped_goals), 0)
        self.assertEqual(len(popped_stops), 0)
        self.assertEqual(core.active_issue_stamp_ns, g.issue_stamp_ns)

    def test_status_dict_has_required_bridge_fields(self):
        core, g = make_owned()
        s = core.status_dict(T0)
        for key in ("bridge_state", "state_reason", "stage2_live_enabled",
                    "confirm_real_motion", "lease_held", "speed_guard_ok",
                    "speed_params", "active_issue_stamp_ns", "active_goal_key",
                    "foreign_owner_detected", "issued_goal_count", "stop_sent_count",
                    "last_stop_stamp_ns", "last_cmd_vel_mps", "rejected_shadow_count",
                    "last_reject_reason"):
            self.assertIn(key, s)
        self.assertEqual(s["bridge_state"], pf.BRIDGE_OWNED_ACTIVE)
        self.assertEqual(s["issued_goal_count"], 1)
        self.assertEqual(s["stage2_live_enabled"], True)
        self.assertEqual(s["confirm_real_motion"], True)
        self.assertEqual(s["lease_held"], True)
        self.assertEqual(s["active_issue_stamp_ns"], g.issue_stamp_ns)


class FollowHotUpdateTests(unittest.TestCase):
    """TASK-031 Stage B: bridge hot-update channel (P0-4)."""

    def _make_hot_core(self, now=T0, *, enabled=True, connected=True, mono_box=None):
        if mono_box is None:
            mono_box = [1000.25]
        cfg = pf.Stage2BridgeConfig(follow_hot_update_enabled=enabled)
        cfg.validate()
        core = pf.Stage2BridgeCore(cfg, speed_params=SPEED_PARAMS,
                                   monotonic_fn=lambda: mono_box[0])
        core.set_transport_ready(True, True, connected)
        core.on_person_status(now, json.dumps(pstatus(1)))
        core.on_controller_status(now, json.dumps(ctrl_status()))
        core.on_execution_status(now, json.dumps(exec_status()))
        return core, mono_box

    def _ack_with_seq(self, core, now, issue_stamp, *, key="goal-key-1", seq=7,
                      pose=(0.0, 0.0, 0.0)):
        core.on_goal_context(now, json.dumps({
            "goal_source_stamp_ns": str(issue_stamp),
            "goal_key": key,
            "goal_source_seq": seq,
        }))
        core.on_controller_status(now, json.dumps(ctrl_status()))
        core.on_execution_status(now, json.dumps(exec_status(
            source=str(issue_stamp), active=True, have_target=True,
            fsm="EXEC_TRAJ", key=key, seq=seq, pose=pose)))

    def test_default_disabled_never_emits_hot_update_and_ast_guarded(self):
        cfg = pf.Stage2BridgeConfig()
        self.assertFalse(cfg.follow_hot_update_enabled)
        core, _ = self._make_hot_core(T0, enabled=False, connected=True)
        ok1, g1 = issue_goal(core, T0, x=1.5, y=0.0)
        self.assertTrue(ok1)
        self._ack_with_seq(core, T0 + 10_000_000, g1.issue_stamp_ns, key="k1", seq=3)
        t2 = T0 + 1_000_000_000
        core.on_person_status(t2, json.dumps(pstatus(2)))
        core.on_controller_status(t2, json.dumps(ctrl_status()))
        core.on_execution_status(t2, json.dumps(exec_status(
            source=str(g1.issue_stamp_ns), active=True, have_target=True,
            fsm="EXEC_TRAJ", key="k1", seq=3, pose=(0.0, 0.0, 0.0))))
        ok2, g2 = issue_goal(core, t2, x=2.5, y=0.0, stamp_ns=t2 - 40_000_000)
        self.assertTrue(ok2)
        self.assertIsNotNone(g2)
        self.assertEqual(core.pop_outbound_hot_updates(), [])
        self.assertEqual(core.issued_hot_update_count, 0)
        # Verify hot_update_pub is only constructed under follow_hot_update_enabled guard.
        src = (TOOLS_DIR / "person_follow_stage2_bridge.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        hot_pubs = []
        for node in ast.walk(tree):
            if isinstance(node, ast.IfExp) and isinstance(node.body, ast.Call):
                for arg in node.body.args:
                    if isinstance(arg, ast.Constant) and arg.value == "/navigation/follow_target_update":
                        hot_pubs.append(node)
        self.assertEqual(len(hot_pubs), 1)
        self.assertIn("follow_hot_update_enabled", ast.dump(hot_pubs[0].test))

    def test_hot_update_single_goal_key_monotonic_and_poses(self):
        core, mono = self._make_hot_core(T0, enabled=True, connected=True)
        # Initial goal still enforces >= 0.60 m short-path guard.
        ok_short, g_short = issue_goal(core, T0, x=0.40, y=0.0, stamp_ns=T0 - 60_000_000)
        self.assertFalse(ok_short)
        self.assertIsNone(g_short)
        self.assertEqual(core.last_reject_reason, "SHORT_PATH_TOO_CLOSE")

        # Initial goal >= 0.60 m goes via /move_base_simple/goal.
        ok1, g1 = issue_goal(core, T0, x=1.5, y=0.0, stamp_ns=T0 - 50_000_000)
        self.assertTrue(ok1, core.last_reject_reason)
        self.assertIsNotNone(g1)
        self.assertEqual(core.pop_outbound_hot_updates(), [])
        self._ack_with_seq(core, T0 + 10_000_000, g1.issue_stamp_ns, key="k-live", seq=12,
                           pose=(0.2, 0.0, 0.0))
        self.assertEqual(core.active_goal_source_seq, 12)
        self.assertEqual(core.state, pf.BRIDGE_OWNED_ACTIVE)

        # Follow-up shadow uses hot-update channel (allows >= 0.25 m short goal).
        t2 = T0 + 100_000_000
        mono[0] = 2345.678
        st2 = pstatus(2)
        st2["trail_to_target_xy"] = [[0.4, 0.05], [0.55, 0.10], [0.65, 0.15]]
        core.on_person_status(t2, json.dumps(st2))
        core.on_controller_status(t2, json.dumps(ctrl_status()))
        core.on_execution_status(t2, json.dumps(exec_status(
            source=str(g1.issue_stamp_ns), active=True, have_target=True,
            fsm="EXEC_TRAJ", key="k-live", seq=12, pose=(0.2, 0.0, 0.0))))
        ok2 = core.on_goal_shadow(t2, shadow(t2, x=0.65, y=0.15, yaw=0.3,
                                             stamp_ns=t2 - 20_000_000))
        self.assertTrue(ok2, core.last_reject_reason)
        self.assertEqual(core.pop_outbound_goals(), [])
        updates = core.pop_outbound_hot_updates()
        self.assertEqual(len(updates), 1)
        u1 = updates[0]
        self.assertEqual(core.state, pf.BRIDGE_OWNED_ACTIVE)
        self.assertEqual(core.active_goal_key, "k-live")
        self.assertEqual(core.active_issue_stamp_ns, g1.issue_stamp_ns)
        self.assertEqual(u1.goal_key, "k-live")
        self.assertEqual(u1.goal_source_stamp_ns, g1.issue_stamp_ns)
        self.assertEqual(u1.goal_source_seq, 12)
        self.assertEqual(u1.update_seq, 1)
        self.assertAlmostEqual(u1.source_monotonic_s, 2345.678, places=6)
        self.assertEqual(u1.poses[0], (0.2, 0.0))
        self.assertEqual(u1.poses[-1], (0.65, 0.15))
        payload = json.loads(u1.to_json())
        self.assertEqual(payload["update_seq"], 1)
        self.assertEqual(payload["goal_source_seq"], 12)
        self.assertEqual(payload["goal_source_stamp_ns"], str(g1.issue_stamp_ns))
        self.assertIsInstance(payload["goal_source_stamp_ns"], str)

        # Second hot update increments update_seq and caps oversized trail <= 200.
        t3 = t2 + 100_000_000
        mono[0] = 2345.778
        st3 = pstatus(3)
        st3["trail_to_target_xy"] = [[0.2 + 0.06 * i, 0.0] for i in range(1, 260)]
        core.on_person_status(t3, json.dumps(st3))
        core.on_execution_status(t3, json.dumps(exec_status(
            source=str(g1.issue_stamp_ns), active=True, have_target=True,
            fsm="EXEC_TRAJ", key="k-live", seq=12, pose=(0.2, 0.0, 0.0))))
        ok3 = core.on_goal_shadow(t3, shadow(t3, x=2.2, y=0.4, yaw=0.2,
                                             stamp_ns=t3 - 20_000_000))
        self.assertTrue(ok3, core.last_reject_reason)
        u2 = core.pop_outbound_hot_updates()[0]
        self.assertEqual(u2.update_seq, 2)
        self.assertLessEqual(len(u2.poses), 200)
        self.assertEqual(u2.poses[0], (0.2, 0.0))
        self.assertEqual(u2.poses[-1], (2.2, 0.4))
        self.assertEqual(core.issued_goal_count, 1)
        self.assertEqual(core.issued_hot_update_count, 2)
        sd = core.status_dict(t3)
        self.assertTrue(sd["follow_hot_update_enabled"])
        self.assertTrue(sd["hot_update_connected"])
        self.assertEqual(sd["follow_update_seq"], 2)
        self.assertEqual(sd["issued_hot_update_count"], 2)

        # Still rejects hot update closer than hot_update_min_goal_distance_m (0.25 m).
        t4 = t3 + 100_000_000
        ok4 = core.on_goal_shadow(t4, shadow(t4, x=0.35, y=0.0, yaw=0.0,
                                             stamp_ns=t4 - 20_000_000))
        self.assertFalse(ok4)
        self.assertEqual(core.last_reject_reason, "SHORT_PATH_TOO_CLOSE")

    def test_disconnected_hot_update_falls_back_to_goal_and_reset_on_stop_or_complete(self):
        core, _ = self._make_hot_core(T0, enabled=True, connected=False)
        ok1, g1 = issue_goal(core, T0, x=1.5, y=0.0)
        self.assertTrue(ok1)
        self._ack_with_seq(core, T0 + 10_000_000, g1.issue_stamp_ns, key="k-fb", seq=5)
        t2 = T0 + 100_000_000
        core.on_person_status(t2, json.dumps(pstatus(2)))
        core.on_execution_status(t2, json.dumps(exec_status(
            source=str(g1.issue_stamp_ns), active=True, have_target=True,
            fsm="EXEC_TRAJ", key="k-fb", seq=5)))
        # Disconnected: cannot use 0.25 m hot-update path, falls back to /move_base_simple/goal.
        ok2, g2 = issue_goal(core, t2, x=2.0, y=0.0, stamp_ns=t2 - 20_000_000)
        self.assertTrue(ok2)
        self.assertIsNotNone(g2)
        self.assertEqual(core.pop_outbound_hot_updates(), [])

        # External /task/stop resets follow_update_seq & active_goal_source_seq and latches yield.
        core2, _ = self._make_hot_core(T0, enabled=True, connected=True)
        ok, g = issue_goal(core2, T0, x=1.5, y=0.0)
        self.assertTrue(ok)
        self._ack_with_seq(core2, T0 + 10_000_000, g.issue_stamp_ns, key="k-stop", seq=9)
        t_u = T0 + 80_000_000
        core2.on_person_status(t_u, json.dumps(pstatus(2)))
        core2.on_execution_status(t_u, json.dumps(exec_status(
            source=str(g.issue_stamp_ns), active=True, have_target=True,
            fsm="EXEC_TRAJ", key="k-stop", seq=9)))
        self.assertTrue(core2.on_goal_shadow(t_u, shadow(t_u, x=2.2, y=0.0, stamp_ns=t_u - 10_000_000)))
        self.assertEqual(core2.follow_update_seq, 1)
        core2.pop_outbound_hot_updates()
        core2.on_external_stop(t_u + 10_000_000, t_u + 5_000_000)
        self.assertEqual(core2.state, pf.BRIDGE_YIELDED_EXTERNAL_STOP)
        self.assertEqual(core2.follow_update_seq, 0)
        self.assertIsNone(core2.active_goal_source_seq)
        self.assertFalse(core2.on_goal_shadow(t_u + 20_000_000,
                                              shadow(t_u + 20_000_000, x=2.6, y=0.0,
                                                     stamp_ns=t_u + 15_000_000)))
        self.assertEqual(core2.pop_outbound_hot_updates(), [])

        # GOAL_COMPLETED also clears follow_update_seq and active_goal_source_seq.
        core3, _ = self._make_hot_core(T0, enabled=True, connected=True)
        ok, g3 = issue_goal(core3, T0, x=1.5, y=0.0)
        self.assertTrue(ok)
        self._ack_with_seq(core3, T0 + 10_000_000, g3.issue_stamp_ns, key="k-done", seq=4)
        t_c = T0 + 80_000_000
        core3.on_person_status(t_c, json.dumps(pstatus(2)))
        core3.on_execution_status(t_c, json.dumps(exec_status(
            source=str(g3.issue_stamp_ns), active=True, have_target=True,
            fsm="EXEC_TRAJ", key="k-done", seq=4)))
        self.assertTrue(core3.on_goal_shadow(t_c, shadow(t_c, x=2.0, y=0.0, stamp_ns=t_c - 10_000_000)))
        self.assertEqual(core3.follow_update_seq, 1)
        core3.on_execution_status(t_c + 20_000_000, json.dumps(exec_status(
            source=str(g3.issue_stamp_ns), active=False, have_target=False,
            fsm="WAIT_TARGET", wait="COMPLETED", term="COMPLETED", key="k-done", seq=4)))
        self.assertEqual(core3.state, pf.BRIDGE_IDLE)
        self.assertEqual(core3.follow_update_seq, 0)
        self.assertIsNone(core3.active_goal_source_seq)

    def test_hot_update_rejected_when_not_exec_or_obstacle_wait_without_poisoning_target(self):
        core, _ = self._make_hot_core(T0, enabled=True, connected=True)
        ok1, g1 = issue_goal(core, T0, x=1.5, y=0.0)
        self.assertTrue(ok1)
        self._ack_with_seq(core, T0 + 10_000_000, g1.issue_stamp_ns, key="k-blk", seq=6,
                           pose=(0.0, 0.0, 0.0))
        prev_target = core.last_issued_target
        t = T0 + 80_000_000
        for idx, (fsm, obs_wait) in enumerate((
            ("GEN_NEW_TRAJ", False),
            ("WAIT_BLOCKED", False),
            ("EXEC_TRAJ", True),
        ), start=2):
            t_i = t + idx * 50_000_000
            core.on_person_status(t_i, json.dumps(pstatus(idx)))
            es = exec_status(
                source=str(g1.issue_stamp_ns), active=True, have_target=True,
                fsm=fsm, key="k-blk", seq=6, pose=(0.0, 0.0, 0.0))
            if obs_wait:
                es["obstacle_wait"] = True
            core.on_execution_status(t_i, json.dumps(es))
            ok = core.on_goal_shadow(t_i, shadow(t_i, x=2.2, y=0.3, yaw=0.1,
                                                 stamp_ns=t_i - 10_000_000))
            self.assertFalse(ok)
            self.assertEqual(core.last_reject_reason, "HOT_UPDATE_NAV_NOT_EXEC")
            self.assertEqual(core.pop_outbound_goals(), [])
            self.assertEqual(core.pop_outbound_hot_updates(), [])
            self.assertEqual(core.follow_update_seq, 0)
            self.assertEqual(core.last_issued_target, prev_target)

        # Once planner returns to EXEC_TRAJ with obstacle_wait=False, the exact
        # same target succeeds via hot-update (not dropped as idempotent dup).
        t_ok = t + 300_000_000
        core.on_person_status(t_ok, json.dumps(pstatus(10)))
        es_ok = exec_status(
            source=str(g1.issue_stamp_ns), active=True, have_target=True,
            fsm="EXEC_TRAJ", key="k-blk", seq=6, pose=(0.0, 0.0, 0.0))
        es_ok["obstacle_wait"] = False
        core.on_execution_status(t_ok, json.dumps(es_ok))
        ok_final = core.on_goal_shadow(t_ok, shadow(t_ok, x=2.2, y=0.3, yaw=0.1,
                                                    stamp_ns=t_ok - 10_000_000))
        self.assertTrue(ok_final, core.last_reject_reason)
        self.assertEqual(core.pop_outbound_goals(), [])
        ups = core.pop_outbound_hot_updates()
        self.assertEqual(len(ups), 1)
        self.assertEqual(ups[0].update_seq, 1)
        self.assertEqual(ups[0].target_x, 2.2)


class CornerCoastingBridgeTests(unittest.TestCase):
    """TASK-032 Stage C: bridge COASTING_CORNER gate & independent 2.6 s watchdog."""

    def _make_coast_owned(self, *, enabled=True, hot_enabled=True):
        mono = [500.0]
        cfg = pf.Stage2BridgeConfig(
            follow_hot_update_enabled=hot_enabled,
            corner_coasting_enabled=enabled,
            corner_coast_watchdog_s=2.6,
        )
        cfg.validate()
        core = pf.Stage2BridgeCore(cfg, speed_params=SPEED_PARAMS,
                                   monotonic_fn=lambda: mono[0])
        core.set_transport_ready(True, True, hot_enabled)
        core.on_person_status(T0, json.dumps(pstatus(1)))
        core.on_controller_status(T0, json.dumps(ctrl_status()))
        core.on_execution_status(T0, json.dumps(exec_status()))
        ok, g = issue_goal(core, T0, x=1.5, y=0.0)
        self.assertTrue(ok)
        core.on_goal_context(T0 + 10_000_000, json.dumps({
            "goal_source_stamp_ns": str(g.issue_stamp_ns),
            "goal_key": "k-coast",
            "goal_source_seq": 1,
        }))
        core.on_execution_status(T0 + 15_000_000, json.dumps(exec_status(
            source=str(g.issue_stamp_ns), active=True, have_target=True,
            fsm="EXEC_TRAJ", key="k-coast", seq=1)))
        return core, g, mono

    def test_default_disabled_stops_immediately_on_coasting_corner(self):
        core, _g, _mono = self._make_coast_owned(enabled=False)
        core.on_person_status(T0 + 50_000_000, json.dumps(pstatus(
            2, state="COASTING_CORNER", reason="CORNER_TRAIL_COASTING", locked_id=7)))
        self.assertEqual(core.state, pf.BRIDGE_STOPPING)
        self.assertTrue(core.pop_outbound_stops())

    def test_enabled_allows_hot_update_during_coast_and_independent_watchdog_stops_at_2_6s(self):
        core, g, mono = self._make_coast_owned(enabled=True, hot_enabled=True)
        t1 = T0 + 100_000_000
        mono[0] = 501.0
        core.on_person_status(t1, json.dumps(dict(
            pstatus(2, state="COASTING_CORNER", reason="CORNER_TRAIL_COASTING", locked_id=7),
            last_goal_source_stamp_s=(t1 + 40_000_000) / 1e9,
            trail_to_target_xy=[[0.0, 0.0], [2.0, 0.5]],
        )))
        self.assertEqual(core.state, pf.BRIDGE_OWNED_ACTIVE)
        self.assertEqual(core.pop_outbound_stops(), [])
        # Coast hot update accepted while within 2.6 s budget.
        core.on_execution_status(t1 + 50_000_000, json.dumps(exec_status(
            source=str(g.issue_stamp_ns), active=True, have_target=True,
            fsm="EXEC_TRAJ", key="k-coast", seq=1)))
        ok = core.on_goal_shadow(t1 + 50_000_000, shadow(
            t1 + 50_000_000, x=2.0, y=0.5, yaw=0.4, stamp_ns=t1 + 40_000_000))
        self.assertTrue(ok, core.last_reject_reason)
        self.assertEqual(len(core.pop_outbound_hot_updates()), 1)

        # Even if Stage 1 keeps sending fresh COASTING_CORNER statuses past 2.6 s,
        # bridge's independent monotonic watchdog MUST trigger /task/stop!
        mono[0] = 503.65  # 2.65 s > 2.6 s
        t2 = t1 + 150_000_000
        core.on_person_status(t2, json.dumps(pstatus(
            3, state="COASTING_CORNER", reason="CORNER_TRAIL_COASTING", locked_id=7)))
        self.assertEqual(core.state, pf.BRIDGE_STOPPING)
        self.assertEqual(core.state_reason, "CORNER_COAST_WATCHDOG_TIMEOUT")
        self.assertTrue(core.pop_outbound_stops())

    def test_idle_bridge_never_starts_new_goal_from_coasting_corner(self):
        cfg = pf.Stage2BridgeConfig(corner_coasting_enabled=True)
        core = make_core(T0, cfg=cfg)
        core.on_person_status(T0 + 20_000_000, json.dumps(pstatus(
            2, state="COASTING_CORNER", reason="CORNER_TRAIL_COASTING", locked_id=7)))
        ok, g = issue_goal(core, T0 + 30_000_000, x=1.5, y=0.0)
        self.assertFalse(ok)
        self.assertIsNone(g)
        self.assertIsNone(core.pending_shadow)
        self.assertEqual(core.last_reject_reason, "COASTING_CORNER_REQUIRES_OWNED_ACTIVE")
        # Even if FOLLOWING arrives 50 ms later with no new shadow, old shadow never revives!
        core.on_person_status(T0 + 80_000_000, json.dumps(pstatus(3, state="FOLLOWING")))
        self.assertEqual(core.issued_goal_count, 0)
        self.assertEqual(core.pop_outbound_goals(), [])

    def test_task032_1_bridge_p0_4_and_p1_1_counterexamples_closed(self):
        # P0-4: After 2.65 s deadline, receiving HOLD/LOST_PENDING or FOLLOWING MUST STOP!
        for next_state, next_reason in (("HOLD", "LOST_PENDING"), ("FOLLOWING", "FOLLOWING")):
            core, _g, mono = self._make_coast_owned(enabled=True, hot_enabled=True)
            t1 = T0 + 100_000_000
            mono[0] = 501.0
            core.on_person_status(t1, json.dumps(pstatus(
                2, state="COASTING_CORNER", reason="CORNER_TRAIL_COASTING", locked_id=7)))
            mono[0] = 503.65
            core.on_person_status(t1 + 100_000_000, json.dumps(pstatus(
                3, state=next_state, reason=next_reason, locked_id=7)))
            self.assertEqual(core.state, pf.BRIDGE_STOPPING)
            self.assertEqual(core.state_reason, "CORNER_COAST_WATCHDOG_TIMEOUT")
            self.assertTrue(core.pop_outbound_stops())

        # P1-1: Hot-update disconnect during COASTING_CORNER MUST NOT fall back to /move_base_simple/goal!
        core2, _g2, mono2 = self._make_coast_owned(enabled=True, hot_enabled=True)
        t2 = T0 + 100_000_000
        mono2[0] = 501.0
        core2.on_person_status(t2, json.dumps(pstatus(
            2, state="COASTING_CORNER", reason="CORNER_TRAIL_COASTING", locked_id=7)))
        core2.set_transport_ready(True, True, False)  # hot-update disconnected
        ok = core2.on_goal_shadow(t2 + 20_000_000, shadow(t2 + 20_000_000, x=2.0, y=0.5))
        self.assertFalse(ok)
        self.assertEqual(core2.last_reject_reason, "COAST_HOT_UPDATE_DISCONNECTED")
        self.assertEqual(core2.pop_outbound_goals(), [])
        self.assertEqual(core2.pop_outbound_hot_updates(), [])
        # Next COASTING_CORNER status while disconnected triggers immediate stop.
        core2.on_person_status(t2 + 40_000_000, json.dumps(pstatus(
            3, state="COASTING_CORNER", reason="CORNER_TRAIL_COASTING", locked_id=7)))
        self.assertEqual(core2.state, pf.BRIDGE_STOPPING)
        self.assertEqual(core2.state_reason, "COAST_HOT_UPDATE_DISCONNECTED")

        # P0-1: Entering COASTING_CORNER clears stale HOLD pending_shadow so no mixed poses!
        core3, g3, _m3 = self._make_coast_owned(enabled=True, hot_enabled=True)
        t3 = T0 + 30_000_000
        core3.on_person_status(t3, json.dumps(pstatus(2, state="HOLD", reason="LOST_PENDING")))
        core3.on_goal_shadow(t3 + 150_000_000, shadow(t3 + 150_000_000, x=1.85, y=0.7, stamp_ns=t3 - 5_000_000))
        self.assertIsNotNone(core3.pending_shadow)
        st_coast = dict(pstatus(3, state="COASTING_CORNER", reason="CORNER_TRAIL_COASTING"),
                        trail_to_target_xy=[[0.0, 0.0], [1.4, 0.0]])
        core3.on_person_status(t3 + 170_000_000, json.dumps(st_coast))
        self.assertIsNone(core3.pending_shadow)
        core3.on_execution_status(t3 + 190_000_000, json.dumps(exec_status(
            source=str(g3.issue_stamp_ns), active=True, have_target=True,
            fsm="EXEC_TRAJ", key="k-coast", seq=1)))
        self.assertEqual(core3.pop_outbound_hot_updates(), [])

        # P1-4: Weakened bridge watchdog > 2.6 s rejected.
        with self.assertRaises(ValueError):
            pf.Stage2BridgeConfig(corner_coast_watchdog_s=10.0).validate()

    def test_task032_2_ros1_order_corner_entry_and_watchdog_no_leak(self):
        # 1) Real ROS1 cross-topic ordering: forced entry goal_shadow arrives BEFORE
        #    COASTING_CORNER status (while bridge still caches HOLD/LOST_PENDING).
        #    Matching last_goal_source_stamp_s (<= 1 ms) MUST promote & emit 1 hot_update!
        core, g1, mono = self._make_coast_owned(enabled=True, hot_enabled=True)
        t1 = T0 + 40_000_000
        mono[0] = 600.0
        core.on_person_status(t1, json.dumps(pstatus(2, state="HOLD", reason="LOST_PENDING")))
        entry_stamp_ns = t1 + 10_000_000
        core.on_goal_shadow(
            t1 + 20_000_000,
            shadow(t1 + 20_000_000, x=1.35, y=0.20, yaw=0.25, stamp_ns=entry_stamp_ns),
        )
        self.assertIsNotNone(core.pending_shadow)
        self.assertEqual(core.pop_outbound_hot_updates(), [])
        st_coast_match = dict(
            pstatus(3, state="COASTING_CORNER", reason="CORNER_TRAIL_COASTING", locked_id=7),
            last_goal_source_stamp_s=entry_stamp_ns / 1e9,
            trail_to_target_xy=[[0.0, 0.0], [1.35, 0.20]],
        )
        core.on_person_status(t1 + 25_000_000, json.dumps(st_coast_match))
        self.assertIsNone(core.pending_shadow)
        self.assertEqual(core.state, pf.BRIDGE_OWNED_ACTIVE)
        hot = core.pop_outbound_hot_updates()
        self.assertEqual(len(hot), 1)
        self.assertAlmostEqual(hot[0].target_x, 1.35, places=6)
        self.assertEqual(core.pop_outbound_stops(), [])

        # Mismatched timestamp (stale HOLD residual) is STILL cleared (0 hot_update)!
        core_mis, _gm, mono_m = self._make_coast_owned(enabled=True, hot_enabled=True)
        tm = T0 + 40_000_000
        mono_m[0] = 600.0
        core_mis.on_person_status(tm, json.dumps(pstatus(2, state="HOLD", reason="LOST_PENDING")))
        core_mis.on_goal_shadow(
            tm + 20_000_000,
            shadow(tm + 20_000_000, x=1.85, y=0.70, stamp_ns=tm - 5_000_000),
        )
        self.assertIsNotNone(core_mis.pending_shadow)
        st_coast_other = dict(
            pstatus(3, state="COASTING_CORNER", reason="CORNER_TRAIL_COASTING", locked_id=7),
            last_goal_source_stamp_s=(tm + 15_000_000) / 1e9,
            trail_to_target_xy=[[0.0, 0.0], [1.35, 0.0]],
        )
        core_mis.on_person_status(tm + 25_000_000, json.dumps(st_coast_other))
        self.assertIsNone(core_mis.pending_shadow)
        self.assertEqual(core_mis.pop_outbound_hot_updates(), [])

        # 2) P1: Past 2.6 s watchdog with pending_shadow present + late FOLLOWING
        #    MUST immediately STOP(CORNER_COAST_WATCHDOG_TIMEOUT) with hot_updates=0, stops=1!
        core_wd, _gw, mono_w = self._make_coast_owned(enabled=True, hot_enabled=True)
        tw = T0 + 40_000_000
        mono_w[0] = 700.0
        core_wd.on_person_status(tw, json.dumps(pstatus(
            2, state="COASTING_CORNER", reason="CORNER_TRAIL_COASTING", locked_id=7)))
        # Stage a pending_shadow while HOLD/LOST_PENDING arrives mid-coast (doesn't reset watchdog).
        core_wd.on_person_status(tw + 20_000_000, json.dumps(pstatus(
            3, state="HOLD", reason="LOST_PENDING", locked_id=7)))
        core_wd.on_goal_shadow(
            tw + 40_000_000,
            shadow(tw + 40_000_000, x=1.9, y=0.3, stamp_ns=tw + 35_000_000),
        )
        self.assertIsNotNone(core_wd.pending_shadow)
        # Advance monotonic clock past 2.6 s and deliver a late FOLLOWING status.
        mono_w[0] = 702.65
        core_wd.on_person_status(tw + 50_000_000, json.dumps(pstatus(
            4, state="FOLLOWING", reason="FOLLOWING", locked_id=7)))
        self.assertEqual(core_wd.state, pf.BRIDGE_STOPPING)
        self.assertEqual(core_wd.state_reason, "CORNER_COAST_WATCHDOG_TIMEOUT")
        self.assertIsNone(core_wd.pending_shadow)
        self.assertEqual(core_wd.pop_outbound_hot_updates(), [])
        self.assertEqual(core_wd.pop_outbound_goals(), [])
        self.assertEqual(len(core_wd.pop_outbound_stops()), 1)

    def test_anchor_same_xy_entry_refreshes_once_without_reissuing_manual_goal(self):
        core, _, mono = self._make_coast_owned()
        t = T0 + 50_000_000
        status = dict(pstatus(2, "COASTING_CORNER", "CORNER_TRAIL_COASTING"),
                      last_goal_source_stamp_s=t / NS, trail_to_target_xy=[[0, 0], [1.5, 0]])
        core.on_person_status(t, status)
        msg = shadow(t, x=1.5, y=0., stamp_ns=t)
        self.assertTrue(core.on_goal_shadow(t, msg), core.last_reject_reason)
        self.assertFalse(core.on_goal_shadow(t, msg))
        mono[0] += .35
        core.on_person_status(t + 100_000_000, status)
        self.assertEqual(len(core.pop_outbound_hot_updates()), 1)
        self.assertEqual(core.pop_outbound_goals(), [])
        self.assertEqual(core.pop_outbound_stops(), [])

    def test_anchor_same_xy_shadow_first_waits_for_matching_entry(self):
        core, _, _ = self._make_coast_owned()
        t = T0 + 50_000_000
        core.on_person_status(t, pstatus(2, "HOLD", "LOST_PENDING"))
        msg = shadow(t, x=1.5, y=0., stamp_ns=t)
        self.assertFalse(core.on_goal_shadow(t, msg))
        self.assertEqual(core.pop_outbound_hot_updates(), [])
        core.on_person_status(t + 10_000_000, dict(
            pstatus(3, "COASTING_CORNER", "CORNER_TRAIL_COASTING"),
            last_goal_source_stamp_s=t / NS, trail_to_target_xy=[[0, 0], [1.5, 0]]))
        self.assertEqual(len(core.pop_outbound_hot_updates()), 1)
        self.assertEqual(core.pop_outbound_goals(), [])

    def test_anchor_short_hot_update_still_checks_pose_age(self):
        for distance, accepted in ((.48, True), (.29, False)):
            with self.subTest(distance=distance):
                core, _, _ = self._make_coast_owned()
                t = T0 + 200_000_000
                core.on_person_status(t, dict(
                    pstatus(2, "COASTING_CORNER", "CORNER_TRAIL_COASTING"),
                    last_goal_source_stamp_s=t / NS, trail_to_target_xy=[[0, 0], [distance, 0]]))
                ok = core.on_goal_shadow(t, shadow(t, x=distance, y=0., stamp_ns=t))
                self.assertEqual(ok, accepted)
                self.assertEqual(len(core.pop_outbound_hot_updates()), int(accepted))
                self.assertEqual(core.pop_outbound_goals(), [])
                if not accepted:
                    self.assertEqual(core.last_reject_reason, "SHORT_PATH_TOO_CLOSE")

    def test_task032_3_bidirectional_coast_pairing_and_lost_shadow_sync_stop(self):
        # 1) statusFirst with mismatched stamp or endpoint MUST reject (0 hot_update).
        core, g, mono = self._make_coast_owned(enabled=True, hot_enabled=True)
        t1 = T0 + 100_000_000
        mono[0] = 800.0
        stamp_ns = t1 + 10_000_000
        st = dict(
            pstatus(2, state="COASTING_CORNER", reason="CORNER_TRAIL_COASTING", locked_id=7),
            last_goal_source_stamp_s=stamp_ns / 1e9,
            trail_to_target_xy=[[0.0, 0.0], [1.9, 0.7]],
        )
        core.on_person_status(t1 + 20_000_000, json.dumps(st))
        # Wrong stamp (120 ms older) -> COAST_SHADOW_STAMP_MISMATCH
        ok_bad_stamp = core.on_goal_shadow(
            t1 + 30_000_000,
            shadow(t1 + 30_000_000, x=2.4, y=1.0, stamp_ns=stamp_ns - 120_000_000),
        )
        self.assertFalse(ok_bad_stamp)
        self.assertEqual(core.last_reject_reason, "COAST_SHADOW_STAMP_MISMATCH")
        self.assertEqual(core.pop_outbound_hot_updates(), [])
        # Matching stamp but wrong endpoint -> COAST_SHADOW_ENDPOINT_MISMATCH
        ok_bad_end = core.on_goal_shadow(
            t1 + 35_000_000,
            shadow(t1 + 35_000_000, x=2.4, y=1.0, stamp_ns=stamp_ns),
        )
        self.assertFalse(ok_bad_end)
        self.assertEqual(core.last_reject_reason, "COAST_SHADOW_ENDPOINT_MISMATCH")
        self.assertEqual(core.pop_outbound_hot_updates(), [])

        # 2) lostShadow: COASTING_CORNER status keeps advertising an unissued coast
        #    goal stamp for > 0.30 s -> fail-closed COAST_GOAL_SYNC_LOST stop!
        core_lost, g_lost, mono_l = self._make_coast_owned(enabled=True, hot_enabled=True)
        tl = T0 + 100_000_000
        mono_l[0] = 900.0
        st_l = dict(
            pstatus(2, state="COASTING_CORNER", reason="CORNER_TRAIL_COASTING", locked_id=7),
            last_goal_source_stamp_s=(tl + 10_000_000) / 1e9,
            trail_to_target_xy=[[0.0, 0.0], [1.9, 0.7]],
        )
        core_lost.on_person_status(tl + 20_000_000, json.dumps(st_l))
        self.assertEqual(core_lost.state, pf.BRIDGE_OWNED_ACTIVE)
        mono_l[0] = 900.35  # > 0.30 s without matching coast shadow arriving
        core_lost.on_person_status(tl + 370_000_000, json.dumps(dict(st_l, state_seq=3)))
        self.assertEqual(core_lost.state, pf.BRIDGE_STOPPING)
        self.assertEqual(core_lost.state_reason, "COAST_GOAL_SYNC_LOST")
        self.assertEqual(core_lost.pop_outbound_hot_updates(), [])
        self.assertEqual(len(core_lost.pop_outbound_stops()), 1)

    def _start_coast_pullback(self):
        core, goal, mono = self._make_coast_owned()
        t = T0 + 50_000_000
        initial = dict(pstatus(2, "COASTING_CORNER", "CORNER_TRAIL_COASTING"),
                       last_goal_source_stamp_s=t / NS,
                       trail_to_target_xy=[[0.0, 0.0], [1.9, 0.35], [1.9, 0.7]])
        core.on_person_status(t, initial)
        self.assertTrue(core.on_goal_shadow(t, shadow(t, x=1.9, y=0.7, stamp_ns=t)))
        self.assertEqual(len(core.pop_outbound_hot_updates()), 1)
        n = t + 50_000_000
        pullback = dict(initial, last_goal_source_stamp_s=n / NS,
                        trail_to_target_xy=[[0.0, 0.0], [1.9, 0.35]])
        return core, goal, mono, n, initial, pullback, shadow(n, x=1.9, y=0.35, stamp_ns=n)

    def test_coast_pullback_order_and_fast_recapture(self):
        for order in ("statusFirst", "shadowFirst", "noReturn", "delayedStatus"):
            with self.subTest(order=order):
                core, goal, mono, n, initial, update, msg = self._start_coast_pullback()
                if order == "statusFirst":
                    core.on_person_status(n, update)
                core.on_goal_shadow(n, msg)
                if order != "statusFirst":
                    # Neither an old status nor a fresh pose can promote an unpaired goal.
                    core.on_person_status(n, initial)
                    core.on_execution_status(n, exec_status(
                        source=goal.issue_stamp_ns, active=True, have_target=True,
                        fsm="EXEC_TRAJ", key="k-coast", seq=1))
                    self.assertEqual(core.pop_outbound_hot_updates(), [])
                    if order != "delayedStatus":
                        core.on_person_status(n, update)
                if order != "noReturn":
                    core.on_person_status(n + 50_000_000, dict(update, **pstatus(3)))
                self.assertFalse(core.on_goal_shadow(n + 60_000_000, msg))
                mono[0] += 0.35
                core.tick(n + 70_000_000)
                hot = core.pop_outbound_hot_updates()
                self.assertEqual(len(hot), 1)
                self.assertEqual(hot[0].poses, ((0.0, 0.0), (1.9, 0.35)))
                self.assertEqual(hot[0].goal_key, "k-coast")
                self.assertEqual(core.pop_outbound_stops(), [])

    def test_lost_pullback_survives_recapture_or_hold_until_tick(self):
        for state, reason in (("FOLLOWING", "FOLLOWING"), ("HOLD", "LOST_PENDING")):
            for skipped_status in (False, True):
                with self.subTest(state=state, skipped_status=skipped_status):
                    core, _, mono, n, _, update, msg = self._start_coast_pullback()
                    if not skipped_status:
                        core.on_person_status(n, update)
                    resumed = dict(update, **pstatus(3, state, reason))
                    core.on_person_status(n + 50_000_000, resumed)
                    mono[0] += 0.20
                    core.on_person_status(n + 180_000_000, resumed)
                    mono[0] += 0.11
                    core.tick(n + 200_000_000)
                    self.assertEqual(core.state_reason, "COAST_GOAL_SYNC_LOST")
                    self.assertEqual(len(core.pop_outbound_stops()), 1)
                    self.assertFalse(core.on_goal_shadow(n + 210_000_000, msg))
                    self.assertEqual(core.pop_outbound_hot_updates(), [])

    def test_recapture_cannot_promote_wrong_or_expired_pullback(self):
        for mode in ("endpoint", "expired", "old_stamp"):
            with self.subTest(mode=mode):
                core, _, mono, n, initial, update, msg = self._start_coast_pullback()
                core.on_person_status(n, update)
                resumed = dict(update, **pstatus(3))
                if mode == "endpoint":
                    resumed["trail_to_target_xy"] = initial["trail_to_target_xy"]
                if mode == "old_stamp":
                    resumed["last_goal_source_stamp_s"] = initial["last_goal_source_stamp_s"]
                core.on_person_status(n + 50_000_000, resumed)
                if mode == "expired":
                    mono[0] += 0.31
                self.assertFalse(core.on_goal_shadow(n + 60_000_000, msg))
                mono[0] += 0.31
                core.tick(n + 100_000_000)
                self.assertEqual(core.pop_outbound_hot_updates(), [])
                self.assertEqual(core.state_reason, "COAST_GOAL_SYNC_LOST")

    def test_new_paired_target_can_supersede_lost_pullback(self):
        core, _, mono, n, _, update, _ = self._start_coast_pullback()
        core.on_person_status(n, update)
        mono[0] += 0.10
        next_stamp = n + 100_000_000
        resumed = dict(pstatus(3), last_goal_source_stamp_s=next_stamp / NS,
                       trail_to_target_xy=[[0.0, 0.0], [1.6, 0.2]])
        core.on_person_status(next_stamp, resumed)
        self.assertTrue(core.on_goal_shadow(next_stamp, shadow(
            next_stamp, x=1.6, y=0.2, stamp_ns=next_stamp)))
        mono[0] += 0.31
        core.tick(next_stamp + 50_000_000)
        self.assertEqual([u.poses[-1] for u in core.pop_outbound_hot_updates()], [(1.6, 0.2)])
        self.assertEqual(core.pop_outbound_stops(), [])

    def test_completed_claim_drops_unpaired_coast_pullback(self):
        core, goal, mono, n, _, update, msg = self._start_coast_pullback()
        self.assertFalse(core.on_goal_shadow(n, msg))
        self.assertIsNotNone(core.pending_shadow)
        core.on_execution_status(n + 10_000_000, exec_status(
            source=goal.issue_stamp_ns, term="COMPLETED", key="k-coast", seq=1))
        self.assertEqual(core.state, pf.BRIDGE_IDLE)
        self.assertIsNone(core.pending_shadow)
        mono[0] += 0.31
        core.on_person_status(n + 50_000_000, dict(update, **pstatus(3)))
        self.assertEqual(core.pop_outbound_goals(), [])
        self.assertEqual(core.pop_outbound_hot_updates(), [])
        self.assertEqual(core.pop_outbound_stops(), [])


class TrailResumeTests(unittest.TestCase):
    def test_continuity_spacing_update_order_and_loss(self):
        for order in ("shadowFirst", "statusFirst", "lost"):
            with self.subTest(order=order):
                core, g, mono = CornerCoastingBridgeTests()._make_coast_owned(enabled=False)
                t = T0 + 50_000_000
                old = dict(pstatus(2), trail_following_enabled=True,
                           last_goal_source_stamp_s=T0 / NS,
                           trail_to_target_xy=[[0, 0], [1.5, 0]])
                core.on_person_status(t, old)
                current = dict(old, last_goal_source_stamp_s=t / NS, spacing_update_stamp_s=t / NS,
                               trail_to_target_xy=[[0, 0], [0.7, 0], [1.2, 0]])
                goal = shadow(t, x=1.2, y=0, stamp_ns=t)
                if order == "shadowFirst":
                    core.on_goal_shadow(t, goal)
                    self.assertEqual(core.pop_outbound_hot_updates(), [])
                core.on_person_status(t, current)
                if order == "statusFirst":
                    core.on_goal_shadow(t, goal)
                mono[0] += 0.31
                core.tick(t + 100_000_000)
                hot = core.pop_outbound_hot_updates()
                if order == "lost":
                    self.assertEqual(len(core.pop_outbound_stops()), 1)
                    self.assertEqual(hot, [])
                else:
                    self.assertEqual([u.poses for u in hot], [((0, 0), (0.7, 0), (1.2, 0))])
                    self.assertEqual(core.pop_outbound_stops(), [])
                self.assertEqual(core.pop_outbound_goals(), [])

    def test_continuity_fresh_same_goal_after_distance_stop_only(self):
        core, goal = make_owned()
        core.on_person_status(T0 + 10_000_000, pstatus(2, "HOLD", "DISTANCE_HOLD"))
        self.assertEqual(len(core.pop_outbound_stops()), 1)
        core.on_execution_status(T0 + 60_000_000, exec_status(
            source=goal.issue_stamp_ns, term="STOPPED"))
        n = T0 + 200_000_000
        core.tick(n)
        core.on_person_status(n, pstatus(3))
        core.on_controller_status(n, ctrl_status())
        core.on_execution_status(n, exec_status())
        self.assertFalse(core.on_goal_shadow(n, shadow(n, stamp_ns=T0 + 1)))
        self.assertEqual(core.pop_outbound_goals(), [])
        ok, resumed = issue_goal(core, n, stamp_ns=n)
        self.assertTrue(ok, core.last_reject_reason)
        self.assertGreater(resumed.issue_stamp_ns, goal.issue_stamp_ns)
        self.assertEqual(core.state, pf.BRIDGE_PENDING_ACK)


if __name__ == "__main__":
    unittest.main()
