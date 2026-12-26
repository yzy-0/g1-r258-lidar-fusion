"""TASK-026 phase-1 shadow person-follow node: pure-Python tests.

No ROS master, robot, network, or real control topic is used.  These tests
specifically pin the phase-1 safety boundaries (watchdog stale detection,
latched cancels, shadow-topic whitelist, odom bracket limits, point-cloud
proxy clearance/backoff and goal-event counters).
"""

import ast
import math
import struct
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import person_follow_goal_node as pf


FAR_MAP = [(10.0, 10.0), (11.0, 10.0)]


def obs(object_id=1, x=2.0, y=0.0, label="person", valid=True, frame="base_link", score=0.9):
    return pf.PersonObservation(object_id=object_id, label=label, is_valid=valid,
                                frame_id=frame, x_m=x, y_m=y, score=score)


class Sim:
    """Small deterministic driver: feeds odom/map/tracks in chronological order."""

    def __init__(self, t0=100.0, **cfg_kwargs):
        kwargs = dict(enabled=True, dry_run=True)
        kwargs.update(cfg_kwargs)
        self.cfg = pf.PersonFollowConfig(**kwargs)
        self.core = pf.PersonFollowCore(self.cfg)
        self.core.on_command("arm", t0 - 0.2)
        self._odom_next = t0 - 0.5
        self._rx = 0.0
        self._ry = 0.0
        self._ryaw = 0.0
        self.t = t0 - 0.5

    def add_odom_to(self, t, x=None, y=None, yaw=None):
        if x is not None:
            self._rx = float(x)
        if y is not None:
            self._ry = float(y)
        if yaw is not None:
            self._ryaw = float(yaw)
        # Include one sample after t as well so that stamp t is bracketed.
        while self._odom_next <= t + 0.025:
            self.core.on_odom(pf.OdomSample.from_xy_yaw(self._odom_next, self._rx, self._ry, self._ryaw))
            self._odom_next += 0.02

    def feed(self, t, people, map_points=None, update_map=True):
        self.add_odom_to(t)
        if update_map:
            self.core.on_map_cloud(t, "map", FAR_MAP if map_points is None else map_points)
        self.core.on_tracks(people, "base_link", t, t)
        self.t = t

    def tick(self, t):
        self.add_odom_to(t)
        self.core.tick(t)
        self.t = t


def enroll(sim, t0=100.0, person_id=1, x=2.0, y=0.0, extra=()):
    """Feed 1.0 s of 20 Hz stable in-zone frames; returns the final t."""
    t = t0
    for i in range(21):
        t = round(t0 + i * 0.05, 6)
        sim.feed(t, [obs(person_id, x, y)] + list(extra))
    return t


class CommandAndConfigTests(unittest.TestCase):
    def test_defaults_disabled_and_dry_run(self):
        cfg = pf.PersonFollowConfig()
        self.assertFalse(cfg.enabled)
        self.assertTrue(cfg.dry_run)
        core = pf.PersonFollowCore(cfg)
        self.assertFalse(core.active)
        self.assertEqual(core.on_command("arm", 100.0), "REJECTED:DISABLED")
        self.assertEqual(core.state, pf.IDLE)
        self.assertEqual(core.pop_shadow_goals(), [])

    def test_dry_run_must_be_strict_true(self):
        for bad in (False, 1, "true", None):
            cfg = pf.PersonFollowConfig(enabled=True, dry_run=bad)
            with self.assertRaises(ValueError):
                cfg.validate()
        pf.PersonFollowConfig(enabled=True, dry_run=True).validate()

    def test_shadow_topic_whitelist(self):
        self.assertEqual(pf.validate_shadow_topic("/person_follow/goal_shadow"), "/person_follow/goal_shadow")
        for bad in ("/move_base_simple/goal", "/task/stop", "/control/cmd_vel", "person_follow/x",
                    "/person_follow/", "/person_follow/bad topic", 123):
            with self.assertRaises(ValueError):
                pf.validate_shadow_topic(bad)

    def test_static_no_real_control_publishers(self):
        source = Path(pf.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        forbidden_literals = ("/move_base_simple/goal", "/task/stop", "/navigation/goal_context",
                              "/planner/global_path_ros", "/control/cmd_vel")
        publisher_calls = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for bad in forbidden_literals:
                    self.assertNotIn(bad, node.value)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "Publisher":
                    publisher_calls += 1
                    self.assertTrue(node.args and not isinstance(node.args[0], ast.Constant),
                                    "publisher topic must come from validated variable, not literal")
                self.assertNotIn(node.func.attr, ("ServiceProxy", "SimpleActionClient", "ActionClient", "SimpleClient"))
        self.assertEqual(publisher_calls, 2)
        # The disabled path must occur in source before any Publisher is created.
        self.assertLess(source.index("if not cfg.enabled:"), source.index("rospy.Publisher("))

    def test_commands_enum_ack_and_latch(self):
        core = pf.PersonFollowCore(pf.PersonFollowConfig(enabled=True, dry_run=True))
        self.assertEqual(core.state, pf.IDLE)
        self.assertEqual(core.on_command("arm", 1.0), "ACCEPTED")
        self.assertEqual(core.state, pf.ARMED)
        seq = core.state_seq
        self.assertEqual(core.on_command("arm", 1.1), "ACCEPTED")
        self.assertEqual(core.state_seq, seq)
        self.assertEqual(core.on_command("arm", 1.2), "ACCEPTED")
        self.assertEqual(core.on_command("cancel", 1.3), "ACCEPTED")
        self.assertEqual(core.state, pf.CANCEL_MANUAL)
        self.assertEqual(core.on_command("arm", 1.4), "REJECTED:USE_RELOCK_OR_DISARM")
        self.assertEqual(core.state, pf.CANCEL_MANUAL)
        self.assertEqual(core.on_command("relock", 1.5), "ACCEPTED")
        self.assertEqual(core.state, pf.ARMED)
        self.assertEqual(core.on_command("disarm", 1.6), "ACCEPTED")
        self.assertEqual(core.state, pf.IDLE)
        self.assertEqual(core.on_command("bogus", 1.7), "REJECTED:UNKNOWN_COMMAND")
        self.assertEqual(core.state, pf.IDLE)
        self.assertEqual(core.on_command("  disarm \n", 1.8), "ACCEPTED")
        status = core.status_dict(1.9)
        self.assertEqual(status["last_command"], "disarm")
        self.assertEqual(status["last_command_result"], "ACCEPTED")
        self.assertIn("state_seq", status)
        self.assertIn("state_reason", status)

    def test_cancel_latched_even_when_condition_disappears(self):
        sim = Sim()
        enroll(sim)
        sim.core.pop_shadow_goals()  # drain the enrollment goal
        # force too-close latch
        sim.feed(sim.t + 0.05, [obs(1, 1.0, 0.0)])
        self.assertEqual(sim.core.state, pf.CANCEL_TOO_CLOSE)
        # Same fresh person at a safe distance must NOT auto-resume.
        sim.feed(sim.t + 0.05, [obs(1, 2.0, 0.0)])
        self.assertEqual(sim.core.state, pf.CANCEL_TOO_CLOSE)
        self.assertEqual(sim.core.pop_shadow_goals(), [])
        self.assertEqual(sim.core.on_command("relock", sim.t + 0.1), "ACCEPTED")
        self.assertEqual(sim.core.state, pf.ARMED)


class EnrollmentTests(unittest.TestCase):
    def test_single_front_person_enrolls_after_one_second(self):
        sim = Sim()
        t = enroll(sim, t0=100.0)
        self.assertAlmostEqual(t, 101.0)
        self.assertEqual(sim.core.state, pf.FOLLOWING)
        self.assertEqual(sim.core.locked_id, 1)
        self.assertEqual(sim.core.would_be_goal_count, 1)
        self.assertEqual(sim.core.would_be_supersede_count, 0)
        goals = sim.core.pop_shadow_goals()
        self.assertEqual(len(goals), 1)
        self.assertAlmostEqual(goals[0].x_m, 0.5, places=6)
        self.assertAlmostEqual(goals[0].y_m, 0.0, places=6)
        self.assertAlmostEqual(goals[0].stamp_s, 101.0, places=6)

    def test_enrollment_not_before_confirmation(self):
        sim = Sim()
        for i in range(19):  # 100.00 .. 100.90 -> 0.90 s
            sim.feed(round(100.0 + i * 0.05, 6), [obs(1, 2.0, 0.0)])
        self.assertEqual(sim.core.state, pf.ARMED)
        self.assertEqual(sim.core.locked_id, None)
        self.assertEqual(sim.core.pop_shadow_goals(), [])

    def test_two_people_in_zone_reject_enrollment(self):
        sim = Sim()
        for i in range(21):
            t = round(100.0 + i * 0.05, 6)
            sim.feed(t, [obs(1, 2.0, 0.0), obs(2, 1.8, 0.3)])
        self.assertEqual(sim.core.state, pf.ARMED)
        self.assertIsNone(sim.core.locked_id)

    def test_second_person_outside_zone_but_within_ambiguity_blocks_enroll(self):
        sim = Sim()
        for i in range(21):
            t = round(100.0 + i * 0.05, 6)
            sim.feed(t, [obs(1, 2.19, 0.49), obs(2, 2.19, 1.04)])  # second is outside |y|<=0.5, dist .55
        self.assertEqual(sim.core.state, pf.ARMED)
        self.assertIsNone(sim.core.locked_id)

    def test_gap_over_max_frame_gap_resets_enrollment_timer(self):
        sim = Sim()
        t = 100.0
        for i in range(10):  # 0.45 s
            sim.feed(round(100.0 + i * 0.05, 6), [obs(1, 2.0, 0.0)])
        t = 100.50  # gap 0.30 > 0.25 s from last stamp at 100.45
        for i in range(10):  # another 0.45 s: not yet 1.0 from reset
            sim.feed(round(t + i * 0.05, 6), [obs(1, 2.0, 0.0)])
        self.assertEqual(sim.core.state, pf.ARMED)

    def test_enroll_zone_avoids_too_close(self):
        with self.assertRaises(ValueError):
            pf.PersonFollowConfig(enabled=True, dry_run=True, enroll_x_min_m=1.0).validate()

    def test_non_person_or_invalid_or_wrong_frame_ignored(self):
        sim = Sim()
        for i in range(21):
            t = round(100.0 + i * 0.05, 6)
            sim.feed(t, [obs(1, 2.0, 0.0, label="chair"), obs(2, 2.0, 0.0, valid=False),
                         obs(3, 2.0, 0.0, frame="camera_link")])
        self.assertEqual(sim.core.state, pf.ARMED)


class WatchdogAndLossTests(unittest.TestCase):
    def test_timer_triggers_stale_without_new_track_callbacks(self):
        sim = Sim()
        last_t = enroll(sim)  # state FOLLOWING, last track stamp 101.0
        self.assertEqual(sim.core.state, pf.FOLLOWING)
        sim.core.tick(101.249)
        self.assertEqual(sim.core.state, pf.FOLLOWING)
        sim.core.tick(101.251)
        self.assertEqual(sim.core.state, pf.CANCEL_STALE)
        self.assertEqual(sim.core.state_reason, "TRACK_FRAME_TIMEOUT")

    def test_frame_age_boundaries_are_inclusive_ok_at_250(self):
        sim = Sim()
        enroll(sim)
        # A 250 ms-old message is still usable; 251 ms is stale.
        sim.add_odom_to(101.3)
        sim.core.on_map_cloud(101.25, "map", FAR_MAP)
        sim.core.on_tracks([obs(1, 2.0, 0.0)], "base_link", 101.0, 101.25)
        self.assertNotEqual(sim.core.state, pf.CANCEL_STALE)
        sim.add_odom_to(101.5)
        sim.core.on_map_cloud(101.25, "map", FAR_MAP)
        sim.core.on_tracks([obs(1, 2.0, 0.0)], "base_link", 101.0, 101.251)
        self.assertEqual(sim.core.state, pf.CANCEL_STALE)

    def test_short_missing_is_hold_pending_and_recovers_same_id(self):
        sim = Sim()
        enroll(sim)
        sim.core.pop_shadow_goals()
        sim.feed(101.05, [])
        self.assertEqual(sim.core.state, pf.HOLD)
        self.assertEqual(sim.core.state_reason, "LOST_PENDING")
        self.assertEqual(sim.core.pop_shadow_goals(), [])
        sim.feed(101.20, [obs(1, 2.0, 0.0)])
        self.assertEqual(sim.core.state, pf.FOLLOWING)
        self.assertEqual(sim.core.locked_id, 1)

    def test_lost_at_030_latches_and_does_not_autoresume(self):
        sim = Sim()
        enroll(sim)
        sim.core.pop_shadow_goals()
        for k in range(1, 9):
            sim.feed(round(101.0 + k * 0.05, 6), [])  # first empty at 101.05
        self.assertEqual(sim.core.state, pf.CANCEL_LOST)
        self.assertIsNone(sim.core.locked_id)
        self.assertEqual(sim.core.lost_05s_counterfactual, 0)
        # same-id person comes back later: must NOT auto resume
        sim.feed(101.65, [obs(1, 2.0, 0.0)])
        self.assertEqual(sim.core.state, pf.CANCEL_LOST)
        self.assertEqual(sim.core.pop_shadow_goals(), [])
        sim.tick(101.70)
        self.assertGreaterEqual(sim.core.lost_05s_counterfactual, 1)

    def test_new_id_never_auto_reassociates(self):
        sim = Sim()
        enroll(sim)
        sim.core.pop_shadow_goals()
        sim.feed(101.05, [obs(2, 2.0, 0.0)])  # different id, same place
        self.assertEqual(sim.core.state, pf.HOLD)
        self.assertEqual(sim.core.state_reason, "LOST_PENDING")
        self.assertIsNone(sim.core.locked_id if sim.core.locked_id == 2 else None)  # never locked to id 2
        for k in range(2, 9):
            sim.feed(round(101.0 + k * 0.05, 6), [obs(2, 2.0, 0.0)])
        self.assertEqual(sim.core.state, pf.CANCEL_LOST)

    def test_lost_timer_only_via_tick_after_stream_continues(self):
        sim = Sim()
        enroll(sim)
        sim.core.pop_shadow_goals()
        sim.feed(101.05, [])  # missing starts
        for k in range(1, 6):
            sim.feed(round(101.05 + k * 0.05, 6), [])
        self.assertEqual(sim.core.state, pf.HOLD)
        sim.tick(101.36)  # timer-only path; no track callback at this time
        self.assertEqual(sim.core.state, pf.CANCEL_LOST)

    def test_lost_threshold_029_holds_and_031_cancels(self):
        sim = Sim()
        enroll(sim)
        sim.core.pop_shadow_goals()
        for t in (101.05, 101.10, 101.15, 101.20, 101.25, 101.30, 101.34):
            sim.feed(t, [])
        self.assertEqual(sim.core.state, pf.HOLD)
        self.assertEqual(sim.core.state_reason, "LOST_PENDING")
        sim.feed(101.36, [])  # 0.31 s after the first fresh missing frame
        self.assertEqual(sim.core.state, pf.CANCEL_LOST)

    def test_second_person_within_radius_is_ambiguous_latch(self):
        sim = Sim()
        enroll(sim)
        sim.feed(101.05, [obs(1, 2.0, 0.0), obs(2, 2.5, 0.0)])
        self.assertEqual(sim.core.state, pf.CANCEL_AMBIGUOUS)
        sim.feed(101.15, [obs(1, 2.0, 0.0)])
        self.assertEqual(sim.core.state, pf.CANCEL_AMBIGUOUS)

    def test_far_and_too_close_bounds(self):
        for x, state in ((1.05, pf.CANCEL_TOO_CLOSE), (3.6, pf.CANCEL_FAR)):
            sim = Sim()
            enroll(sim)
            sim.feed(101.05, [obs(1, x, 0.0)])
            self.assertEqual(sim.core.state, state)


class OdomAndMapTests(unittest.TestCase):
    def test_odom_interpolation_and_no_extrapolation(self):
        core = pf.PersonFollowCore(pf.PersonFollowConfig(enabled=True, dry_run=True))
        core.on_odom(pf.OdomSample.from_xy_yaw(1.0, 0.0, 0.0, 0.0))
        core.on_odom(pf.OdomSample.from_xy_yaw(1.1, 1.0, 0.0, 0.2))
        out = core._interpolate_odom(1.04)
        self.assertIsNotNone(out)
        self.assertAlmostEqual(out.x_m, 0.4, places=6)
        self.assertAlmostEqual(out.yaw_rad, 0.08, places=6)
        self.assertAlmostEqual(core.odom_dt_ms, 40.0, places=3)
        self.assertAlmostEqual(core.odom_bracket_gap_ms, 100.0, places=3)
        self.assertIsNone(core._interpolate_odom(0.9))   # no backward extrapolation
        self.assertIsNone(core._interpolate_odom(1.2))   # no forward extrapolation

    def test_odom_nearest_and_bracket_limits(self):
        core = pf.PersonFollowCore(pf.PersonFollowConfig(enabled=True, dry_run=True))
        core.on_odom(pf.OdomSample.from_xy_yaw(1.0, 0.0, 0.0, 0.0))
        core.on_odom(pf.OdomSample.from_xy_yaw(1.2, 1.0, 0.0, 0.0))
        self.assertIsNone(core._interpolate_odom(1.1))  # nearest 100 ms > 50 ms
        self.assertIsNotNone(core._interpolate_odom(1.04))  # nearest 40 ms, bracket 200 ms
        core2 = pf.PersonFollowCore(pf.PersonFollowConfig(enabled=True, dry_run=True))
        core2.on_odom(pf.OdomSample.from_xy_yaw(1.0, 0.0, 0.0, 0.0))
        core2.on_odom(pf.OdomSample.from_xy_yaw(1.3, 1.0, 0.0, 0.0))
        self.assertIsNone(core2._interpolate_odom(1.03))  # nearest 30 ms but bracket 300 ms > 200 ms

    def test_odom_nearest_049_passes_and_051_rejected(self):
        core = pf.PersonFollowCore(pf.PersonFollowConfig(enabled=True, dry_run=True))
        core.on_odom(pf.OdomSample.from_xy_yaw(1.0, 0.0, 0.0, 0.0))
        core.on_odom(pf.OdomSample.from_xy_yaw(1.102, 1.02, 0.0, 0.0))
        self.assertIsNotNone(core._interpolate_odom(1.049))  # nearest 49 ms, bracket 102 ms
        self.assertIsNone(core._interpolate_odom(1.051))     # nearest 51 ms > 50 ms

    def test_odom_rejects_bad_frame_nan_nonunit_and_out_of_order(self):
        core = pf.PersonFollowCore(pf.PersonFollowConfig(enabled=True, dry_run=True))
        good = pf.OdomSample.from_xy_yaw(1.0, 0.0, 0.0, 0.0)
        self.assertTrue(core.on_odom(good))
        bad_frame = pf.OdomSample.from_xy_yaw(1.1, 0.0, 0.0, 0.0, frame_id="odom")
        self.assertFalse(core.on_odom(bad_frame))
        bad_nan = pf.OdomSample.from_xy_yaw(1.2, float("nan"), 0.0, 0.0)
        self.assertFalse(core.on_odom(bad_nan))
        bad_q = pf.OdomSample(stamp_s=1.3, x_m=0.0, y_m=0.0, qx=0.0, qy=0.0, qz=0.0, qw=0.9)
        self.assertFalse(core.on_odom(bad_q))
        self.assertFalse(core.on_odom(pf.OdomSample.from_xy_yaw(0.9, 0.0, 0.0, 0.0)))
        self.assertEqual(len(core._odom_history), 1)
        self.assertEqual(core._odom_error, "OUT_OF_ORDER_ODOM")

    def test_stale_map_fails_closed_not_reused(self):
        sim = Sim()
        enroll(sim)  # last map at 101.0
        sim.add_odom_to(101.3)
        # fresh track frame but do NOT update map: map age 300 ms > 250 ms
        sim.core.on_tracks([obs(1, 2.0, 0.0)], "base_link", 101.3, 101.3)
        self.assertEqual(sim.core.state, pf.CANCEL_STALE)
        self.assertEqual(sim.core.state_reason, "MAP_STALE")

    def test_bad_or_empty_map_invalidates_old_cloud(self):
        for args, expect in (((101.00, "base_link", FAR_MAP), False),
                             ((101.00, "map", []), False),
                             ((101.00, "map", [(float("nan"), 0.0)]), False),
                             ((101.00, "map", FAR_MAP), True)):
            sim = Sim()
            enroll(sim)
            sim.add_odom_to(101.05)
            ok = sim.core.on_map_cloud(args[0], args[1], args[2])
            self.assertEqual(ok, expect)
        sim = Sim()
        enroll(sim)
        sim.add_odom_to(101.05)
        sim.core.on_map_cloud(101.05, "base_link", FAR_MAP)
        sim.core.on_tracks([obs(1, 2.0, 0.0)], "base_link", 101.05, 101.05)
        self.assertEqual(sim.core.state, pf.CANCEL_STALE)

    def test_map_stale_tick_with_fresh_track_frame(self):
        sim = Sim()
        enroll(sim)
        # fresh track frames keep frame age below 250 ms, but map is not updated
        for k in range(1, 7):
            t = round(101.0 + k * 0.05, 6)
            sim.add_odom_to(t)
            sim.core.on_tracks([obs(1, 2.0, 0.0)], "base_link", t, t)
            if sim.core.state == pf.CANCEL_STALE:
                break
        self.assertEqual(sim.core.state, pf.CANCEL_STALE)

    def test_odom_bracket_wait_defers_then_recovers_without_extrapolation(self):
        sim = Sim()
        enroll(sim)
        sim.core.pop_shadow_goals()
        last_odom = sim.core._odom_history[-1].stamp_s
        stamp = last_odom + 0.005  # no odom sample after this stamp yet
        sim.core.on_map_cloud(stamp, "map", FAR_MAP)
        sim.core.on_tracks([obs(1, 3.0, 0.0)], "base_link", stamp, stamp)
        self.assertEqual(sim.core.state, pf.HOLD)
        self.assertEqual(sim.core.state_reason, "WAITING_FOR_ODOM")
        self.assertEqual(sim.core._odom_failure_reason, "NO_FUTURE_BRACKET")
        self.assertIsNotNone(sim.core._pending_eval)
        self.assertEqual(sim.core.odom_reject_count, 0)
        self.assertEqual(sim.core.pop_shadow_goals(), [])
        # The next odom sample supplies the upper bracket; retry resolves it.
        sim.add_odom_to(stamp + 0.005)
        sim.core.tick(stamp + 0.005)
        self.assertEqual(sim.core.state, pf.FOLLOWING)
        self.assertIsNone(sim.core._pending_eval)

    def test_unresolved_odom_wait_becomes_stale_at_frame_timeout(self):
        sim = Sim()
        enroll(sim)
        last_odom = sim.core._odom_history[-1].stamp_s
        stamp = last_odom + 0.005
        sim.core.on_map_cloud(stamp, "map", FAR_MAP)
        sim.core.on_tracks([obs(1, 2.0, 0.0)], "base_link", stamp, stamp)
        self.assertEqual(sim.core.state_reason, "WAITING_FOR_ODOM")
        sim.core.tick(stamp + 0.251)
        self.assertEqual(sim.core.state, pf.CANCEL_STALE)


class GoalThrottleAndFallbackTests(unittest.TestCase):
    def test_both_displacement_and_interval_required_and_counters(self):
        sim = Sim()
        enroll(sim)  # goal #1 at t=101.0, target (0.5,0) for person (2.0,0)
        self.assertEqual(sim.core.would_be_goal_count, 1)
        sim.core.pop_shadow_goals()
        # Person moves to x=2.8 -> target x=1.3, displacement .8 m <1.0: no new goal.
        for k in range(1, 5):
            t = round(101.0 + k * 0.05, 6)
            sim.feed(t, [obs(1, 2.8, 0.0)])
        self.assertEqual(sim.core.would_be_goal_count, 1)
        self.assertEqual(sim.core.pop_shadow_goals(), [])
        # At t=101.25 person already at x=3.0 -> target x=1.5, delta 1.0m from 0.5;
        # however dt=.25<1.0, so still no goal.
        sim.feed(101.25, [obs(1, 3.0, 0.0)])
        self.assertEqual(sim.core.would_be_goal_count, 1)
        # Advance past 102.0: target displacement still 1.0 m and dt>=1.0 -> goal #2.
        sim.feed(102.01, [obs(1, 3.0, 0.0)])
        self.assertEqual(sim.core.would_be_goal_count, 2)
        self.assertEqual(sim.core.would_be_supersede_count, 1)
        goals = sim.core.pop_shadow_goals()
        self.assertEqual(len(goals), 1)
        self.assertAlmostEqual(goals[0].x_m, 1.5, places=6)
        self.assertAlmostEqual(goals[0].stamp_s, 102.01, places=6)

    def test_goal_timestamp_is_source_header_not_arrival(self):
        sim = Sim()
        enroll(sim)
        sim.core.pop_shadow_goals()
        t = 101.1
        sim.add_odom_to(t)
        sim.core.on_map_cloud(t, "map", FAR_MAP)
        sim.core.on_tracks([obs(1, 3.0, 0.0)], "base_link", t, t + 0.07)  # now != stamp
        # just verify stamp stored from header; no goal yet (dt .1)
        self.assertEqual(sim.core.would_be_goal_count, 1)
        sim.add_odom_to(102.1)
        sim.core.on_map_cloud(102.1, "map", FAR_MAP)
        sim.core.on_tracks([obs(1, 3.0, 0.0)], "base_link", 102.1, 102.17)
        self.assertEqual(sim.core.would_be_goal_count, 2)
        g = sim.core.pop_shadow_goals()[0]
        self.assertAlmostEqual(g.stamp_s, 102.1, places=6)

    def test_clearance_blocked_triggers_fallback_toward_robot(self):
        # robot at (0,0), person at (3,0), original target (1.5,0) is blocked by point (1.5,0.1)
        sim = Sim()
        enroll(sim)  # enrollment placeholder needs the person in the front zone
        sim.core.pop_shadow_goals()
        for i in range(20):
            sim.feed(round(101.05 + i * 0.05, 6), [obs(1, 3.0, 0.0)], map_points=[(1.5, 0.1)])
        self.assertEqual(sim.core.state, pf.FOLLOWING)
        self.assertIsNotNone(sim.core.blocked_backoff_m)
        self.assertGreater(sim.core.blocked_backoff_m, 0.0)
        self.assertLess(sim.core.blocked_backoff["fallback_x"], 1.3)
        self.assertGreater(sim.core.blocked_backoff["fallback_x"], 0.45)
        self.assertEqual(sim.core.blocked_backoff["guard_kind"], pf.GUARD_KIND)
        self.assertGreaterEqual(sim.core.map_clearance_m, sim.cfg.min_clearance_m)

    def test_no_free_target_on_line_latches_blocked(self):
        # margin leaves no room: original target blocked, s_max=3-1.4=1.6, band [1.5,1.6]
        sim = Sim(fallback_robot_margin_m=1.4)
        enroll(sim)
        sim.core.pop_shadow_goals()
        sim.feed(101.05, [obs(1, 3.0, 0.0)], map_points=[(1.5, 0.1)])
        self.assertEqual(sim.core.state, pf.CANCEL_BLOCKED)
        self.assertIsNone(sim.core.locked_id)
        self.assertEqual(sim.core.pop_shadow_goals(), [])

    def test_goal_yaw_points_from_target_to_person(self):
        sim = Sim()
        enroll(sim)
        g = sim.core.pop_shadow_goals()[0]
        # robot (0,0), person (2,0) -> target (0.5,0), yaw points +x toward person = 0
        self.assertAlmostEqual(g.yaw_rad, 0.0, places=6)
        self.assertEqual(g.target_id, 1)

    def test_would_be_counters_reset_on_new_enrollment(self):
        sim = Sim()
        enroll(sim)
        self.assertEqual(sim.core.would_be_goal_count, 1)
        self.assertEqual(sim.core.on_command("cancel", sim.t + 0.05), "ACCEPTED")
        self.assertEqual(sim.core.state, pf.CANCEL_MANUAL)
        self.assertEqual(sim.core.on_command("relock", sim.t + 0.10), "ACCEPTED")
        self.assertEqual(sim.core.state, pf.ARMED)
        sim.feed(sim.t + 0.15, [obs(1, 2.0, 0.0)])
        t0 = sim.t + 0.15
        for i in range(1, 21):
            sim.feed(round(t0 + i * 0.05, 6), [obs(1, 2.0, 0.0)])
        self.assertEqual(sim.core.state, pf.FOLLOWING)
        self.assertEqual(sim.core.would_be_goal_count, 1)
        self.assertEqual(sim.core.would_be_supersede_count, 0)

    def test_status_dict_has_required_safety_fields(self):
        sim = Sim()
        enroll(sim)
        status = sim.core.status_dict(101.05)
        for key in ("state", "state_seq", "state_reason", "locked_id", "d_person", "frame_age_ms",
                    "odom_dt_ms", "odom_reject_count", "map_age_ms", "guard_kind", "blocked_backoff_m",
                    "would_be_goal_count", "would_be_supersede_count", "lost_05s_counterfactual",
                    "last_command", "last_command_result", "last_command_time_s",
                    "enabled", "dry_run"):
            self.assertIn(key, status)
        self.assertEqual(status["guard_kind"], "pointcloud_proxy")
        self.assertEqual(status["enabled"], True)
        self.assertEqual(status["dry_run"], True)
        self.assertIn("hypothetical", status["would_be_supersede_note"])

    def test_min_goal_from_robot_holds_without_polluting_last_goal(self):
        # TASK-029.1: at d=1.65 m (offset 1.2 -> target 0.45 m from robot)
        # stage1 must not emit a doomed short-path shadow and must not advance
        # last_goal; as soon as d reaches 1.95 m it emits the first valid goal.
        sim = Sim(goal_offset_m=1.2, min_goal_from_robot_m=0.65)
        t = enroll(sim, x=1.65)
        self.assertEqual(sim.core.state, pf.HOLD)
        self.assertEqual(sim.core.state_reason, "GOAL_TOO_CLOSE_TO_ROBOT")
        self.assertEqual(sim.core.would_be_goal_count, 0)
        self.assertIsNone(sim.core.last_goal)
        self.assertEqual(sim.core.pop_shadow_goals(), [])

        sim.feed(round(t + 0.05, 6), [obs(1, 1.95, 0.0)])
        self.assertEqual(sim.core.state, pf.FOLLOWING)
        self.assertEqual(sim.core.would_be_goal_count, 1)
        goals = sim.core.pop_shadow_goals()
        self.assertEqual(len(goals), 1)
        self.assertAlmostEqual(goals[0].x_m, 0.75, places=6)

    def test_min_goal_from_robot_boundary_is_inclusive_and_default_unchanged(self):
        # 1.85 - 1.2 = 0.65 exactly: threshold is "<", so it is allowed.
        sim = Sim(goal_offset_m=1.2, min_goal_from_robot_m=0.65)
        enroll(sim, x=1.85)
        self.assertEqual(sim.core.would_be_goal_count, 1)
        self.assertAlmostEqual(sim.core.pop_shadow_goals()[0].x_m, 0.65, places=6)
        # Default 0.0 keeps the historical phase-1 baseline (goal at 1.65-1.5).
        base = Sim(goal_offset_m=1.2)
        enroll(base, x=1.65)
        self.assertEqual(base.core.would_be_goal_count, 1)
        with self.assertRaises(ValueError):
            pf.PersonFollowConfig(enabled=True, dry_run=True,
                                  min_goal_from_robot_m=-0.01).validate()


class HardeningTests(unittest.TestCase):
    """TASK-026.1: lock, odom reason split, map jitter, backoff and CPU paths."""

    def test_main_callbacks_share_one_rlock(self):
        source = Path(pf.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        main = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "main")
        assignments = []
        for n in ast.walk(main):
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call):
                if isinstance(n.value.func, ast.Attribute) and n.value.func.attr == "RLock":
                    assignments.extend(t.id for t in n.targets if isinstance(t, ast.Name))
        self.assertEqual(assignments.count("core_lock"), 1)
        wrapped = ("on_tracks", "on_odom", "on_map", "on_command", "on_timer",
                   "publish_status", "drain_goals")
        for fn in ast.walk(main):
            if isinstance(fn, ast.FunctionDef) and fn.name in wrapped:
                has_lock_with = any(
                    isinstance(n, ast.With) and any(
                        isinstance(it.context_expr, ast.Name) and it.context_expr.id == "core_lock"
                        for it in n.items)
                    for n in ast.walk(fn))
                self.assertTrue(has_lock_with, fn.name)
        self.assertIn("_pointcloud_xy_for_state(core.state, msg)", source)

    def test_concurrent_core_operations_under_single_lock(self):
        sim = Sim()
        enroll(sim)
        core = sim.core
        lock = threading.RLock()
        errors = []
        popped = []
        n_threads = 8
        barrier = threading.Barrier(n_threads)

        def worker(worker_id):
            try:
                barrier.wait(timeout=5)
                for j in range(60):
                    with lock:
                        mode = j % 5
                        if mode == 0:
                            core.tick(101.0 + (j % 3) * 0.01)
                        elif mode == 1:
                            core.on_map_cloud(101.0, "map", FAR_MAP)
                        elif mode == 2:
                            core.on_tracks([obs(1, 2.0, 0.0)], "base_link", 101.0, 101.0)
                        elif mode == 3:
                            core.on_command("arm", 101.0)
                        else:
                            stamp = 101.0 + 0.0005 * ((worker_id * 60 + j) % 91)
                            core.on_odom(pf.OdomSample.from_xy_yaw(stamp, 0.0, 0.0, 0.0))
                        popped.extend(core.pop_shadow_goals())
            except Exception as exc:  # captured and asserted on the main thread
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        self.assertEqual(errors, [])
        self.assertTrue(all(not t.is_alive() for t in threads))
        valid_states = {pf.IDLE, pf.ARMED, pf.ENROLLED, pf.FOLLOWING, pf.HOLD,
                        pf.CANCEL_MANUAL, pf.CANCEL_TOO_CLOSE, pf.CANCEL_LOST,
                        pf.CANCEL_AMBIGUOUS, pf.CANCEL_FAR, pf.CANCEL_STALE, pf.CANCEL_BLOCKED}
        self.assertIn(core.state, valid_states)
        seqs = [g.seq for g in popped]
        self.assertEqual(len(seqs), len(set(seqs)), "a shadow goal must be popped at most once")
        self.assertLessEqual(len(popped), core.would_be_goal_count)

    def test_map_small_negative_clock_jitter_is_clamped(self):
        core = pf.PersonFollowCore(pf.PersonFollowConfig(enabled=True, dry_run=True))
        self.assertTrue(core.on_map_cloud(100.0, "map", FAR_MAP))
        self.assertIsNone(core._map_ready(99.997))       # -3 ms: clamp to zero
        self.assertEqual(core.map_age_ms, 0.0)
        core.status_dict(99.997)
        self.assertEqual(core.map_age_ms, 0.0)
        self.assertEqual(core._map_ready(99.990), "MAP_STALE")  # -10 ms: still fail-closed

    def test_missing_target_clears_pending_eval(self):
        sim = Sim()
        enroll(sim)
        core = sim.core
        self.assertGreater(len(core.pop_shadow_goals()), 0)
        last_odom = core._odom_history[-1].stamp_s
        stamp = last_odom + 0.005  # target frame has no upper odom bracket yet
        core.on_map_cloud(stamp, "map", FAR_MAP)
        core.on_tracks([obs(1, 3.0, 0.0)], "base_link", stamp, stamp)
        self.assertEqual(core.state_reason, "WAITING_FOR_ODOM")
        self.assertIsNotNone(core._pending_eval)

        t_missing = stamp + 0.05
        core.on_map_cloud(t_missing, "map", FAR_MAP)
        core.on_tracks([], "base_link", t_missing, t_missing)
        self.assertEqual(core.state, pf.HOLD)
        self.assertEqual(core.state_reason, "LOST_PENDING")
        self.assertIsNone(core._pending_eval)

        # Now the old N-frame upper bracket arrives.  It must not resurrect the
        # deferred target or produce the old frame's goal.
        upper = pf.OdomSample.from_xy_yaw(stamp + 0.01, 0.0, 0.0, 0.0)
        self.assertTrue(core.on_odom(upper, now_s=stamp + 0.06))
        self.assertEqual(core.state_reason, "LOST_PENDING")
        core.tick(stamp + 0.06)
        self.assertEqual(core.state, pf.HOLD)
        self.assertEqual(core.state_reason, "LOST_PENDING")
        self.assertEqual(core.pop_shadow_goals(), [])

    def test_closed_odom_bracket_failures_hold_invalid_and_time_out(self):
        cases = (
            ("NEAREST_LIMIT", (101.0, 101.12), 101.06),
            ("BRACKET_LIMIT", (101.0, 101.23), 101.03),
        )
        for expected_reason, history, stamp in cases:
            with self.subTest(reason=expected_reason):
                sim = Sim()
                enroll(sim)
                core = sim.core
                core.pop_shadow_goals()
                core._odom_history = [
                    pf.OdomSample.from_xy_yaw(s, 0.0, 0.0, 0.0) for s in history]
                core.on_map_cloud(stamp, "map", FAR_MAP)
                core.on_tracks([obs(1, 2.0, 0.0)], "base_link", stamp, stamp)
                self.assertEqual(core._odom_failure_reason, expected_reason)
                self.assertEqual(core.state, pf.HOLD)
                self.assertEqual(core.state_reason, "ODOM_BRACKET_INVALID")
                self.assertIsNone(core._pending_eval)
                self.assertEqual(core.odom_reject_count, 1)
                self.assertEqual(core.pop_shadow_goals(), [])
                status = core.status_dict(stamp)
                self.assertEqual(status["odom_reject_count"], 1)
                core.tick(stamp + 0.251)
                self.assertEqual(core.state, pf.CANCEL_STALE)

    def test_blocked_backoff_m_is_goal_offset_delta(self):
        sim = Sim()
        enroll(sim)
        sim.core.pop_shadow_goals()
        sim.feed(101.05, [obs(1, 3.0, 0.0)], map_points=[(1.5, 0.1)])
        core = sim.core
        self.assertEqual(core.state, pf.FOLLOWING)
        backoff = core.blocked_backoff
        self.assertIsNotNone(backoff)
        s_used = backoff["distance_from_person_m"]
        self.assertGreater(s_used, sim.cfg.goal_offset_m)
        self.assertAlmostEqual(core.blocked_backoff_m, s_used - sim.cfg.goal_offset_m, places=9)
        self.assertAlmostEqual(backoff["distance_from_robot_m"], core.d_person_m - s_used, places=9)

    def test_clearance_numpy_python_equivalence_and_invalid_inputs(self):
        points = [(0.3, 0.4), (1.0, 1.0), (-0.2, 0.5)]
        py_value = pf._clearance_python(points, 0.0, 0.0)
        self.assertAlmostEqual(py_value, 0.5, places=9)
        core = pf.PersonFollowCore(pf.PersonFollowConfig(enabled=True, dry_run=True))
        self.assertTrue(core.on_map_cloud(100.0, "map", points))
        self.assertAlmostEqual(core._clearance(0.0, 0.0), py_value, places=12)
        self.assertIsNone(pf._clearance_python([], 0.0, 0.0))
        bad = [(float("nan"), 1.0)]
        self.assertIsNone(pf._clearance_python(bad, 0.0, 0.0))
        empty_core = pf.PersonFollowCore(pf.PersonFollowConfig(enabled=True, dry_run=True))
        self.assertFalse(empty_core.on_map_cloud(100.0, "map", []))
        self.assertEqual(empty_core._map_invalid_reason, "EMPTY_MAP")
        nan_core = pf.PersonFollowCore(pf.PersonFollowConfig(enabled=True, dry_run=True))
        self.assertFalse(nan_core.on_map_cloud(100.0, "map", bad))
        self.assertIsNone(nan_core._map_points)
        if pf._np is None:
            self.skipTest("numpy unavailable; pure-Python fallback checked")
        np_value = pf._clearance_numpy(points, 0.0, 0.0)
        self.assertAlmostEqual(np_value, py_value, places=12)
        self.assertIsNone(pf._clearance_numpy([], 0.0, 0.0))
        self.assertIsNone(pf._clearance_numpy(bad, 0.0, 0.0))

    def test_pointcloud_xy_numpy_python_equivalence(self):
        fields = [SimpleNamespace(name=n, offset=o) for n, o in
                  (("x", 0), ("y", 4), ("z", 8), ("intensity", 12))]
        values = [(1.0, 2.0), (-3.5, 4.25), (0.0, -0.0)]
        payload = b"".join(struct.pack("<ffff", x, y, 0.25, 0.5) for x, y in values)
        msg = SimpleNamespace(fields=fields, point_step=16, width=3, height=1, data=payload)
        py_value = pf._pointcloud_xy(msg, use_numpy=False)
        np_value = pf._pointcloud_xy(msg, use_numpy=True)
        self.assertEqual(py_value, [(1.0, 2.0), (-3.5, 4.25), (0.0, 0.0)])
        self.assertEqual(np_value, py_value)

    def test_idle_and_cancel_states_skip_pointcloud_parse(self):
        original = pf._pointcloud_xy
        calls = []

        def fake_parser(msg):
            calls.append(msg)
            return []

        pf._pointcloud_xy = fake_parser
        try:
            for state in (pf.IDLE,) + pf.CANCEL_STATES:
                self.assertIsNone(pf._pointcloud_xy_for_state(state, "fake"))
            self.assertEqual(calls, [])
            for state in (pf.ARMED,) + pf.LOCKED_STATES:
                self.assertEqual(pf._pointcloud_xy_for_state(state, "fake"), [])
            self.assertEqual(len(calls), 1 + len(pf.LOCKED_STATES))
        finally:
            pf._pointcloud_xy = original

    def test_auto_rearm_after_lost_disabled_by_default(self):
        sim = Sim()
        enroll(sim)
        sim.feed(101.1, [])
        sim.feed(101.45, [])
        self.assertEqual(sim.core.state, pf.CANCEL_LOST)
        self.assertFalse(sim.core.status_dict(101.45)["auto_rearm_after_lost"])
        sim.core.tick(103.0)
        sim.feed(103.1, [obs(2, 1.8, 0.0)])
        self.assertEqual(sim.core.state, pf.CANCEL_LOST)

    def test_auto_rearm_after_lost_rearms_after_delay_and_relocks_safely(self):
        sim = Sim(
            lost_timeout_s=1.5, counterfactual_lost_timeout_s=2.0,
            auto_rearm_after_lost=True, auto_rearm_delay_s=0.5,
            confirm_duration_s=0.8, enroll_x_max_m=2.6, enroll_y_abs_max_m=0.7,
            too_close_m=0.8, hold_max_m=1.2, goal_offset_m=1.0,
            fallback_min_person_distance_m=0.9, min_goal_from_robot_m=0.65,
        )
        for i in range(10):
            sim.feed(100.0 + i * 0.1, [obs(1, 2.0, 0.0)])
        self.assertEqual(sim.core.state, pf.FOLLOWING)
        sim.core.pop_shadow_goals()

        # Brief occlusion (< 1.5 s) stays LOST_PENDING and recovers seamlessly.
        sim.feed(101.0, [])
        sim.feed(102.2, [])
        self.assertEqual(sim.core.state, pf.HOLD)
        self.assertEqual(sim.core.state_reason, "LOST_PENDING")
        sim.feed(102.3, [obs(1, 2.2, 0.0)])
        self.assertEqual(sim.core.state, pf.FOLLOWING)

        # True loss (>= 1.5 s) enters CANCEL_LOST first (so bridge stops).
        sim.feed(102.4, [])
        sim.feed(103.95, [])
        self.assertEqual(sim.core.state, pf.CANCEL_LOST)
        # Before auto_rearm_delay_s (0.5 s), must remain CANCEL_LOST.
        sim.core.tick(104.35)
        self.assertEqual(sim.core.state, pf.CANCEL_LOST)
        # After >= 0.5 s delay, transitions to ARMED automatically.
        sim.core.tick(104.50)
        self.assertEqual(sim.core.state, pf.ARMED)
        self.assertEqual(sim.core.state_reason, "AUTO_REARM_AFTER_LOST")
        self.assertIsNone(sim.core.locked_id)

        # Second person within ambiguity radius blocks automatic re-lock.
        for i in range(10):
            sim.feed(104.6 + i * 0.1, [obs(2, 2.2, 0.0), obs(3, 2.2, 0.4)])
        self.assertEqual(sim.core.state, pf.ARMED)

        # Once single unambiguous person returns in front, re-locks and resumes.
        for i in range(10):
            sim.feed(105.7 + i * 0.1, [obs(2, 2.2, 0.0)])
        self.assertEqual(sim.core.state, pf.FOLLOWING)
        self.assertEqual(sim.core.locked_id, 2)
        self.assertTrue(len(sim.core.pop_shadow_goals()) >= 1)

    def test_auto_rearm_never_overrides_manual_cancel_disarm_or_safety_cancels(self):
        kw = dict(
            lost_timeout_s=1.5, counterfactual_lost_timeout_s=2.0,
            auto_rearm_after_lost=True, auto_rearm_delay_s=0.2,
        )
        # 1) Manual cancel stays latched.
        sim = Sim(**kw)
        enroll(sim)
        self.assertEqual(sim.core.on_command("cancel", 101.1), "ACCEPTED")
        self.assertEqual(sim.core.state, pf.CANCEL_MANUAL)
        sim.core.tick(105.0)
        sim.feed(105.1, [obs(1, 1.8, 0.0)])
        self.assertEqual(sim.core.state, pf.CANCEL_MANUAL)

        # 2) Disarm (IDLE) stays IDLE.
        sim2 = Sim(**kw)
        enroll(sim2)
        self.assertEqual(sim2.core.on_command("disarm", 101.1), "ACCEPTED")
        self.assertEqual(sim2.core.state, pf.IDLE)
        sim2.core.tick(105.0)
        sim2.feed(105.1, [obs(1, 1.8, 0.0)])
        self.assertEqual(sim2.core.state, pf.IDLE)

        # 3) Ambiguity cancel stays latched.
        sim3 = Sim(**kw)
        enroll(sim3)
        sim3.feed(101.1, [obs(1, 2.0, 0.0), obs(2, 2.0, 0.3)])
        self.assertEqual(sim3.core.state, pf.CANCEL_AMBIGUOUS)
        sim3.core.tick(105.0)
        sim3.feed(105.1, [obs(1, 1.8, 0.0)])
        self.assertEqual(sim3.core.state, pf.CANCEL_AMBIGUOUS)

        # 4) Too-close cancel stays latched.
        sim4 = Sim(**kw)
        enroll(sim4)
        sim4.feed(101.1, [obs(1, 0.8, 0.0)])
        self.assertEqual(sim4.core.state, pf.CANCEL_TOO_CLOSE)
        sim4.core.tick(105.0)
        sim4.feed(105.1, [obs(1, 1.8, 0.0)])
        self.assertEqual(sim4.core.state, pf.CANCEL_TOO_CLOSE)

    def test_lateral_fallback_finds_clear_spot_beside_chair(self):
        sim = Sim(
            too_close_m=0.8, hold_max_m=1.2, goal_offset_m=1.0,
            fallback_min_person_distance_m=0.9, min_goal_from_robot_m=0.65,
            lateral_fallback_enabled=True, blocked_hold_instead_of_cancel=True,
        )
        enroll(sim)
        sim.core.pop_shadow_goals()
        # Chair sits squarely along the entire straight line between robot (0,0)
        # and person (2.9, 0), blocking every straight-line backoff point.
        chair_pts = [(x * 0.15, 0.0) for x in range(3, 18)]
        sim.feed(102.5, [obs(1, 2.9, 0.0)], map_points=chair_pts)
        self.assertEqual(sim.core.state, pf.FOLLOWING)
        self.assertIsNotNone(sim.core.blocked_backoff)
        self.assertNotEqual(sim.core.blocked_backoff["lateral_deg"], 0.0)
        self.assertGreaterEqual(sim.core.map_clearance_m, sim.cfg.min_clearance_m)
        goals = sim.core.pop_shadow_goals()
        self.assertEqual(len(goals), 1)
        self.assertGreaterEqual(math.hypot(goals[0].x_m, goals[0].y_m), 0.65)

    def test_blocked_hold_instead_of_cancel_keeps_lock_and_resumes(self):
        sim = Sim(
            too_close_m=0.8, hold_max_m=1.2, goal_offset_m=1.0,
            fallback_min_person_distance_m=0.9, min_goal_from_robot_m=0.65,
            lateral_fallback_enabled=True, blocked_hold_instead_of_cancel=True,
        )
        enroll(sim)
        sim.core.pop_shadow_goals()
        # Ring of obstacles completely surrounds the person at standoff radius.
        ring = [(1.8 + 1.0 * math.cos(math.radians(a)), 1.0 * math.sin(math.radians(a)))
                for a in range(0, 360, 10)]
        ring += [(x * 0.1, 0.0) for x in range(4, 15)]
        sim.feed(101.5, [obs(1, 1.8, 0.0)], map_points=ring)
        self.assertEqual(sim.core.state, pf.HOLD)
        self.assertEqual(sim.core.state_reason, "TARGET_BLOCKED")
        self.assertEqual(sim.core.locked_id, 1)
        self.assertEqual(sim.core.pop_shadow_goals(), [])
        # Once the person steps past the obstacle (>1.0 m displacement), resumes.
        sim.feed(102.6, [obs(1, 3.0, 0.0)], map_points=FAR_MAP)
        self.assertEqual(sim.core.state, pf.FOLLOWING)
        self.assertEqual(len(sim.core.pop_shadow_goals()), 1)

    def test_trail_disabled_by_default_preserves_line_mode(self):
        sim = Sim()
        enroll(sim)
        status = sim.core.status_dict(101.1)
        self.assertFalse(status["trail_following_enabled"])
        self.assertEqual(status["trail_point_count"], 0)
        self.assertEqual(status["goal_selection_mode"], "line")

    def test_trail_l_shape_corner_avoids_inner_chair_and_aligns_tangent(self):
        sim = Sim(
            too_close_m=0.8, hold_max_m=1.2, goal_offset_m=1.0,
            fallback_min_person_distance_m=0.9, goal_min_displacement_m=0.4,
            goal_min_interval_s=0.1, min_goal_from_robot_m=0.65,
            trail_following_enabled=True, blocked_hold_instead_of_cancel=True,
        )
        enroll(sim)
        sim.core.pop_shadow_goals()
        # Chair sits squarely in the inner corner between robot (0,0) and
        # the person's final position (2.4, 1.4).
        inner_chair = [(1.4, 0.7), (1.5, 0.8), (1.6, 0.9)]
        # Walk an L-shape around the chair: (1.8,0) -> (2.4,0) -> (2.4,1.4)
        waypoints = [
            (1.95, 0.0), (2.10, 0.0), (2.25, 0.0), (2.40, 0.0),
            (2.40, 0.20), (2.40, 0.40), (2.40, 0.60), (2.40, 0.80),
            (2.40, 1.00), (2.40, 1.20), (2.40, 1.40),
        ]
        t = 101.2
        for x, y in waypoints:
            sim.feed(t, [obs(1, x, y)], map_points=inner_chair)
            t += 0.2
        self.assertEqual(sim.core.state, pf.FOLLOWING)
        self.assertEqual(sim.core.goal_selection_mode, "trail")
        goals = sim.core.pop_shadow_goals()
        self.assertGreaterEqual(len(goals), 1)
        last = goals[-1]
        # Backtracking 1.0 m from (2.4, 1.4) along the L-trail lands at (2.4, 0.4)
        # with tangent pointing +Y (+pi/2), cleanly clear of the inner chair.
        self.assertAlmostEqual(last.x_m, 2.4, delta=0.05)
        self.assertAlmostEqual(last.y_m, 0.4, delta=0.05)
        self.assertAlmostEqual(last.yaw_rad, math.pi / 2.0, delta=0.15)
        status = sim.core.status_dict(t)
        self.assertGreaterEqual(status["trail_point_count"], 5)
        self.assertGreaterEqual(len(status["trail_polyline_xy"]), 5)

    def test_trail_flyer_gate_blocks_single_spike_and_confirms_two_frames(self):
        sim = Sim(
            too_close_m=0.8, hold_max_m=1.2, goal_offset_m=1.0,
            trail_following_enabled=True,
        )
        enroll(sim)
        # Advance smoothly to (2.0, 0.0).
        sim.feed(101.3, [obs(1, 2.0, 0.0)])
        tail_before = sim.core._trail[-1]
        self.assertAlmostEqual(tail_before.x_m, 2.0, places=3)

        # Single-frame depth spike (+1.2 m jump to 3.2 m) must be rejected.
        sim.feed(101.4, [obs(1, 3.2, 0.0)])
        self.assertEqual(sim.core.trail_flyer_reject_count, 1)
        self.assertAlmostEqual(sim.core._trail[-1].x_m, 2.0, places=3)

        # Normal reading next frame clears suspect without corrupting trail.
        sim.feed(101.6, [obs(1, 2.15, 0.0)])
        self.assertAlmostEqual(sim.core._trail[-1].x_m, 2.15, places=3)

        # Two consecutive frames at a real fast relocation confirm entry.
        sim.feed(101.8, [obs(1, 3.0, 0.0)])
        self.assertEqual(sim.core.trail_flyer_reject_count, 2)
        self.assertAlmostEqual(sim.core._trail[-1].x_m, 2.15, places=3)
        sim.feed(101.9, [obs(1, 3.05, 0.0)])
        self.assertAlmostEqual(sim.core._trail[-1].x_m, 3.05, places=3)

    def test_trail_resets_on_odom_relocalization_jump(self):
        sim = Sim(
            too_close_m=0.8, hold_max_m=1.2, goal_offset_m=1.0,
            trail_following_enabled=True,
        )
        enroll(sim)
        sim.feed(101.2, [obs(1, 2.2, 0.0)])
        sim.feed(101.4, [obs(1, 2.4, 0.0)])
        self.assertGreaterEqual(len(sim.core._trail), 3)
        # Simulate a > 0.15 m relocalization odom jump within 0.2 s.
        sim.add_odom_to(101.6, x=0.5, y=0.0)
        sim.core.on_map_cloud(101.6, "map", FAR_MAP)
        sim.core.on_tracks([obs(1, 2.0, 0.0)], "base_link", 101.6, 101.6)
        self.assertEqual(sim.core.trail_odom_reset_count, 1)
        self.assertEqual(len(sim.core._trail), 1)
        self.assertAlmostEqual(sim.core._trail[0].x_m, 2.5, places=3)

    def test_trail_loop_pruning_and_no_cross_person_and_distance_priority(self):
        sim = Sim(
            too_close_m=0.8, hold_max_m=1.2, goal_offset_m=1.0,
            trail_following_enabled=True,
        )
        enroll(sim)
        # Walk out from 2.0 -> 2.8 m, then walk straight back to 1.9 m.
        t = 101.2
        for x in (2.2, 2.4, 2.6, 2.8, 2.5, 2.2, 1.9):
            sim.feed(t, [obs(1, x, 0.0)])
            t += 0.3
        self.assertGreaterEqual(sim.core.trail_loop_prune_count, 1)
        # Every remaining trail point must have x <= 2.1 (pruned the 2.2..2.8 loop).
        self.assertLessEqual(max(p.x_m for p in sim.core._trail), 2.1)

        # Safety distance priority: d <= hold_max_m triggers DISTANCE_HOLD first.
        sim.feed(t + 0.2, [obs(1, 1.15, 0.0)])
        self.assertEqual(sim.core.state, pf.HOLD)
        self.assertEqual(sim.core.state_reason, "DISTANCE_HOLD")

        # Direct unit check of the no-cross-person segment helper.
        self.assertTrue(pf._segment_point_distance(0.0, 0.0, 2.0, 0.0, 1.2, 0.1) < 0.8)
        self.assertFalse(pf._segment_point_distance(0.0, 0.0, 1.0, 0.0, 2.0, 0.0) < 0.8)

    def test_trail_blocked_falls_back_along_trail_or_holds_target_blocked(self):
        sim = Sim(
            too_close_m=0.8, hold_max_m=1.2, goal_offset_m=1.0,
            fallback_min_person_distance_m=0.9, min_goal_from_robot_m=0.65,
            trail_following_enabled=True, lateral_fallback_enabled=True,
            blocked_hold_instead_of_cancel=True,
        )
        enroll(sim, x=1.6)
        sim.core.pop_shadow_goals()
        t = 101.2
        for x in (1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.2):
            sim.feed(t, [obs(1, x, 0.0)])
            t += 0.3
        # Place a newly moved obstacle right on the 1.0 m trail spot (2.2, 0.0).
        # Trail fallback steps back along the trail (1.6..2.2) to ~1.92 m.
        sim.feed(t + 0.3, [obs(1, 3.2, 0.0)], map_points=[(2.2, 0.0)])
        self.assertEqual(sim.core.state, pf.FOLLOWING)
        self.assertEqual(sim.core.goal_selection_mode, "trail_fallback")
        self.assertGreaterEqual(sim.core.map_clearance_m, sim.cfg.min_clearance_m)
        self.assertLess(sim.core.blocked_backoff["fallback_x"], 2.0)

        # If obstacles saturate both trail and surrounding arc, enter non-latched HOLD.
        wall = [(x * 0.1, y * 0.1) for x in range(5, 36, 2) for y in range(-15, 16, 2)]
        sim.feed(t + 0.6, [obs(1, 3.2, 0.0)], map_points=wall)
        self.assertEqual(sim.core.state, pf.HOLD)
        self.assertEqual(sim.core.state_reason, "TARGET_BLOCKED")
        self.assertEqual(sim.core.locked_id, 1)

    def test_task030_1_p1_cruising_odom_does_not_false_reset_trail(self):
        sim = Sim(
            too_close_m=0.8, hold_max_m=1.2, goal_offset_m=1.0,
            trail_following_enabled=True,
        )
        enroll(sim)
        sim.feed(101.2, [obs(1, 2.2, 0.0)])
        sim.feed(101.4, [obs(1, 2.4, 0.0)])
        # Normal 0.70 m/s cruise across a 0.30 s gap moves 0.21 m (> 0.15 m),
        # which must NOT trigger a false relocalization trail reset.
        sim.add_odom_to(101.7, x=0.21, y=0.0)
        sim.core.on_map_cloud(101.7, "map", FAR_MAP)
        sim.core.on_tracks([obs(1, 2.4, 0.0)], "base_link", 101.7, 101.7)
        self.assertEqual(sim.core.trail_odom_reset_count, 0)
        self.assertGreaterEqual(len(sim.core._trail), 3)

    def test_task030_1_p1_flyer_never_leaks_to_line_mode_or_after_pause(self):
        sim = Sim(
            too_close_m=0.8, hold_max_m=1.2, goal_offset_m=1.0,
            goal_min_displacement_m=0.3, goal_min_interval_s=0.1,
            trail_following_enabled=True,
        )
        enroll(sim)
        sim.core.pop_shadow_goals()
        # Stand still for 1.2 s so tail.stamp_s is old, then inject a 0.55 m
        # 1-frame spike (0.55 m in 0.05 s = 11 m/s > 2.5 m/s!).
        t = 101.2
        for _ in range(12):
            sim.feed(t, [obs(1, 2.0, 0.0)])
            t += 0.1
        sim.core.pop_shadow_goals()
        sim.feed(t + 0.05, [obs(1, 2.55, 0.0)])
        self.assertGreaterEqual(sim.core.trail_flyer_reject_count, 1)
        # Trail is short (<1.0 m), and rejected spike must NOT leak to line mode!
        self.assertEqual(sim.core.state, pf.HOLD)
        self.assertEqual(sim.core.state_reason, "TARGET_BLOCKED")
        self.assertEqual(sim.core.pop_shadow_goals(), [])

    def test_task030_1_p1_cross_person_core_emits_stopping_distance_hold(self):
        # Validate config rejects goal_offset_m < too_close_m when trail enabled.
        with self.assertRaises(ValueError):
            pf.PersonFollowConfig(
                enabled=True, dry_run=True, trail_following_enabled=True,
                too_close_m=1.0, hold_max_m=1.2, goal_offset_m=0.9,
            ).validate()

        sim = Sim(
            too_close_m=0.8, hold_max_m=1.2, goal_offset_m=1.0,
            trail_following_enabled=True,
        )
        enroll(sim)
        # Walk out along +X, then sidestep and walk back so a trail point stays
        # beyond the person on the robot->target chord.
        t = 101.2
        for x, y in ((2.3, 0.0), (2.6, 0.0), (2.9, 0.0), (3.1, 0.4), (2.8, 0.9), (2.2, 0.9), (1.5, 0.4)):
            sim.feed(t, [obs(1, x, y)])
            t += 0.3
        # Force robot=(0,0), person=(1.4,0.0) while trail tail lies past person
        # at (2.8, 0.0) -> sampled target (1.8, 0.0) puts person directly on
        # robot->target chord (< too_close_m) and MUST trigger DISTANCE_HOLD!
        sim.core._trail = [
            pf.TrailPoint(t, 1.5, 0.0),
            pf.TrailPoint(t + 0.1, 2.1, 0.0),
            pf.TrailPoint(t + 0.2, 2.8, 0.0),
        ]
        sim.core._last_obs_map = (t + 0.2, 1.4, 0.0)
        sim.feed(t + 0.3, [obs(1, 1.4, 0.0)])
        self.assertEqual(sim.core.state, pf.HOLD)
        self.assertEqual(sim.core.state_reason, "DISTANCE_HOLD")

    def test_task030_1_p2_trail_to_target_xy_ends_at_target_not_person(self):
        sim = Sim(
            too_close_m=0.8, hold_max_m=1.2, goal_offset_m=1.0,
            goal_min_displacement_m=0.3, goal_min_interval_s=0.1,
            trail_following_enabled=True,
        )
        enroll(sim, x=1.6)
        t = 101.2
        for x in (1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0):
            sim.feed(t, [obs(1, x, 0.0)])
            t += 0.25
        status = sim.core.status_dict(t)
        poly = status["trail_to_target_xy"]
        self.assertGreaterEqual(len(poly), 2)
        # Starts at robot (0,0) and ends at target (2.0, 0.0), NOT person (3.0, 0.0).
        self.assertAlmostEqual(poly[0][0], 0.0, delta=0.05)
        self.assertAlmostEqual(poly[-1][0], 2.0, delta=0.05)

    def test_task030_1_p2_blocked_trail_plus_spike_never_leaks_to_line_mode(self):
        sim = Sim(
            too_close_m=0.8, hold_max_m=1.2, goal_offset_m=1.0,
            goal_min_displacement_m=0.3, goal_min_interval_s=0.1,
            trail_following_enabled=True,
        )
        enroll(sim, x=1.6)
        t = 101.2
        for x in (1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0):
            sim.feed(t, [obs(1, x, 0.0)])
            t += 0.25
        sim.core.pop_shadow_goals()
        # Saturate the trail corridor (0.8..2.6, y=0) with obstacles while
        # simultaneously feeding a depth spike to (2.8, 1.2) (d=3.05 m <= 3.5 m,
        # jump 1.22 m > 0.60 m) whose line-mode target (1.88, 0.81) would be in
        # open space. Must HOLD(TARGET_BLOCKED), never leak to line mode!
        trail_wall = [(x * 0.1, 0.0) for x in range(8, 28, 2)]
        sim.feed(t - 0.20, [obs(1, 2.8, 1.2)], map_points=trail_wall)
        self.assertGreaterEqual(sim.core.trail_flyer_reject_count, 1)
        self.assertEqual(sim.core.state, pf.HOLD)
        self.assertEqual(sim.core.state_reason, "TARGET_BLOCKED")
        self.assertEqual(sim.core.pop_shadow_goals(), [])

    def test_trail_accepts_person_with_own_lidar_points_in_map_cloud(self):
        """Live /map_pointcloud always contains the person's own LiDAR returns."""
        sim = Sim(
            too_close_m=0.8, hold_max_m=1.2, goal_offset_m=1.0,
            goal_min_displacement_m=0.3, goal_min_interval_s=0.1,
            trail_following_enabled=True,
        )
        enroll(sim, x=1.8)
        t = 101.2
        for x in (2.0, 2.2, 2.4, 2.6, 2.8, 3.0):
            # Include live LiDAR hits directly on the person's own legs at (x, 0).
            person_cloud = [(x, 0.0), (x + 0.05, 0.04), (x - 0.04, -0.05)]
            sim.feed(t, [obs(1, x, 0.0)], map_points=person_cloud)
            t += 0.25
        self.assertEqual(sim.core.state, pf.FOLLOWING)
        self.assertEqual(sim.core.goal_selection_mode, "trail")
        self.assertGreaterEqual(len(sim.core._trail), 5)
        self.assertGreaterEqual(len(sim.core.pop_shadow_goals()), 1)


class CornerCoastingTests(unittest.TestCase):
    """TASK-032 (PROP-005 Stage C): bounded corner coasting & anti-oncoming re-capture."""

    def _walk_corner_trail(self, *, spatial_reacq=False, corner_enabled=True, max_dist_m=1.4):
        sim = Sim(
            too_close_m=0.8, hold_max_m=1.2, goal_offset_m=1.0,
            goal_min_displacement_m=0.25, goal_min_interval_s=0.1,
            lost_timeout_s=1.5, counterfactual_lost_timeout_s=2.0,
            trail_following_enabled=True,
            corner_coasting_enabled=corner_enabled,
            corner_coast_max_dist_m=max_dist_m,
            coast_spatial_reacquire_enabled=spatial_reacq,
        )
        enroll(sim, x=1.5)
        # Robot advances to (0.8, 0.0) as person walks forward & turns left (+Y),
        # leaving real frozen trail points within 1.4 m ahead of the robot.
        t = 101.2
        steps = [
            (0.15, 1.6, 0.0), (0.30, 1.8, 0.1), (0.45, 1.9, 0.35),
            (0.60, 1.9, 0.70), (0.75, 1.9, 1.05), (0.80, 1.9, 1.35),
        ]
        for rx, px, py in steps:
            sim.add_odom_to(t, x=rx, y=0.0)
            sim.core.on_map_cloud(t, "map", FAR_MAP)
            sim.core.on_tracks([obs(1, px - rx, py)], "base_link", t, t)
            t += 0.20
        sim.core.pop_shadow_goals()
        return sim, t

    def test_default_disabled_and_center_loss_never_coasts(self):
        # 1) Default corner_coasting_enabled=False -> stays LOST_PENDING, never COASTING_CORNER.
        sim_off, t = self._walk_corner_trail(corner_enabled=False)
        sim_off.feed(t, [])
        sim_off.feed(t + 0.30, [])
        self.assertEqual(sim_off.core.state, pf.HOLD)
        self.assertEqual(sim_off.core.state_reason, "LOST_PENDING")
        self.assertEqual(sim_off.core.corner_coast_enter_count, 0)

        # 2) Enabled, but person disappears straight ahead (bearing 0 deg < 20 deg) -> NO coast!
        sim_ctr = Sim(
            too_close_m=0.8, hold_max_m=1.2, goal_offset_m=1.0,
            lost_timeout_s=1.5, counterfactual_lost_timeout_s=2.0,
            trail_following_enabled=True, corner_coasting_enabled=True,
        )
        enroll(sim_ctr, x=1.6)
        t2 = 101.2
        for x in (1.8, 2.0, 2.2, 2.4):
            sim_ctr.feed(t2, [obs(1, x, 0.0)])
            t2 += 0.2
        sim_ctr.feed(t2, [])
        sim_ctr.feed(t2 + 0.30, [])
        self.assertEqual(sim_ctr.core.state, pf.HOLD)
        self.assertEqual(sim_ctr.core.state_reason, "LOST_PENDING")
        self.assertEqual(sim_ctr.core.corner_coast_enter_count, 0)

    def test_edge_exit_enters_coast_non_stacking_and_hard_timeout_cancels(self):
        sim, t = self._walk_corner_trail(corner_enabled=True)
        # Missing at t -> LOST_PENDING; at t+0.26 (>= 0.25 s) -> COASTING_CORNER (replaces 1.5 s wait).
        sim.feed(t, [])
        self.assertEqual(sim.core.state, pf.HOLD)
        sim.feed(t + 0.26, [])
        self.assertEqual(sim.core.state, pf.COASTING_CORNER)
        self.assertEqual(sim.core.state_reason, "CORNER_TRAIL_COASTING")
        self.assertEqual(sim.core.corner_coast_enter_count, 1)
        # Target must lie strictly on frozen trail (zero extrapolation beyond (1.9, 1.35)).
        goals = sim.core.pop_shadow_goals()
        self.assertGreaterEqual(len(goals), 1)
        self.assertLessEqual(goals[-1].x_m, 1.91)
        self.assertLessEqual(goals[-1].y_m, 1.36)
        # Non-stacking hard duration budget: measured from initial loss `t`, NOT t+0.26!
        # Feed frames up to t + 2.40 -> still coasting; at t + 2.55 (> 2.5 s from t) -> CANCEL_LOST!
        cur = t + 0.45
        while cur <= t + 2.40:
            sim.feed(cur, [])
            self.assertEqual(sim.core.state, pf.COASTING_CORNER)
            cur += 0.20
        sim.feed(t + 2.55, [])
        self.assertEqual(sim.core.state, pf.CANCEL_LOST)
        self.assertEqual(sim.core.state_reason, "CORNER_COAST_TIMEOUT")

    def test_coast_max_distance_cancels_lost(self):
        sim, t = self._walk_corner_trail(corner_enabled=True, max_dist_m=1.0)
        sim.feed(t, [])
        sim.feed(t + 0.26, [])
        self.assertEqual(sim.core.state, pf.COASTING_CORNER)
        # Advance robot > 1.0 m via odom alone (even with no camera frames arriving)
        # -> hard CANCEL_LOST(CORNER_COAST_MAX_DIST) from odom/budget watchdog.
        for i in range(1, 22):
            dt = 0.26 + i * 0.06
            sim.add_odom_to(t + dt, x=0.8 + i * 0.06, y=0.0)
            if sim.core.state == pf.CANCEL_LOST:
                break
        self.assertEqual(sim.core.state, pf.CANCEL_LOST)
        self.assertEqual(sim.core.state_reason, "CORNER_COAST_MAX_DIST")

    def test_same_id_recapture_resumes_following(self):
        sim, t = self._walk_corner_trail(corner_enabled=True)
        sim.feed(t, [])
        sim.feed(t + 0.26, [])
        self.assertEqual(sim.core.state, pf.COASTING_CORNER)
        # Original locked_id=1 reappears -> immediately resumes FOLLOWING.
        sim.feed(t + 0.45, [obs(1, 1.1, 1.4)])
        self.assertEqual(sim.core.state, pf.FOLLOWING)
        self.assertEqual(sim.core.corner_recapture_same_id_count, 1)

    def test_cross_id_recapture_rejects_oncoming_passerby_and_ambiguity_but_accepts_same_dir(self):
        # 1) Oncoming passerby walking toward robot opposite to trail tail (+Y) is REJECTED
        #    AND blacklisted for the rest of the coast window even if they slow down!
        sim, t = self._walk_corner_trail(spatial_reacq=True)
        sim.feed(t, [])
        sim.feed(t + 0.26, [])
        self.assertEqual(sim.core.state, pf.COASTING_CORNER)
        # Robot is at (0.8, 0.0); trail tail is (1.9, 1.35) with tangent ~+Y.
        sim.feed(t + 0.40, [obs(99, 1.1, 1.55)])
        sim.feed(t + 0.50, [obs(99, 0.8, 1.35)])
        sim.feed(t + 0.60, [obs(99, 0.5, 1.15)])
        self.assertEqual(sim.core.state, pf.COASTING_CORNER)
        self.assertEqual(sim.core.locked_id, 1)
        self.assertGreaterEqual(sim.core.corner_oncoming_reject_count, 1)
        self.assertEqual(sim.core.corner_recapture_cross_id_count, 0)
        # Same oncoming ID=99 slows down -> STILL rejected (blacklisted)!
        for dt, bx, by in ((0.70, 1.1, 1.35), (0.80, 1.1, 1.40), (0.90, 1.1, 1.45)):
            sim.feed(t + dt, [obs(99, bx, by)])
        self.assertEqual(sim.core.state, pf.COASTING_CORNER)
        self.assertEqual(sim.core.locked_id, 1)

        # 2) Two people in view -> immediate CANCEL_AMBIGUOUS!
        sim.feed(t + 1.00, [obs(99, 1.0, 1.3), obs(100, 1.2, 1.4)])
        self.assertEqual(sim.core.state, pf.CANCEL_AMBIGUOUS)
        self.assertEqual(sim.core.state_reason, "CORNER_COAST_AMBIGUOUS")

        # 3) Empty gap frame resets confirmation streak (P1-2); duplicate stamp ignored.
        sim_gap, tg = self._walk_corner_trail(spatial_reacq=True)
        sim_gap.feed(tg, [])
        sim_gap.feed(tg + 0.26, [])
        sim_gap.feed(tg + 0.40, [obs(88, 1.1, 1.40)])
        sim_gap.feed(tg + 0.50, [])  # empty frame MUST break streak!
        sim_gap.feed(tg + 0.60, [obs(88, 1.1, 1.50)])
        sim_gap.feed(tg + 0.70, [obs(88, 1.1, 1.60)])
        self.assertEqual(sim_gap.core.state, pf.COASTING_CORNER)
        self.assertEqual(sim_gap.core.locked_id, 1)
        # Third consecutive frame (0.60, 0.70, 0.80, span 0.20 s) succeeds!
        sim_gap.feed(tg + 0.80, [obs(88, 1.1, 1.70)])
        self.assertEqual(sim_gap.core.state, pf.FOLLOWING)
        self.assertEqual(sim_gap.core.locked_id, 88)
        self.assertEqual(sim_gap.core.corner_recapture_cross_id_count, 1)

    def test_task032_1_p0_counterexamples_all_closed(self):
        # P0-1: Entry force-emits bounded coast target even under 0.60 m / 1.0 s throttle.
        sim1 = Sim(
            too_close_m=0.8, hold_max_m=1.2, goal_offset_m=1.0,
            goal_min_displacement_m=0.60, goal_min_interval_s=1.0,
            min_goal_from_robot_m=0.65, lost_timeout_s=1.5, counterfactual_lost_timeout_s=2.0,
            trail_following_enabled=True, corner_coasting_enabled=True,
        )
        enroll(sim1, x=1.5)
        t = 101.2
        for rx, px, py in ((0.2, 1.7, 0.0), (0.4, 1.9, 0.2), (0.6, 2.0, 0.6), (0.8, 2.0, 1.0)):
            sim1.add_odom_to(t, x=rx, y=0.0)
            sim1.core.on_map_cloud(t, "map", FAR_MAP)
            sim1.core.on_tracks([obs(1, px - rx, py)], "base_link", t, t)
            t += 0.2
        sim1.core.pop_shadow_goals()
        sim1.feed(t, [])
        sim1.feed(t + 0.26, [])
        self.assertEqual(sim1.core.state, pf.COASTING_CORNER)
        self.assertEqual(len(sim1.core.pop_shadow_goals()), 1)

        # P0-2: All frozen trail points blocked -> MUST NOT synthesize outside target!
        sim2, t2 = self._walk_corner_trail(corner_enabled=True)
        sim2.feed(t2, [])
        sim2.feed(t2 + 0.26, [])
        self.assertEqual(sim2.core.state, pf.COASTING_CORNER)
        blocked_trail = [(p.x_m, p.y_m) for p in sim2.core._coast_trail]
        sim2.feed(t2 + 0.36, [], map_points=blocked_trail)
        self.assertEqual(sim2.core.state, pf.CANCEL_LOST)
        self.assertEqual(sim2.core.state_reason, "CORNER_COAST_TRAIL_EXHAUSTED")

        # P0-3: Late same-ID at +2.51 s (> 2.5 s) MUST CANCEL_LOST, NEVER recapture!
        sim3, t3 = self._walk_corner_trail(corner_enabled=True)
        sim3.feed(t3, [])
        sim3.feed(t3 + 0.26, [])
        for i in range(1, 22):
            dt = 0.30 + i * 0.10
            sim3.feed(t3 + dt, [])
            sim3.tick(t3 + dt)
        sim3.feed(t3 + 2.51, [obs(1, 1.1, 1.4)])
        self.assertEqual(sim3.core.state, pf.CANCEL_LOST)
        self.assertEqual(sim3.core.corner_recapture_same_id_count, 0)

        # P0-3: Rejected center spike cannot poison _last_target_body_xy to fake edge exit.
        sim4 = Sim(
            too_close_m=0.8, hold_max_m=1.2, goal_offset_m=1.0,
            lost_timeout_s=1.5, counterfactual_lost_timeout_s=2.0,
            trail_following_enabled=True, corner_coasting_enabled=True,
        )
        enroll(sim4, x=1.6)
        t4 = 101.2
        for x in (1.7, 1.8, 1.9):
            sim4.feed(t4, [obs(1, x, 0.0)])
            t4 += 0.2
        sim4.feed(t4, [obs(1, 1.9, 1.25)])  # rejected depth spike
        self.assertGreaterEqual(sim4.core.trail_flyer_reject_count, 1)
        sim4.feed(t4 + 0.10, [])
        sim4.feed(t4 + 0.40, [])
        self.assertNotEqual(sim4.core.state, pf.COASTING_CORNER)

        # P1-4: Weakened budgets rejected by validate().
        with self.assertRaises(ValueError):
            pf.PersonFollowConfig(enabled=True, dry_run=True, corner_coast_max_duration_s=10.0).validate()
        with self.assertRaises(ValueError):
            pf.PersonFollowConfig(enabled=True, dry_run=True, corner_coast_max_dist_m=10.0).validate()
        with self.assertRaises(ValueError):
            pf.PersonFollowConfig(enabled=True, dry_run=True, coast_reacquire_confirm_frames=2).validate()

        # P1-6: Bad frame while CANCEL_LOST does not raise NameError.
        sim3.core.on_tracks([], "wrong_frame", t3 + 2.6, t3 + 2.6)
        self.assertEqual(sim3.core.state, pf.CANCEL_LOST)

    def test_p1_5_mixed_leg_chair_wall_and_coast_segment_obstacles(self):
        # Mixed scene: live LiDAR returns on the person's own legs MUST allow trail
        # entry (trail_entry_min_clearance_m=0.0), while a chair leg near the target
        # point forces clearance backoff/hold, a wall-pulled depth spike is rejected
        # without poisoning line mode, and an obstacle appearing on the connecting
        # segment during corner coasting blocks that coast target.
        sim = Sim(
            too_close_m=0.8, hold_max_m=1.2, goal_offset_m=1.0,
            goal_min_displacement_m=0.2, goal_min_interval_s=0.1,
            min_clearance_m=0.25, lost_timeout_s=1.5, counterfactual_lost_timeout_s=2.0,
            trail_following_enabled=True, corner_coasting_enabled=True,
        )
        enroll(sim, x=1.5)
        t = 101.2
        # Chair leg at (1.9, 0.20) sits right on an intermediate trail point;
        # person's own leg points sit at (px, py) on every frame.
        chair_leg = (1.9, 0.20)
        steps = [
            (0.15, 1.6, 0.0), (0.30, 1.8, 0.05), (0.45, 1.9, 0.20),
            (0.60, 1.9, 0.55), (0.75, 1.9, 0.90), (0.80, 1.9, 1.25),
        ]
        for rx, px, py in steps:
            cloud = list(FAR_MAP) + [(px, py), (px + 0.04, py - 0.04), chair_leg]
            sim.add_odom_to(t, x=rx, y=0.0)
            sim.core.on_map_cloud(t, "map", cloud)
            sim.core.on_tracks([obs(1, px - rx, py)], "base_link", t, t)
            t += 0.20
        # Own-leg points did NOT starve the trail!
        self.assertGreaterEqual(len(sim.core._trail), 4)
        # All emitted goals stayed >= min_clearance_m (0.25 m) away from chair_leg!
        for g in sim.core.pop_shadow_goals():
            self.assertGreaterEqual(math.hypot(g.x_m - chair_leg[0], g.y_m - chair_leg[1]), 0.25 - 1e-6)

        # Single-frame wall-pulled depth spike rejected without emitting a goal.
        sim.core.on_map_cloud(t, "map", list(FAR_MAP) + [chair_leg, (3.2, 2.5)])
        sim.add_odom_to(t, x=0.80, y=0.0)
        sim.core.on_tracks([obs(1, 2.4, 2.5)], "base_link", t, t)
        self.assertGreaterEqual(sim.core.trail_flyer_reject_count, 1)
        self.assertEqual(sim.core.pop_shadow_goals(), [])

        # Enter corner coasting, then place a newly appearing obstacle right on the
        # straight connecting segment from robot (0.8, 0.0) to (1.6, 0.0) -> must
        # block selecting trail targets beyond it (or cancel if no clear target left).
        t += 0.20
        sim.feed(t, [], map_points=list(FAR_MAP) + [chair_leg])
        sim.feed(t + 0.26, [], map_points=list(FAR_MAP) + [chair_leg])
        self.assertEqual(sim.core.state, pf.COASTING_CORNER)
        # Put a barrier across x = 1.20 blocking ALL segments from (0.80, 0.0) to x >= 1.6.
        barrier = [(1.20, y * 0.15) for y in range(-2, 10)]
        sim.feed(t + 0.36, [], map_points=barrier)
        self.assertEqual(sim.core.state, pf.CANCEL_LOST)
        self.assertEqual(sim.core.state_reason, "CORNER_COAST_TRAIL_EXHAUSTED")

    def test_task032_2_ros_callbacks_publish_status_before_drain_goals_on_state_change(self):
        source = Path(pf.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        main_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        checked = set()
        for node in ast.walk(main_fn):
            if isinstance(node, ast.FunctionDef) and node.name in ("on_tracks", "on_odom", "on_timer"):
                src_seg = ast.get_source_segment(source, node) or ""
                self.assertIn("prev_seq = core.state_seq", src_seg)
                self.assertIn("if core.state_seq != prev_seq or core.has_pending_trail_goal():", src_seg)
                idx_pub = src_seg.find("publish_status(now, force=True)")
                idx_drain = src_seg.find("drain_goals()", idx_pub)
                self.assertGreater(idx_pub, 0)
                self.assertGreater(idx_drain, idx_pub)
                checked.add(node.name)
        self.assertEqual(checked, {"on_tracks", "on_odom", "on_timer"})

    def test_task032_3_mid_coast_pullback_exact_segment_clearance_and_param_bounds(self):
        # 1) Mid-coast obstacle on old coast goal forces immediate pullback (< 0.60 m
        #    displacement AND < 1.0 s interval) without being throttled.
        sim = Sim(
            too_close_m=0.8, hold_max_m=1.2, goal_offset_m=1.0,
            goal_min_displacement_m=0.60, goal_min_interval_s=1.0,
            min_goal_from_robot_m=0.65, lost_timeout_s=1.5, counterfactual_lost_timeout_s=2.0,
            trail_following_enabled=True, corner_coasting_enabled=True,
        )
        enroll(sim, x=1.5)
        t = 101.2
        steps = [
            (0.15, 1.6, 0.0), (0.30, 1.8, 0.1), (0.45, 1.9, 0.35),
            (0.60, 1.9, 0.70), (0.75, 1.9, 1.05), (0.80, 1.9, 1.35),
        ]
        for rx, px, py in steps:
            sim.add_odom_to(t, x=rx, y=0.0)
            sim.core.on_map_cloud(t, "map", FAR_MAP)
            sim.core.on_tracks([obs(1, px - rx, py)], "base_link", t, t)
            t += 0.20
        sim.core.pop_shadow_goals()
        sim.feed(t, [])
        sim.feed(t + 0.26, [])
        self.assertEqual(sim.core.state, pf.COASTING_CORNER)
        g_entry = sim.core.pop_shadow_goals()[-1]
        # 50 ms later, obstacle appears right on g_entry -> MUST force-emit pulled-back goal immediately!
        sim.feed(t + 0.31, [], map_points=[(g_entry.x_m, g_entry.y_m)])
        self.assertEqual(sim.core.state, pf.COASTING_CORNER)
        pullback_goals = sim.core.pop_shadow_goals()
        self.assertEqual(len(pullback_goals), 1)
        self.assertGreaterEqual(
            math.hypot(pullback_goals[0].x_m - g_entry.x_m, pullback_goals[0].y_m - g_entry.y_m),
            0.25 - 1e-6,
        )

        # 2) Exact continuous point-to-segment clearance catches obstacle at (1.0625, 0.24)
        #    on segment (0.8, 0) -> (1.5, 0) (which previously slipped past 0.20 m discrete sampling).
        sim.core.on_map_cloud(t + 0.36, "map", [(1.0625, 0.24)])
        self.assertFalse(sim.core._segment_clear(0.8, 0.0, 1.5, 0.0))
        sim.core.on_map_cloud(t + 0.37, "map", [(1.0625, 0.26)])
        self.assertTrue(sim.core._segment_clear(0.8, 0.0, 1.5, 0.0))

        # 3) Tightened TASK-032 parameter bounds reject weakened configs.
        for bad_kwargs in (
            dict(corner_coast_enter_s=0.01),
            dict(corner_edge_bearing_deg=15.0),
            dict(corner_coast_max_dist_m=1.50),
            dict(coast_oncoming_speed_mps=10.0),
            dict(corner_coasting_enabled=True, min_clearance_m=0.01),
        ):
            with self.assertRaises(ValueError):
                pf.PersonFollowConfig(enabled=True, dry_run=True, **bad_kwargs).validate()

    def test_task032_5_ten_hz_odom_does_not_false_cancel_stale_during_corner_coast(self):
        # Live G1 /odom is 10 Hz (100 ms) while tracked_objects_3d is 15 Hz (67 ms),
        # so track stamp can be 60-90 ms ahead of the latest healthy /odom sample.
        sim, t = self._walk_corner_trail(corner_enabled=True)
        sim.feed(t, [])
        sim.feed(t + 0.26, [])
        self.assertEqual(sim.core.state, pf.COASTING_CORNER)
        # Advance /odom only at 10 Hz while feeding 15 Hz empty tracks (dt_stamp up to 0.08 s > 0.05 s).
        last_odom_t = sim._odom_next - 0.02
        for k in range(1, 12):
            tk = t + 0.26 + k * 0.067
            if tk - last_odom_t >= 0.10:
                last_odom_t = tk - 0.075  # deliberately 75 ms behind track stamp
                sim.core.on_odom(pf.OdomSample.from_xy_yaw(last_odom_t, 0.80, 0.0, 0.0), tk)
            sim.core.on_map_cloud(tk, "map", FAR_MAP)
            sim.core.on_tracks([], "base_link", tk, tk)
            self.assertEqual(sim.core.state, pf.COASTING_CORNER)


class TrailContinuityTests(unittest.TestCase):
    def _sim(self):
        sim = Sim(too_close_m=0.8, hold_max_m=1.2, goal_offset_m=1.0,
                  fallback_min_person_distance_m=0.9, min_goal_from_robot_m=0.65,
                  goal_min_displacement_m=0.60, goal_min_interval_s=1.0,
                  trail_following_enabled=True, corner_coasting_enabled=True)
        enroll(sim)
        sim.core.pop_shadow_goals()
        return sim

    def _noisy_walk(self, obstacles=FAR_MAP):
        sim = self._sim()
        # Straight progress with lateral variation. The last metre of arc
        # ends inside the person's disk, although older safe footprints exist.
        pts = [(0.7 + i * 0.15, 0.08 * (-1)**i) for i in range(11)]
        sim.core._trail = [pf.TrailPoint(100 + i * 0.1, x, y)
                           for i, (x, y) in enumerate(pts)]
        sim.core._last_obs_map = (101., *pts[-1])
        sim.feed(101.1, [obs(1, *pts[-1])], map_points=obstacles)
        return sim

    def test_continuity_arc_shortcut_reselects_safe_trail(self):
        sim = self._noisy_walk()
        c = sim.core
        self.assertEqual(c.state, pf.FOLLOWING)
        self.assertEqual(c.goal_selection_mode, "trail_spacing")
        x, y = c._trail_to_target_xy[-1]
        self.assertGreaterEqual(math.hypot(x - 2.2, y - 0.08), 0.899)
        self.assertGreaterEqual(math.hypot(x, y), 0.65)
        self.assertEqual(c.pop_shadow_goals(), [])  # valid active target is not churned

    def test_continuity_safety_pullback_overrides_throttle_and_refreshes_map(self):
        sim = self._noisy_walk()
        c = sim.core
        c.last_goal = pf.GoalShadow(101.1, 1.49, 0., 0., 1, 2)
        c.last_goal_stamp_s = 101.1
        sim.feed(101.2, [obs(1, 2.2, 0.08)])
        updates = c.pop_shadow_goals()
        self.assertEqual(len(updates), 1)
        self.assertLess(abs(updates[0].x_m - 1.49), sim.cfg.goal_min_displacement_m)
        self.assertEqual(c.status_dict(101.2)["spacing_update_stamp_s"], 101.2)
        sim.feed(101.3, [obs(1, 2.2, 0.08)], map_points=[(0.45, 0.0)])
        self.assertEqual(c.state_reason, "DISTANCE_HOLD")
        self.assertEqual(c.pop_shadow_goals(), [])

    def test_continuity_wall_across_prefix_still_stops(self):
        sim = self._noisy_walk([(0.45, 0.0)])
        self.assertEqual(sim.core.state_reason, "DISTANCE_HOLD")
        self.assertEqual(sim.core.pop_shadow_goals(), [])

    def test_continuity_distance_stop_reissues_same_target_once(self):
        sim = self._sim()
        sim.feed(101.1, [obs(1, 1.15)])
        self.assertEqual(sim.core.state_reason, "DISTANCE_HOLD")
        for t in (101.15, 101.20):
            sim.feed(t, [obs()])
            self.assertEqual(sim.core.pop_shadow_goals(), [])
        for t in (101.40, 101.5, 101.6, 102.2):
            sim.feed(t, [obs()])
        goals = sim.core.pop_shadow_goals()
        self.assertEqual(len(goals), 1)
        self.assertAlmostEqual(goals[0].x_m, 1.0)
        self.assertGreaterEqual(goals[0].stamp_s, 101.4)

    def test_continuity_no_resume_on_lost_or_unsafe_path(self):
        sim = self._sim()
        sim.feed(101.1, [obs(1, 1.15)])
        sim.feed(101.2, [])
        for t in (101.35, 101.5, 101.65):
            sim.feed(t, [obs()], map_points=[(0.45, 0.0)])
        self.assertEqual(sim.core.pop_shadow_goals(), [])
        self.assertNotEqual(sim.core.state, pf.FOLLOWING)
        sim.feed(101.7, [obs(1, 0.6)])
        self.assertEqual(sim.core.state, pf.CANCEL_TOO_CLOSE)


class CornerAnchorTests(unittest.TestCase):
    def sim(self, enabled=True, budget=1.4):
        sim = Sim(too_close_m=0.8, hold_max_m=1.2, goal_offset_m=1.0,
                  fallback_min_person_distance_m=0.9, min_goal_from_robot_m=0.65,
                  goal_min_displacement_m=0.60, goal_min_interval_s=1.0,
                  lost_timeout_s=1.5, counterfactual_lost_timeout_s=2.0,
                  trail_following_enabled=True, corner_coasting_enabled=enabled,
                  corner_coast_max_dist_m=budget)
        enroll(sim)
        sim.core.pop_shadow_goals()
        return sim

    def coast(self, points, budget=1.4):
        sim = self.sim(budget=budget)
        sim.core._trail = [pf.TrailPoint(100 + i * .1, *pt) for i, pt in enumerate(points)]
        sim.core._last_target_body_xy = points[-1]
        sim.feed(101.1, [])
        sim.feed(101.36, [])
        self.assertEqual(sim.core.state, pf.COASTING_CORNER)
        return sim

    def test_anchor_by_arc_not_chord_and_no_reselection_on_odom_noise(self):
        sim = self.coast([(.5, 0), (.9, 0), (1.1, 0), (1.1, .28), (1.1, .60)])
        c = sim.core
        anchor, = c.pop_shadow_goals()
        self.assertAlmostEqual(anchor.y_m, .28)
        for i in range(1, 12):
            t = 101.36 + i * .09
            sim.add_odom_to(t, x=.065 * i, y=.04 * (-1)**i)
            sim.feed(t, [])
            self.assertEqual(c.state, pf.COASTING_CORNER)
            self.assertEqual(c.last_goal, anchor)
        self.assertGreater(c._coast_last_dist_m, .75)
        self.assertEqual(c.pop_shadow_goals(), [])

    def test_anchor_no_coast_when_folded_tail_already_reached(self):
        sim = self.sim()
        c = sim.core
        c._trail = [pf.TrailPoint(i, *xy) for i, xy in enumerate(
            [(.1, 0.), (.55, 0.), (.55, .18), (.2, .18)])]
        c._last_target_body_xy = (.2, .18)
        sim.feed(101.1, [])
        sim.feed(101.36, [])
        self.assertNotEqual(c.state, pf.COASTING_CORNER)
        self.assertEqual(c.pop_shadow_goals(), [])

    def test_anchor_short_hot_only_and_arrival(self):
        sim = self.coast([(.48, 0), (.8, .35), (1.2, .85)], budget=.7)
        c = sim.core
        anchor, = c.pop_shadow_goals()
        self.assertAlmostEqual(anchor.x_m, .48)
        self.assertFalse(c._maybe_emit_goal(.48, 0, 0, 101.38, 0, 0, force=True))
        sim.add_odom_to(101.5, x=.14)
        sim.feed(101.5, [])
        self.assertEqual(c.state, pf.CANCEL_LOST)
        self.assertEqual(c.state_reason, "CORNER_COAST_ANCHOR_REACHED")
        self.assertEqual(c.pop_shadow_goals(), [])

    def test_anchor_obstacle_pullback_never_rebounds(self):
        sim = self.coast([(.5, 0), (.82, 0), (1.13, 0), (1.43, .65)])
        c = sim.core
        entry, = c.pop_shadow_goals()
        sim.feed(101.45, [], map_points=[(entry.x_m, entry.y_m)])
        shorter, = c.pop_shadow_goals()
        self.assertAlmostEqual(shorter.x_m, .82)
        sim.feed(101.55, [])
        self.assertEqual(c.last_goal, shorter)
        self.assertEqual(c.pop_shadow_goals(), [])
        sim.feed(101.65, [], map_points=[(.3, 0)])
        self.assertEqual(c.state, pf.CANCEL_LOST)

    def test_anchor_no_preview_on_straight_inward_or_blocked_turn(self):
        c = self.sim().core
        c.last_goal = pf.GoalShadow(101., 1.8, 0, 0., 1, 1)
        for sign in (1, -1):
            pts = [(1.8, sign * .3 * i) for i in range(5)]
            c._trail = [pf.TrailPoint(i, *xy) for i, xy in enumerate(pts)]
            c.on_map_cloud(101.4, "map", [(1.0, 0.)])
            self.assertIsNone(c._turn_preview(0., 0., 0., *pts[-1], 101.4))
            c.on_map_cloud(101.4, "map", FAR_MAP)
            self.assertIsNotNone(c._turn_preview(0., 0., 0., *pts[-1], 101.4))
            c._trail = [pf.TrailPoint(i, 1.8, sign * (2.4 - .3 * i)) for i in range(5)]
            self.assertIsNone(c._turn_preview(0., 0., 0., *pts[-1], 101.4))
        c._trail = [pf.TrailPoint(i, 1.0 + .3 * i, .1) for i in range(5)]
        self.assertIsNone(c._turn_preview(0., 0., 0., 2.2, .1, 101.4))

    def test_anchor_lost_entry_travel_counts_and_held_target_does_not_extend_budget(self):
        sim = self.sim()
        c = sim.core
        c._last_target_body_xy = (1.4, 1.)
        c._trail = [pf.TrailPoint(i, x, y) for i, (x, y) in enumerate(
            [(.52, 0.), (.94, 0.), (1.22, .28), (1.22, .48), (1.22, .85)])]
        sim.feed(101.1, [])
        sim.add_odom_to(101.36, x=.2)
        sim.feed(101.36, [])
        goal, = c.pop_shadow_goals()
        self.assertAlmostEqual(goal.x_m, 1.22)
        self.assertAlmostEqual(goal.y_m, .28)
        # Accumulate real travel without ever reaching the anchor.
        for i in range(1, 17):
            t = 101.36 + i * .09
            sim.add_odom_to(t, x=.2 + .08 * (i % 2))
            sim.feed(t, [])
            if c.state == pf.CANCEL_LOST:
                break
        self.assertEqual(c.state_reason, "CORNER_COAST_MAX_DIST")
        self.assertEqual(c.pop_shadow_goals(), [])

    def test_anchor_visible_turn_updates_xy_before_throttle_both_sides(self):
        for side in (-1, 1):
            for enabled in (True, False):
                with self.subTest(side=side, enabled=enabled):
                    sim = self.sim(enabled)
                    c = sim.core
                    pts = [(1.3, 0), (1.6, 0), (1.8, 0), (1.8, .3 * side),
                           (1.8, .6 * side), (1.8, .9 * side), (1.8, 1.2 * side)]
                    c._trail = [pf.TrailPoint(100 + i * .1, *pt) for i, pt in enumerate(pts)]
                    c._last_obs_map = (101., *pts[-1])
                    c.last_goal = pf.GoalShadow(101., 1.8, 0, 0., 1, 1)
                    c.last_goal_stamp_s = 101.
                    sim.feed(101.40, [obs(1, *pts[-1])])
                    goals = c.pop_shadow_goals()
                    if not enabled:
                        self.assertEqual(goals, [])
                        continue
                    self.assertEqual(c.goal_selection_mode, "turn_preview")
                    goal, = goals
                    self.assertGreater(goal.y_m * side, .20)
                    self.assertLessEqual(goal.y_m * side, .30 + 1e-6)
                    self.assertEqual(c._trail_to_target_xy[-1], [1.8, round(goal.y_m, 3)])
                    sim.feed(101.46, [obs(1, *pts[-1])])
                    self.assertEqual(c.pop_shadow_goals(), [])


if __name__ == "__main__":
    unittest.main()
