"""TASK-029 static contract tests for person_follow_ctl.sh.

These tests do not invoke ROS or a robot.  They pin the user-approved shell
interface, the default/C4 stage1 profiles, the single-publish command path,
and the ownership/cleanup invariants that keep navigation and MID-360 safe.
The shell is syntax-checked separately with bash -n on G1 (and Git Bash locally).
"""

from pathlib import Path
import re
import unittest


TOOLS = Path(__file__).resolve().parents[1] / "tools"
SCRIPT = TOOLS / "person_follow_ctl.sh"


class PersonFollowCtlContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = SCRIPT.read_bytes()
        cls.text = cls.raw.decode("utf-8")

    def test_shell_file_lf_shebang_and_strict_mode(self):
        self.assertTrue(self.raw.startswith(b"#!/usr/bin/env bash\n"))
        self.assertNotIn(b"\r\n", self.raw)
        self.assertIn("set -euo pipefail", self.text)
        self.assertIn("umask 077", self.text)

    def test_all_required_subcommands_are_dispatched(self):
        for sub in ("start-shadow", "start-live", "arm", "relock", "cancel", "disarm", "status", "stop"):
            self.assertIn("  %s)" % sub, self.text)
        self.assertIn("usage()", self.text)
        self.assertIn("person_follow_goal_node.py", self.text)
        self.assertIn("person_follow_stage2_bridge.py", self.text)

    def test_default_stage1_profile_has_min_goal_guard_and_spacing(self):
        for item in (
            '"_too_close_m:=0.8"', '"_hold_max_m:=1.2"',
            '"_goal_offset_m:=1.0"', '"_fallback_min_person_distance_m:=0.9"',
            '"_goal_min_displacement_m:=0.6"', '"_status_period_s:=0.05"',
            '"_lost_timeout_s:=1.5"', '"_counterfactual_lost_timeout_s:=2.0"',
            '"_auto_rearm_after_lost:=true"', '"_auto_rearm_delay_s:=0.5"',
            '"_confirm_duration_s:=0.8"', '"_enroll_x_max_m:=2.6"',
            '"_enroll_y_abs_max_m:=0.7"', '"_lateral_fallback_enabled:=true"',
            '"_blocked_hold_instead_of_cancel:=true"', '"_trail_following_enabled:=true"',
            '"_min_goal_from_robot_m:=0.65"',
        ):
            self.assertIn(item, self.text)
        self.assertIn("DEFAULT_STAGE1_ARGS=(", self.text)

    def test_c4_profile_has_exact_user_parameter_set(self):
        m = re.search(r"C4_STAGE1_ARGS=\((.*?)\n\)", self.text, re.S)
        self.assertIsNotNone(m)
        block = m.group(1)
        want = {
            "_too_close_m:=0.35", "_hold_max_m:=0.75", "_goal_offset_m:=0.55",
            "_fallback_min_person_distance_m:=0.50",
            "_goal_min_displacement_m:=0.50", "_status_period_s:=0.05",
            "_lost_timeout_s:=0.45",
        }
        got = set(re.findall(r'"([^"]+)"', block))
        self.assertEqual(got, want)
        self.assertIn("--profile", self.text)

    def test_start_live_requires_confirmation_and_auto_arms_once(self):
        self.assertIn('[[ "$P_CONFIRM" == "1" ]] || die "start-live requires --confirm-real-motion"', self.text)
        self.assertIn("if ! publish_command arm", self.text)
        self.assertEqual(len(re.findall(r"publish_command arm", self.text)), 2)  # top-level dispatch + start-live
        self.assertNotIn("rostopic pub", self.text)
        self.assertNotIn("--once", self.text)

    def test_command_path_waits_for_connection_and_publishes_one_string(self):
        self.assertIn("while time.monotonic() < deadline and pub.get_num_connections() < 1", self.text)
        self.assertIn("pub.publish(String(data=command))", self.text)
        self.assertIn("Exactly one message was sent", self.text)
        self.assertIn("/person_follow/command", self.text)
        self.assertIn("last_command_result", self.text)

    def test_with_perception_is_optional_and_owned_only(self):
        self.assertIn("--with-perception", self.text)
        self.assertIn("inudev_ros_nodelet.launch", self.text)
        self.assertIn("g1_r258_chest_fusion.launch", self.text)
        self.assertIn("perception already running (external; not owned, left untouched)", self.text)
        self.assertIn('CAMERA_PID_FILE="$STATE_DIR/camera.pid"', self.text)
        self.assertIn('FUSION_PID_FILE="$STATE_DIR/fusion.pid"', self.text)
        # stop_recorded_pid only signals a PID after /proc cmdline ownership check.
        self.assertIn("pid_matches()", self.text)
        self.assertIn("if ! pid_matches \"$pid\" \"$needle\"; then", self.text)
        self.assertIn("rm -f \"$SESSION_FILE\" \"$LEASE_FILE\"", self.text)
        self.assertIn("had_services", self.text)
        self.assertIn("rosparam delete /person_follow_goal_node", self.text)
        self.assertIn("rosparam delete /person_follow_stage2_bridge", self.text)
        # Broad kills are forbidden: only recorded PIDs and SIGINT/TERM/KILL on them.
        self.assertIsNone(re.search(r"(?m)^\s*(pkill|killall)\b", self.text))
        self.assertNotIn("killall", self.text)

    def test_high_speed_is_explicit_and_default_not_enabled(self):
        self.assertIn('P_SPEED="0.30"', self.text)
        self.assertIn("_allow_elevated_speed_limit:=true", self.text)
        self.assertIn("_speed_limit_mps:=0.70", self.text)
        self.assertIn("_speed_limit_mps:=0.30", self.text)
        self.assertIn("WARNING: 0.70 m/s field speed explicitly enabled", self.text)
        self.assertIn("_confirm_real_motion:=true", self.text)
        self.assertIn("rolling back", self.text)


if __name__ == "__main__":
    unittest.main()
