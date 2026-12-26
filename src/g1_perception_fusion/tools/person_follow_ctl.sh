#!/usr/bin/env bash
# TASK-029 explicit on-demand controller for the R258 person-follow stack.
# Default-off.  It starts only node processes it launches, records their PIDs,
# and later signals only those recorded PIDs.  It never touches navigation
# launch files, MID-360, Stage 1B, or D435i RTSP.
#
# Usage:
#   person_follow_ctl.sh start-shadow [--with-perception] [--profile default|c4]
#   person_follow_ctl.sh start-live --confirm-real-motion [--speed 0.30|0.70]
#                         [--with-perception] [--profile default|c4]
#   person_follow_ctl.sh {arm|relock|cancel|disarm}
#   person_follow_ctl.sh status
#   person_follow_ctl.sh stop
#
# Exit status is 0 only when the requested operation/check passed.

set -euo pipefail
umask 077

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_DIR="${PERSON_FOLLOW_CTL_STATE_DIR:-/tmp/person_follow_ctl}"
LOG_DIR="$STATE_DIR/logs"
STAGE1_PID_FILE="$STATE_DIR/stage1.pid"
BRIDGE_PID_FILE="$STATE_DIR/bridge.pid"
CAMERA_PID_FILE="$STATE_DIR/camera.pid"
FUSION_PID_FILE="$STATE_DIR/fusion.pid"
STAGE1_LOG="$LOG_DIR/stage1.log"
BRIDGE_LOG="$LOG_DIR/bridge.log"
CAMERA_LOG="$LOG_DIR/camera.log"
FUSION_LOG="$LOG_DIR/fusion.log"

ROS_SETUP="${PERSON_FOLLOW_ROS_SETUP:-/opt/ros/noetic/setup.bash}"
FUSION_WS="${PERSON_FOLLOW_FUSION_WS:-$HOME/xm/g1_r258_fusion_ws}"
WS_SETUP="${PERSON_FOLLOW_WS_SETUP:-$FUSION_WS/devel/setup.bash}"
CAMERA_WS="${PERSON_FOLLOW_CAMERA_WS:-$HOME/xm/ros/ros1-main}"
CAMERA_LAUNCH="${PERSON_FOLLOW_CAMERA_LAUNCH:-$CAMERA_WS/src/inudev_ros_nodelet/launch/inudev_ros_nodelet.launch}"
FUSION_LAUNCH="${PERSON_FOLLOW_FUSION_LAUNCH:-$FUSION_WS/src/g1_perception_fusion/launch/g1_r258_chest_fusion.launch}"
STAGE1_SCRIPT="${PERSON_FOLLOW_STAGE1_SCRIPT:-$SCRIPT_DIR/person_follow_goal_node.py}"
BRIDGE_SCRIPT="${PERSON_FOLLOW_BRIDGE_SCRIPT:-$SCRIPT_DIR/person_follow_stage2_bridge.py}"
SESSION_FILE="${PERSON_FOLLOW_SESSION_FILE:-/tmp/g1_person_follow_low_speed_session.json}"
LEASE_FILE="${PERSON_FOLLOW_LEASE_FILE:-/tmp/g1_nav_goal_owner.lease}"

DEFAULT_STAGE1_ARGS=(
  "_too_close_m:=0.8"
  "_hold_max_m:=1.2"
  "_goal_offset_m:=1.0"
  "_fallback_min_person_distance_m:=0.9"
  "_goal_min_displacement_m:=0.6"
  "_status_period_s:=0.05"
  "_lost_timeout_s:=1.5"
  "_counterfactual_lost_timeout_s:=2.0"
  "_auto_rearm_after_lost:=true"
  "_auto_rearm_delay_s:=0.5"
  "_confirm_duration_s:=0.8"
  "_enroll_x_max_m:=2.6"
  "_enroll_y_abs_max_m:=0.7"
  "_lateral_fallback_enabled:=true"
  "_blocked_hold_instead_of_cancel:=true"
  "_trail_following_enabled:=true"
  "_min_goal_from_robot_m:=0.65"
)
# C4 near-distance steady-stop profile (TASK-029).  All are stage-1 private
# parameters only; the bridge safety gates are untouched.
C4_STAGE1_ARGS=(
  "_too_close_m:=0.35"
  "_hold_max_m:=0.75"
  "_goal_offset_m:=0.55"
  "_fallback_min_person_distance_m:=0.50"
  "_goal_min_displacement_m:=0.50"
  "_status_period_s:=0.05"
  "_lost_timeout_s:=0.45"
)

die() { echo "error: $*" >&2; exit 1; }

need_ros() {
  [[ -f "$ROS_SETUP" ]] || die "ROS setup not found: $ROS_SETUP"
  [[ -f "$WS_SETUP" ]] || die "workspace setup not found: $WS_SETUP"
  set +u
  # shellcheck disable=SC1090
  source "$ROS_SETUP"
  # shellcheck disable=SC1090
  source "$WS_SETUP"
  # The camera nodelet lives in its own catkin workspace.  Sourcing the
  # fusion workspace replaces ROS_PACKAGE_PATH, so append camera paths
  # explicitly (same working environment used for TASK-010 / TASK-027.1).
  export ROS_PACKAGE_PATH="$CAMERA_WS/src${ROS_PACKAGE_PATH:+:$ROS_PACKAGE_PATH}"
  export CMAKE_PREFIX_PATH="$CAMERA_WS/devel${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
  export LD_LIBRARY_PATH="/opt/Inuitive/InuDev/lib:$CAMERA_WS/devel/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export PYTHONPATH="$CAMERA_WS/devel/lib/python3/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
  set -u
  command -v rosnode >/dev/null 2>&1 || die "rosnode not found after sourcing ROS"
  command -v python3 >/dev/null 2>&1 || die "python3 not found"
}

pid_matches() {
  local pid="$1" needle="$2" cmd=""
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  [[ -r "/proc/$pid/cmdline" ]] || return 1
  cmd="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
  [[ "$cmd" == *"$needle"* ]]
}

pid_file_alive() {
  local file="$1" needle="$2" pid=""
  [[ -f "$file" ]] || return 1
  pid="$(tr -d '[:space:]' < "$file" 2>/dev/null || true)"
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  pid_matches "$pid" "$needle"
}

stop_recorded_pid() {
  local file="$1" label="$2" needle="$3" pid=""
  [[ -f "$file" ]] || { echo "$label: not recorded (not running)"; return 0; }
  pid="$(tr -d '[:space:]' < "$file" 2>/dev/null || true)"
  if [[ ! "$pid" =~ ^[0-9]+$ ]] || ! kill -0 "$pid" 2>/dev/null; then
    rm -f "$file"
    echo "$label: not running (stale pid file removed)"
    return 0
  fi
  if ! pid_matches "$pid" "$needle"; then
    echo "warning: $label recorded PID $pid does not match '$needle'; refusing to signal it" >&2
    rm -f "$file"
    return 1
  fi
  kill -INT "$pid" 2>/dev/null || true
  for _ in $(seq 1 30); do
    kill -0 "$pid" 2>/dev/null || break
    sleep 0.2
  done
  if kill -0 "$pid" 2>/dev/null; then
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 15); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.2
    done
  fi
  if kill -0 "$pid" 2>/dev/null; then
    kill -KILL "$pid" 2>/dev/null || true
    sleep 0.2
  fi
  if kill -0 "$pid" 2>/dev/null; then
    echo "error: $label PID $pid is still alive" >&2
    return 1
  fi
  rm -f "$file"
  echo "stopped $label (pid $pid)"
  return 0
}

rosnode_list() {
  local out
  out="$(timeout 6 rosnode list 2>/dev/null)" || return 1
  printf '%s\n' "$out"
}

no_person_nodes() {
  local nodes
  nodes="$(rosnode_list)" || die "ROS master is not reachable"
  if grep -Eq '^/(person_follow_goal_node|person_follow_stage2_bridge)$' <<< "$nodes"; then
    die "existing /person_follow nodes are running; run stop first"
  fi
}

perception_node_names() {
  local nodes
  nodes="$(rosnode_list)" || return 1
  grep -E '^/(inudev_ros_nodelet|r258_nodelet_manager|r258_yolov7_demo_node|semantic_lidar_fusion_node)$' <<< "$nodes" || true
}

wait_topics_published() {
  # arguments: comma-separated exact topic names; max seconds via PF_WAIT_S
  PF_WAIT_TOPICS="$1" PF_WAIT_S="${2:-30}" python3 - <<'PY'
import os, sys, time
from rosgraph import Master
m = Master('/person_follow_ctl_topic_wait')
wanted = [x for x in os.environ.get('PF_WAIT_TOPICS', '').split(',') if x]
deadline = time.monotonic() + float(os.environ.get('PF_WAIT_S', '30'))
while time.monotonic() < deadline:
    try:
        pubs = m.getSystemState()[0]
        got = {name for name, uris in pubs if uris}
        if all(x in got for x in wanted):
            print('ready topics:', ', '.join(wanted))
            sys.exit(0)
    except Exception:
        pass
    time.sleep(0.3)
print('timed out waiting for topics:', ', '.join(wanted), file=sys.stderr)
sys.exit(1)
PY
}

wait_first_tracked_message() {
  timeout 25 python3 - <<'PY'
import rospy, sys, time
try:
    from g1_perception_msgs.msg import TrackedObject3DArray
except Exception as exc:
    print('cannot import g1_perception_msgs:', exc, file=sys.stderr); sys.exit(1)
rospy.init_node('person_follow_ctl_track_wait', anonymous=True, disable_signals=True)
seen = []
rospy.Subscriber('/perception/tracked_objects_3d', TrackedObject3DArray,
                 lambda m: seen.append(1), queue_size=10)
t = time.time() + 20
while time.time() < t and not seen:
    time.sleep(0.05)
try:
    rospy.signal_shutdown('done')
except Exception:
    pass
if not seen:
    print('no /perception/tracked_objects_3d message within 20 s', file=sys.stderr)
    sys.exit(1)
print('tracked_objects live:', len(seen), 'message(s)')
PY
}

start_perception() {
  local existing count
  existing="$(perception_node_names)" || die "ROS master is not reachable"
  if [[ -n "$existing" ]]; then
    count="$(printf '%s\n' "$existing" | wc -l)"
    if [[ "$count" -eq 4 ]]; then
      echo "perception already running (external; not owned, left untouched)"
      if ! wait_first_tracked_message; then
        die "perception nodes exist but /perception/tracked_objects_3d is not publishing"
      fi
      return 0
    fi
    printf '%s\n' "$existing" >&2
    die "partial R258 perception nodes exist; refusing to mix ownership (inspect/stop manually)"
  fi

  [[ -f "$CAMERA_LAUNCH" ]] || die "camera launch not found: $CAMERA_LAUNCH"
  [[ -f "$FUSION_LAUNCH" ]] || die "fusion launch not found: $FUSION_LAUNCH"
  : > "$CAMERA_LOG"
  : > "$FUSION_LOG"

  nohup roslaunch "$CAMERA_LAUNCH" > "$CAMERA_LOG" 2>&1 < /dev/null &
  local camera_pid=$!
  printf '%s\n' "$camera_pid" > "$CAMERA_PID_FILE"
  echo "started camera launch (pid $camera_pid)"

  if ! wait_topics_published '/camera/color/image_raw,/camera/aligned_depth_to_color/image_raw' 35; then
    tail -n 30 "$CAMERA_LOG" >&2 || true
    return 1
  fi

  nohup roslaunch "$FUSION_LAUNCH" enable_viz:=false > "$FUSION_LOG" 2>&1 < /dev/null &
  local fusion_pid=$!
  printf '%s\n' "$fusion_pid" > "$FUSION_PID_FILE"
  echo "started R258 chest fusion launch (pid $fusion_pid)"

  if ! wait_topics_published '/perception/tracked_objects_3d' 35; then
    tail -n 30 "$FUSION_LOG" >&2 || true
    return 1
  fi
  if ! wait_first_tracked_message; then
    tail -n 30 "$FUSION_LOG" >&2 || true
    return 1
  fi
  return 0
}

wait_stage1_initial() {
  PF_WAIT_S="${1:-10}" python3 - <<'PY'
import json, os, sys, time
import rospy
from std_msgs.msg import String
rospy.init_node('person_follow_ctl_stage1_wait', anonymous=True, disable_signals=True)
seen = []
rospy.Subscriber('/person_follow/status', String, lambda m: seen.append(m.data), queue_size=20)
deadline = time.time() + float(os.environ.get('PF_WAIT_S', '10'))
while time.time() < deadline:
    if seen:
        try:
            d = json.loads(seen[-1])
            if d.get('state') in ('IDLE', 'DISARMED') and d.get('enabled') is True and d.get('dry_run') is True:
                print('stage1 ready:', d.get('state'), d.get('state_reason'), 'seq=', d.get('state_seq'))
                sys.exit(0)
        except Exception:
            pass
    time.sleep(0.05)
print('stage1 did not reach IDLE/dry_run in time', file=sys.stderr)
sys.exit(1)
PY
}

wait_bridge_ready() {
  PF_EXPECT_SPEED="$1" PF_ALLOW_ELEVATED="$2" PF_WAIT_S="${3:-12}" python3 - <<'PY'
import json, math, os, sys, time
import rospy
from std_msgs.msg import String
speed = float(os.environ['PF_EXPECT_SPEED'])
allow = os.environ.get('PF_ALLOW_ELEVATED') == '1'
rospy.init_node('person_follow_ctl_bridge_wait', anonymous=True, disable_signals=True)
seen = []
rospy.Subscriber('/person_follow/bridge_status', String, lambda m: seen.append(m.data), queue_size=20)
deadline = time.time() + float(os.environ.get('PF_WAIT_S', '12'))
last = None
while time.time() < deadline:
    if seen:
        try:
            last = json.loads(seen[-1])
        except Exception:
            last = None
        if last is not None:
            ok = (last.get('bridge_state') == 'IDLE'
                  and last.get('stage2_live_enabled') is True
                  and last.get('confirm_real_motion') is True
                  and last.get('lease_held') is True
                  and last.get('speed_guard_ok') is True
                  and last.get('transport_ready') is True
                  and bool(last.get('allow_elevated_speed_limit')) is allow
                  and abs(float(last.get('speed_limit_mps', -1)) - speed) < 1e-6
                  and int(last.get('issued_goal_count', -1)) == 0
                  and int(last.get('stop_sent_count', -1)) == 0
                  and abs(float(last.get('max_vy_limit_mps', -1)) - (0.35 if allow else 0.30)) < 1e-6
                  and abs(float(last.get('overspeed_mps', -1)) - (0.75 if allow else 0.35)) < 1e-6)
            if ok:
                print('bridge ready:', json.dumps({
                    'bridge_state': last.get('bridge_state'),
                    'stage2_live_enabled': last.get('stage2_live_enabled'),
                    'confirm_real_motion': last.get('confirm_real_motion'),
                    'lease_held': last.get('lease_held'),
                    'speed_guard_ok': last.get('speed_guard_ok'),
                    'speed_guard_reason': last.get('speed_guard_reason'),
                    'allow_elevated_speed_limit': last.get('allow_elevated_speed_limit'),
                    'speed_limit_mps': last.get('speed_limit_mps'),
                    'max_vy_limit_mps': last.get('max_vy_limit_mps'),
                    'overspeed_mps': last.get('overspeed_mps'),
                    'transport_ready': last.get('transport_ready'),
                    'issued_goal_count': last.get('issued_goal_count'),
                    'stop_sent_count': last.get('stop_sent_count'),
                }, sort_keys=True))
                sys.exit(0)
    time.sleep(0.05)
print('bridge did not become ready; last status:', json.dumps(last, sort_keys=True), file=sys.stderr)
sys.exit(1)
PY
}

publish_command() {
  local command="$1" expected="${2:-}"
  PF_EXPECT_STATE="$expected" python3 - "$command" <<'PY'
import json, os, sys, time
import rospy
from std_msgs.msg import String
command = sys.argv[1]
expected = os.environ.get('PF_EXPECT_STATE', '')
rospy.init_node('person_follow_ctl_command', anonymous=True, disable_signals=True)
pub = rospy.Publisher('/person_follow/command', String, queue_size=1)
rows = []
rospy.Subscriber('/person_follow/status', String, lambda m: rows.append((time.monotonic(), m.data)), queue_size=20)
deadline = time.monotonic() + 5.0
while time.monotonic() < deadline and pub.get_num_connections() < 1:
    rospy.sleep(0.05)
if pub.get_num_connections() < 1:
    print('command not sent: no /person_follow/command subscriber', file=sys.stderr)
    sys.exit(3)
t_pub = time.monotonic()
pub.publish(String(data=command))
# Exactly one message was sent.  Now read the status pair back.
d = None
deadline = time.monotonic() + 4.0
while time.monotonic() < deadline:
    for rx, raw in reversed(rows):
        if rx < t_pub:
            continue
        try:
            cand = json.loads(raw)
        except Exception:
            continue
        if cand.get('last_command') == command and isinstance(cand.get('last_command_result'), str):
            d = cand
            break
    if d is not None:
        break
    rospy.sleep(0.05)
if d is None:
    print('command sent once, but no status readback matched', file=sys.stderr)
    sys.exit(4)
print(json.dumps({
    'command': command,
    'last_command_result': d.get('last_command_result'),
    'state': d.get('state'),
    'state_reason': d.get('state_reason'),
    'state_seq': d.get('state_seq'),
    'locked_id': d.get('locked_id'),
    'd_person': d.get('d_person'),
}, sort_keys=True))
if not str(d.get('last_command_result', '')).startswith('ACCEPTED'):
    sys.exit(2)
if expected:
    allowed = set(expected.split(','))
    if d.get('state') not in allowed:
        print('status state %r is not in expected %s' % (d.get('state'), sorted(allowed)), file=sys.stderr)
        sys.exit(5)
try:
    rospy.signal_shutdown('done')
except Exception:
    pass
PY
}

create_session_token() {
  local speed="$1" allow="$2"
  PF_SPEED="$speed" PF_ALLOW="$allow" PF_SESSION_FILE="$SESSION_FILE" PF_LEASE_FILE="$LEASE_FILE" python3 - <<'PY'
import json, os, sys
from rosgraph import Master
speed = float(os.environ['PF_SPEED'])
allow = os.environ.get('PF_ALLOW') == '1'
m = Master('/person_follow_ctl_session')
def pid(node):
    uri = m.lookupNode(node)
    code, _msg, val = __import__('xmlrpc.client').client.ServerProxy(uri).getPid('/person_follow_ctl_session')
    if code != 1 or int(val) <= 0:
        raise RuntimeError('getPid failed for ' + node)
    return int(val)
names = {
    'max_vx': '/closed_loop_controller/max_vx',
    'max_vy': '/closed_loop_controller/max_vy',
    'manager_max_vel': '/scan_planner_node/manager/max_vel',
    'optimization_max_vel': '/scan_planner_node/optimization/max_vel',
}
params = {k: float(m.getParam(v)) for k, v in names.items()}
if not all(v > 0 for v in params.values()):
    sys.exit('non-positive speed param: %r' % params)
if speed == 0.30:
    if not all(v <= 0.30 + 1e-9 for v in params.values()):
        sys.exit('speed 0.30 requires all four current params <= 0.30: %r' % params)
    max_vy_cap = 0.30
elif speed == 0.70:
    if not allow:
        sys.exit('internal: 0.70 requires high-limit allow flag')
    if not (params['max_vx'] <= 0.70 + 1e-9
            and params['max_vy'] <= 0.35 + 1e-9
            and params['manager_max_vel'] <= 0.70 + 1e-9
            and params['optimization_max_vel'] <= 0.70 + 1e-9):
        sys.exit('speed 0.70 requires current params <= 0.70/0.35/0.70/0.70: %r' % params)
    max_vy_cap = 0.35
else:
    sys.exit('unsupported speed')
boot = open('/proc/sys/kernel/random/boot_id', encoding='utf-8').read().strip()
token = {
    'schema_version': 1, 'created_by': 'TASK-029.person_follow_ctl',
    'boot_id': boot, 'scan_pid': pid('/scan_planner_node'),
    'controller_pid': pid('/closed_loop_controller'),
    'allow_elevated_speed_limit': allow,
    'lease_path': os.environ['PF_LEASE_FILE'],
    **params,
}
path = os.environ['PF_SESSION_FILE']
tmp = path + '.tmp'
with open(tmp, 'w', encoding='utf-8') as fh:
    json.dump(token, fh, sort_keys=True, separators=(',', ':'))
    fh.write('\n'); fh.flush(); os.fsync(fh.fileno())
os.chmod(tmp, 0o600)
os.replace(tmp, path)
print('session token written:', json.dumps(token, sort_keys=True))
PY
}

check_nav_idle() {
  PF_NAV_TIMEOUT="${1:-5}" python3 - <<'PY'
import json, os, sys, time
import rospy
from std_msgs.msg import String
rospy.init_node('person_follow_ctl_nav_check', anonymous=True, disable_signals=True)
seen = []
rospy.Subscriber('/navigation/execution_status', String, lambda m: seen.append(m.data), queue_size=1)
deadline = time.time() + float(os.environ.get('PF_NAV_TIMEOUT', '5'))
while time.time() < deadline:
    if seen:
        try:
            d = json.loads(seen[-1])
            print('nav: fsm_state=%s navigation_active=%s have_target=%s goal_generation=%s' % (
                d.get('fsm_state'), d.get('navigation_active'), d.get('have_target'), d.get('goal_generation')))
            sys.exit(0 if (d.get('fsm_state') == 'WAIT_TARGET' and d.get('navigation_active') is False and d.get('have_target') is False) else 1)
        except Exception:
            pass
    time.sleep(0.05)
print('no /navigation/execution_status within timeout', file=sys.stderr)
sys.exit(1)
PY
}

cmd_start_shadow() {
  local with_perception="$1" profile="$2" start_pid_rc=0
  need_ros
  no_person_nodes
  mkdir -p "$LOG_DIR"
  if [[ "$with_perception" == "1" ]]; then
    if ! start_perception; then echo "perception start failed" >&2; cmd_stop_impl >/dev/null 2>&1 || true; exit 1; fi
  fi
  local -a stage_args=("${DEFAULT_STAGE1_ARGS[@]}")
  if [[ "$profile" == "c4" ]]; then stage_args=("${C4_STAGE1_ARGS[@]}"); fi
  : > "$STAGE1_LOG"
  nohup python3 -B "$STAGE1_SCRIPT" __name:=person_follow_goal_node _enabled:=true _dry_run:=true \
    "${stage_args[@]}" __log:="$STATE_DIR/stage1_ros.log" > "$STAGE1_LOG" 2>&1 < /dev/null &
  local pid=$!
  printf '%s\n' "$pid" > "$STAGE1_PID_FILE"
  if ! wait_stage1_initial 10; then
    tail -n 30 "$STAGE1_LOG" >&2 || true
    cmd_stop_impl >/dev/null 2>&1 || true
    exit 1
  fi
  echo "shadow stage1 started (pid $pid); dry_run=true; arm is NOT sent by start-shadow"
}

cmd_start_live() {
  local with_perception="$1" speed="$2" profile="$3"
  need_ros
  no_person_nodes
  mkdir -p "$LOG_DIR"
  local allow=0
  local allow_arg
  if [[ "$speed" == "0.70" ]]; then allow=1; fi
  if ! create_session_token "$speed" "$allow"; then
    echo "session preflight failed; no nodes started" >&2
    exit 1
  fi
  if ! check_nav_idle 8; then
    rm -f "$SESSION_FILE"
    echo "navigation is not idle WAIT_TARGET; refusing to start" >&2
    exit 1
  fi

  if [[ "$with_perception" == "1" ]]; then
    if ! start_perception; then echo "perception start failed" >&2; cmd_stop_impl >/dev/null 2>&1 || true; exit 1; fi
  fi

  local -a stage_args=("${DEFAULT_STAGE1_ARGS[@]}")
  if [[ "$profile" == "c4" ]]; then stage_args=("${C4_STAGE1_ARGS[@]}"); fi
  : > "$STAGE1_LOG"
  nohup python3 -B "$STAGE1_SCRIPT" __name:=person_follow_goal_node _enabled:=true _dry_run:=true \
    "${stage_args[@]}" __log:="$STATE_DIR/stage1_ros.log" > "$STAGE1_LOG" 2>&1 < /dev/null &
  local stage_pid=$!
  printf '%s\n' "$stage_pid" > "$STAGE1_PID_FILE"
  if ! wait_stage1_initial 10; then
    tail -n 30 "$STAGE1_LOG" >&2 || true
    cmd_stop_impl >/dev/null 2>&1 || true
    exit 1
  fi

  local -a bridge_args=(
    "_stage2_live_enabled:=true"
    "_confirm_real_motion:=true"
    "_lease_path:=$LEASE_FILE"
    "_low_speed_session_file:=$SESSION_FILE"
  )
  if [[ "$speed" == "0.70" ]]; then
    bridge_args+=("_allow_elevated_speed_limit:=true"
                  "_speed_limit_mps:=0.70" "_max_vy_limit_mps:=0.35" "_overspeed_mps:=0.75")
  else
    bridge_args+=("_speed_limit_mps:=0.30")
  fi
  : > "$BRIDGE_LOG"
  nohup python3 -B "$BRIDGE_SCRIPT" __name:=person_follow_stage2_bridge \
    "${bridge_args[@]}" __log:="$STATE_DIR/bridge_ros.log" > "$BRIDGE_LOG" 2>&1 < /dev/null &
  local bridge_pid=$!
  printf '%s\n' "$bridge_pid" > "$BRIDGE_PID_FILE"
  if ! wait_bridge_ready "$speed" "$allow" 14; then
    tail -n 30 "$BRIDGE_LOG" >&2 || true
    cmd_stop_impl >/dev/null 2>&1 || true
    exit 1
  fi

  echo "start-live ready: speed=$speed m/s"
  if [[ "$speed" == "0.70" ]]; then
    echo "WARNING: 0.70 m/s field speed explicitly enabled by --speed 0.70; overspeed stop threshold is 0.75 m/s."
  fi
  # start-live is "arm on start": publish exactly one non-latched command.
  if ! publish_command arm "ARMED,ENROLLED,FOLLOWING,HOLD"; then
    echo "auto arm/status readback failed; rolling back" >&2
    cmd_stop_impl >/dev/null 2>&1 || true
    exit 1
  fi
  echo "start-live complete: auto arm accepted (status readback above)"
  return 0
}

cmd_stop_impl() {
  local rc=0 had_services=0 had_readable_ros=0
  need_ros || true
  had_readable_ros=1
  if [[ -f "$STAGE1_PID_FILE" || -f "$BRIDGE_PID_FILE" ]]; then had_services=1; fi
  # bridge first: its graceful shutdown can still publish the final stop while
  # the stage1 status publisher is alive.
  stop_recorded_pid "$BRIDGE_PID_FILE" "stage2 bridge" "person_follow_stage2_bridge.py" || rc=1
  stop_recorded_pid "$STAGE1_PID_FILE" "stage1 shadow" "person_follow_goal_node.py" || rc=1
  stop_recorded_pid "$FUSION_PID_FILE" "R258 chest fusion launch" "g1_r258_chest_fusion.launch" || rc=1
  stop_recorded_pid "$CAMERA_PID_FILE" "R258 camera nodelet launch" "inudev_ros_nodelet.launch" || rc=1
  rm -f "$SESSION_FILE" "$LEASE_FILE"
  if [[ "$had_services" == "1" && "$had_readable_ros" == "1" ]]; then
    timeout 4 rosparam delete /person_follow_goal_node >/dev/null 2>&1 || true
    timeout 4 rosparam delete /person_follow_stage2_bridge >/dev/null 2>&1 || true
  fi
  if [[ "$had_readable_ros" == "1" ]]; then
    local nodes
    if nodes="$(rosnode_list)"; then
      if grep -Eq '^/(person_follow_goal_node|person_follow_stage2_bridge)$' <<< "$nodes"; then
        echo "warning: person-follow ROS node still registered" >&2
        rc=1
      else
        echo "person-follow nodes: none"
      fi
    fi
    if timeout 6 rostopic list 2>/dev/null | grep -Eq '^/person_follow(/|$)'; then
      echo "warning: /person_follow topics still present" >&2
      rc=1
    else
      echo "person-follow topics: none"
    fi
    if ! check_nav_idle 5; then
      echo "warning: navigation is not WAIT_TARGET after stop" >&2
      rc=1
    fi
  fi
  echo "session/lease cleanup: ${SESSION_FILE} and ${LEASE_FILE} removed"
  return "$rc"
}

cmd_stop() {
  local rc=0
  need_ros || true
  if ! cmd_stop_impl; then rc=1; fi
  if [[ "$rc" -eq 0 ]]; then echo "person-follow stopped; default-off restored."; fi
  return "$rc"
}

cmd_status() {
  local alive=""
  need_ros || die "ROS environment unavailable"
  echo "state dir: $STATE_DIR"
  for pair in "stage1:$STAGE1_PID_FILE:person_follow_goal_node.py" \
              "bridge:$BRIDGE_PID_FILE:person_follow_stage2_bridge.py" \
              "camera_launch:$CAMERA_PID_FILE:inudev_ros_nodelet.launch" \
              "fusion_launch:$FUSION_PID_FILE:g1_r258_chest_fusion.launch"; do
    label="${pair%%:*}"; rest="${pair#*:}"; file="${rest%%:*}"; needle="${rest##*:}"
    if pid_file_alive "$file" "$needle"; then
      echo "$label: RUNNING (owned pid $(cat "$file"))"
    elif [[ -f "$file" ]]; then
      echo "$label: STALE pid file ($file)"
    else
      echo "$label: not owned/running"
    fi
  done
  echo "session file: $( [[ -f "$SESSION_FILE" ]] && echo PRESENT || echo ABSENT )"
  echo "lease file: $( [[ -f "$LEASE_FILE" ]] && echo PRESENT || echo ABSENT )"
  python3 - <<'PY' || true
import json, time
import rospy
from std_msgs.msg import String
rospy.init_node('person_follow_ctl_status_probe', anonymous=True, disable_signals=True)
p=[]; b=[]
rospy.Subscriber('/person_follow/status',String,lambda m:p.append(m.data),queue_size=10)
rospy.Subscriber('/person_follow/bridge_status',String,lambda m:b.append(m.data),queue_size=10)
t=time.time()+2
while time.time()<t and (not p or not b): time.sleep(0.05)
def show(label, rows, keys):
    if not rows:
        print(label+': no message'); return
    try: d=json.loads(rows[-1]); print(label+': '+json.dumps({k:d.get(k) for k in keys},sort_keys=True))
    except Exception: print(label+': unparsable')
show('person',p,('state','state_reason','state_seq','d_person','locked_id','last_command','last_command_result','would_be_goal_count'))
show('bridge',b,('bridge_state','state_reason','lease_held','speed_guard_ok','speed_guard_reason','allow_elevated_speed_limit','speed_limit_mps','max_vy_limit_mps','overspeed_mps','transport_ready','issued_goal_count','rejected_shadow_count','stop_sent_count','pending_shadow_reason'))
try: rospy.signal_shutdown('done')
except Exception: pass
PY
}

usage() {
  cat >&2 <<'USAGE'
Usage:
  person_follow_ctl.sh start-shadow [--with-perception] [--profile default|c4]
  person_follow_ctl.sh start-live --confirm-real-motion [--speed 0.30|0.70] [--with-perception] [--profile default|c4]
  person_follow_ctl.sh {arm|relock|cancel|disarm}
  person_follow_ctl.sh status
  person_follow_ctl.sh stop

Default stage1 profile: _too_close_m=0.8 _hold_max_m=1.2 _goal_offset_m=1.0 _goal_min_displacement_m=0.6 _lost_timeout_s=1.5 _auto_rearm_after_lost=true _trail_following_enabled=true _min_goal_from_robot_m=0.65
C4 profile: _too_close_m=0.35 _hold_max_m=0.75 _goal_offset_m=0.55 _fallback_min_person_distance_m=0.50 _goal_min_displacement_m=0.50 _status_period_s=0.05 _lost_timeout_s=0.45
start-live requires --confirm-real-motion; it creates the session token and auto-arms exactly once after bridge readiness.
--with-perception starts the R258 camera nodelet and chest-fusion launch only when no perception nodes exist; pre-existing perception is left unowned and untouched. stop signals only PIDs recorded by this script.
USAGE
}

parse_start_options() {
  # Sets globals P_WITH_PERCEPTION, P_PROFILE, P_SPEED, P_CONFIRM.
  P_WITH_PERCEPTION=0
  P_PROFILE="default"
  P_SPEED="0.30"
  P_CONFIRM=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --with-perception) P_WITH_PERCEPTION=1 ;;
      --profile) [[ $# -ge 2 ]] || die "--profile needs default|c4"; P_PROFILE="$2"; shift ;;
      --profile=*) P_PROFILE="${1#*=}" ;;
      --speed) [[ $# -ge 2 ]] || die "--speed needs 0.30 or 0.70"; P_SPEED="$2"; shift ;;
      --speed=*) P_SPEED="${1#*=}" ;;
      --confirm-real-motion) P_CONFIRM=1 ;;
      *) die "unknown option: $1" ;;
    esac
    shift
  done
  case "$P_PROFILE" in default|c4) ;; *) die "unsupported profile: $P_PROFILE" ;; esac
  case "$P_SPEED" in 0.30|0.70) ;; *) die "unsupported speed: $P_SPEED" ;; esac
}

case "${1:-}" in
  start-shadow)
    shift
    parse_start_options "$@"
    cmd_start_shadow "$P_WITH_PERCEPTION" "$P_PROFILE"
    ;;
  start-live)
    shift
    parse_start_options "$@"
    [[ "$P_CONFIRM" == "1" ]] || die "start-live requires --confirm-real-motion"
    cmd_start_live "$P_WITH_PERCEPTION" "$P_SPEED" "$P_PROFILE"
    ;;
  arm|relock|cancel|disarm)
    cmd="$1"
    need_ros
    case "$cmd" in
      arm) publish_command arm "ARMED,ENROLLED,FOLLOWING,HOLD" ;;
      relock) publish_command relock "ARMED,ENROLLED,FOLLOWING,HOLD" ;;
      cancel) publish_command cancel "CANCEL_MANUAL,CANCEL_LOST,CANCEL_TOO_CLOSE,CANCEL_AMBIGUOUS,CANCEL_STALE,CANCEL_BLOCKED,CANCEL_FAR" ;;
      disarm) publish_command disarm "IDLE" ;;
    esac
    ;;
  status) cmd_status ;;
  stop) cmd_stop ;;
  -h|--help|help) usage ;;
  *) usage; exit 2 ;;
esac
