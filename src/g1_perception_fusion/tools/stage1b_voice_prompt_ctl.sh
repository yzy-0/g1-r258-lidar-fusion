#!/usr/bin/env bash
# Explicit on-demand controller for Stage 1B pedestrian voice prompt on G1.
# Default-off, zero-intrusion (never touches navigation, MID-360, or D435i RTSP).
# Usage: stage1b_voice_prompt_ctl.sh {start|stop|status}

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_DIR="/tmp/stage1b_voice_prompt"
HOST_PID_FILE="$STATE_DIR/host.pid"
NODE_PID_FILE="$STATE_DIR/node.pid"
HOST_LOG="$STATE_DIR/host.log"
NODE_LOG="$STATE_DIR/node.log"

VOICE_PYTHON="${STAGE1B_VOICE_PYTHON:-/home/unitree/maritime-platform/.venv/bin/python}"
ROS_SETUP="${STAGE1B_ROS_SETUP:-/opt/ros/noetic/setup.bash}"
WS_SETUP="${STAGE1B_WS_SETUP:-$HOME/xm/g1_r258_fusion_ws/devel/setup.bash}"
HOST_SCRIPT="$SCRIPT_DIR/stage1b_isolated_host.py"
NODE_SCRIPT="$SCRIPT_DIR/person_voice_prompt.py"

mkdir -p "$STATE_DIR"

is_alive() {
  local pid_file="$1"
  [[ -f "$pid_file" ]] || return 1
  local pid
  pid="$(cat "$pid_file" 2>/dev/null || true)"
  [[ -n "$pid" && "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null
}

socket_active() {
  grep -q 'g1\.person_voice_prompt\.v1' /proc/net/unix 2>/dev/null
}

stop_one() {
  local pid_file="$1"
  local label="$2"
  if is_alive "$pid_file"; then
    local pid
    pid="$(cat "$pid_file")"
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.2
    done
    if kill -0 "$pid" 2>/dev/null; then
      kill -KILL "$pid" 2>/dev/null || true
    fi
    echo "stopped $label (pid $pid)"
  fi
  rm -f "$pid_file"
}

cmd_status() {
  local host_state="STOPPED"
  local node_state="STOPPED"
  local sock_state="ABSENT"
  if is_alive "$HOST_PID_FILE"; then
    host_state="RUNNING (pid $(cat "$HOST_PID_FILE"))"
  fi
  if is_alive "$NODE_PID_FILE"; then
    node_state="RUNNING (pid $(cat "$NODE_PID_FILE"))"
  fi
  if socket_active; then
    sock_state="LISTENING"
  fi
  echo "stage1b_host:   $host_state"
  echo "stage1b_node:   $node_state"
  echo "ipc_socket:     $sock_state"
}

cmd_start() {
  if is_alive "$HOST_PID_FILE" || is_alive "$NODE_PID_FILE" || socket_active; then
    echo "Stage 1B already running or socket active; run stop first."
    cmd_status
    exit 1
  fi
  if [[ ! -x "$VOICE_PYTHON" ]]; then
    echo "error: voice python not found: $VOICE_PYTHON" >&2
    exit 1
  fi
  if [[ ! -f "$HOST_SCRIPT" || ! -f "$NODE_SCRIPT" ]]; then
    echo "error: required scripts missing in $SCRIPT_DIR" >&2
    exit 1
  fi

  : > "$HOST_LOG"
  : > "$NODE_LOG"

  nohup "$VOICE_PYTHON" -u "$HOST_SCRIPT" >> "$HOST_LOG" 2>&1 < /dev/null &
  local host_pid=$!
  echo "$host_pid" > "$HOST_PID_FILE"

  local ready=0
  for _ in $(seq 1 50); do
    if ! kill -0 "$host_pid" 2>/dev/null; then
      echo "error: isolated voice host exited early; tail of $HOST_LOG:" >&2
      tail -n 20 "$HOST_LOG" >&2 || true
      rm -f "$HOST_PID_FILE"
      exit 1
    fi
    if socket_active; then
      ready=1
      break
    fi
    sleep 0.2
  done

  if [[ "$ready" -ne 1 ]]; then
    echo "error: timed out waiting for g1.person_voice_prompt.v1 socket" >&2
    stop_one "$HOST_PID_FILE" "stage1b_host"
    exit 1
  fi

  nohup bash -c "source '$ROS_SETUP' && source '$WS_SETUP' && ROS_HOME='$STATE_DIR/ros_home' exec /usr/bin/python3 -Bu '$NODE_SCRIPT' __name:=stage1b_prompt _enabled:=true _backend:=guide" >> "$NODE_LOG" 2>&1 < /dev/null &
  local node_pid=$!
  echo "$node_pid" > "$NODE_PID_FILE"

  sleep 1.0
  if ! kill -0 "$node_pid" 2>/dev/null; then
    echo "error: person_voice_prompt.py exited early; tail of $NODE_LOG:" >&2
    tail -n 20 "$NODE_LOG" >&2 || true
    stop_one "$NODE_PID_FILE" "stage1b_node"
    stop_one "$HOST_PID_FILE" "stage1b_host"
    exit 1
  fi

  echo "Stage 1B started (default-off restored on stop)."
  cmd_status
}

cmd_stop() {
  stop_one "$NODE_PID_FILE" "stage1b_node"
  stop_one "$HOST_PID_FILE" "stage1b_host"
  # Best-effort clean private params if ROS master is up
  bash -c "source '$ROS_SETUP' && rosparam delete /stage1b_prompt 2>/dev/null || true" >/dev/null 2>&1 || true
  if socket_active; then
    echo "warning: g1.person_voice_prompt.v1 socket still present" >&2
    exit 1
  fi
  echo "Stage 1B stopped and restored to default-off."
  cmd_status
}

case "${1:-}" in
  start)  cmd_start ;;
  stop)   cmd_stop ;;
  status) cmd_status ;;
  *)
    echo "Usage: $0 {start|stop|status}" >&2
    exit 2
    ;;
esac
