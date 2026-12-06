#!/usr/bin/env bash

set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ "$#" == 3 && "$1" == --run-in-tmux ]]; then
  if [[ ! -f /opt/ros/humble/setup.bash || ! -f "$root/f1tenth_ws/install/setup.bash" ]]; then
    echo "Build f1tenth_ws on the robot with ROS 2 Humble before starting mapping." >&2
    exit 1
  fi
  set +u
  source /opt/ros/humble/setup.bash
  source "$root/f1tenth_ws/install/setup.bash"
  set -u
  exec ros2 run localization mapping_session.py "$2" "$3"
fi

usage() {
  cat <<'EOF'
Usage: ./scripts/mapping.sh [--robot [USER@]HOST] [--foxglove] [options]

Without --robot, run on the robot itself. Run the same command again to reattach.
Press Enter to save and exit, Ctrl+B then D to detach, or Ctrl+C to stop.

  --robot-repo PATH     Checkout on the robot (default: Desktop/roboracer-2025)
  --foxglove-port PORT  Local tunnel port with --robot and --foxglove (default: 8765)
  --joy-config PATH     Joystick YAML on the robot (default: installed joy_teleop.yaml)
EOF
}

quote() {
  printf "'%s'" "${1//\'/\'\\\'\'}"
}

robot=""
robot_repo="Desktop/roboracer-2025"
foxglove=false
foxglove_port=8765
joy_config=""
while (( $# )); do
  case "$1" in
    --robot|--robot-repo|--foxglove-port|--joy-config)
      if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
        echo "$1 requires a value." >&2
        exit 2
      fi
      case "$1" in
        --robot) robot="$2" ;;
        --robot-repo) robot_repo="$2" ;;
        --foxglove-port) foxglove_port="$2" ;;
        --joy-config) joy_config="$2" ;;
      esac
      shift 2
      ;;
    --foxglove) foxglove=true; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -n "$robot" ]]; then
  if [[ "$robot" == -* ]]; then
    echo "Expected a robot host or USER@HOST." >&2
    exit 2
  fi
  [[ "$robot" == *@* ]] || robot="curc@$robot"
  ssh_args=(-t -o ServerAliveInterval=15 -o ServerAliveCountMax=2)
  remote="cd -- $(quote "$robot_repo") && exec bash scripts/mapping.sh"
  if [[ "$foxglove" == true ]]; then
    if [[ ! "$foxglove_port" =~ ^[0-9]{1,5}$ ]] ||
       (( 10#$foxglove_port < 1 || 10#$foxglove_port > 65535 )); then
      echo "Foxglove port must be between 1 and 65535." >&2
      exit 2
    fi
    ssh_args+=(-o ExitOnForwardFailure=yes -L "127.0.0.1:$foxglove_port:127.0.0.1:8765")
    remote+=" --foxglove"
    echo "Foxglove will be available at ws://127.0.0.1:$foxglove_port for a session started with --foxglove."
  fi
  if [[ -n "$joy_config" ]]; then
    remote+=" --joy-config $(quote "$joy_config")"
  fi
  exec ssh "${ssh_args[@]}" "$robot" "$remote"
fi

if ! command -v tmux >/dev/null; then
  echo "Install tmux on the robot before starting a persistent mapping session." >&2
  exit 1
fi
if [[ -n "${TMUX:-}" ]]; then
  echo "Run this command from a terminal outside tmux." >&2
  exit 1
fi
receipt="${XDG_STATE_HOME:-$HOME/.local/state}/roboracer/mapping/last-save"
previous="$(cat "$receipt" 2>/dev/null || true)"
tmux -L roboracer-mapping -f /dev/null new-session -A -s roboracer-mapping \
  bash "$root/scripts/mapping.sh" --run-in-tmux "$foxglove" "$joy_config"
saved="$(cat "$receipt" 2>/dev/null || true)"
if [[ -n "$saved" && "$saved" != "$previous" ]]; then
  printf '%s\n' "$saved"
fi
