# RoboRacer 2025

Autonomy code for the Columbia University Robotics Club F1TENTH platform.

## Repository layout

This repo has two ROS 2 workspaces:

- `f1tenth_ws`: hardware workspace for the real car
- `sim_ws`: simulation workspace for `f1tenth_gym_ros`

The guiding rule is:

- hardware- and simulator-specific packages live in their own workspace
- shared team-owned autonomy packages live once in `f1tenth_ws/src`
- `sim_ws/src` should symlink shared packages instead of duplicating them

Today that means:

```text
f1tenth_ws/src/
  f1tenth_system/   # vendor, driver, bringup, teleop, and hardware stack
  localization/     # mapping and map-frame localization output
  maps/             # every map, for both the real car and the simulator
  planning/         # shared planner and path follower
  planner_web_ui/   # shared lightweight browser UI for planning

sim_ws/src/
  f1tenth_gym_ros/  # simulator bridge and simulator-specific launch/config
  maps              # symlink to ../../f1tenth_ws/src/maps
  planning          # symlink to ../../f1tenth_ws/src/planning
  planner_web_ui    # symlink to ../../f1tenth_ws/src/planner_web_ui
```

## Package philosophy

`f1tenth_system` is the low-level system stack. It owns packages such as:

- `f1tenth_stack`
- `ackermann_mux`
- `teleop_tools`
- `vesc`

These packages bring up the real car, publish raw sensors, and accept low-level drive commands.

`localization`, `planning`, and `planner_web_ui` are team-owned autonomy packages. They sit beside `f1tenth_system` because they are consumers of the hardware stack, not part of the hardware stack itself.

## Maps

All maps live in `f1tenth_ws/src/maps`. A map is a YAML file plus the image it names; a simulator track can also have `<name>_centerline.csv` and `<name>_raceline.csv` beside it. Refer to a map by its file name without `.yaml`, such as `levine`, `Spielberg` or `map_20261206_163518`. The simulator (`--map`, `map_path:=`) and real-car localization (`--map`, `map_file:=`) both accept a name or a path to a map YAML. When no map has the name, the simulator downloads the built-in `f1tenth_gym` track of that name.

To add a map, put its files in `f1tenth_ws/src/maps` and rebuild the `maps` package. The `scripts/pathplanning_*.sh` scripts rebuild it unless you pass `--no-build`. The [localization README](f1tenth_ws/src/localization/README.md) shows how to save a SLAM map there. To drive a map in the simulator, give it a start pose under `map_start_poses` in `sim_ws/src/f1tenth_gym_ros/config/sim.yaml`; otherwise the car starts at Levine's `(-12, 0)`, which is usually off the map.

## Standard autonomy interfaces

The main autonomy-facing pose contract is:

- `/localization/pose` as `geometry_msgs/PoseWithCovarianceStamped`

Both real and simulated flows publish that same topic:

- real car:
  - SLAM Toolbox mapping mode publishes `/pose`, which `localization` relays to `/localization/pose`
  - AMCL localization mode publishes `/amcl_pose`, which `localization` relays to `/localization/pose`
- simulation:
  - `sim_ws/roboracer-start/sim_pose_adapter.py` copies the simulator's exact ground-truth map pose from `/ego_racecar/odom` to `/localization/pose`; both `scripts/pathplanning_sim.sh` and `sim_ws/roboracer-start/run_sim.sh` start it

`planning` subscribes to `/localization/pose` in both workspaces, so planning code does not need separate real/sim pose topic names anymore.

Lower-level motion topics still exist and are intentionally separate from the autonomy pose contract:

- real car: `/odom`
- sim: `/ego_racecar/odom`

## Setup

Everything targets ROS 2 Humble on Ubuntu 22.04. On an Ubuntu 22.04 machine, install ROS 2 Humble natively. On any other host (macOS, other Linux distributions), use the Docker image in this repo; it builds for the host's CPU architecture and already contains every system dependency of both workspaces:

```bash
docker compose up -d --build ubuntu   # build the image and start the container
docker compose exec ubuntu bash       # shell with ROS sourced; the repo is mounted at /workspace
```

Inside the container the workspaces are `/workspace/f1tenth_ws` and `/workspace/sim_ws`. On a Linux host the container runs as root, so `build/`, `install/`, `log/`, and `.venv/` come out root-owned; delete them from inside the container.

The simulator imports `f1tenth_gym` from a venv in `sim_ws` (`scripts/pathplanning_sim.sh` creates it automatically when it is missing):

```bash
cd sim_ws
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e src/f1tenth_gym_ros/f1tenth_gym
```

## Build

Build each workspace from its own root:

```bash
cd ~/Desktop/f1tenth_ws
source /opt/ros/humble/setup.bash
colcon build
```

```bash
cd ~/Desktop/sim_ws
source /opt/ros/humble/setup.bash
source .venv/bin/activate
colcon build
```

If you change Python or C++ code, rebuild the affected workspace. If you only change launch or YAML files, relaunching is usually enough.

## Common workflows

Bring up the real car stack:

```bash
cd ~/Desktop/f1tenth_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch f1tenth_stack bringup_launch.py
```

Run mapping on the real car:

```bash
cd ~/Desktop/f1tenth_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch localization mapping.launch.py mode:=mapping
```

Run map-based localization on the real car:

```bash
cd ~/Desktop/f1tenth_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch localization mapping.launch.py mode:=localization map_file:=map_1761949489
```

Run the simulator:

```bash
cd ~/Desktop/sim_ws
source /opt/ros/humble/setup.bash
source .venv/bin/activate
source install/setup.bash
ros2 launch f1tenth_gym_ros gym_bridge_launch.py
```

Run planning in either workspace:

```bash
ros2 launch planning planning.launch.py
```

The planner package includes both `config/real.yaml` and `config/sim.yaml`. Both consume `/localization/pose`, so the same launch flow works in either workspace unless you explicitly override `config_file`.

Run the simulator, planner, follower, web UI and Foxglove bridge together:

```bash
./scripts/pathplanning_sim.sh --map Spielberg
# Or open Foxglove instead of the planner UI:
./scripts/pathplanning_sim.sh --map Spielberg --foxglove
```

Run **one** of these commands, not both. Both views use the same car. Click the track in
[Planner UI](http://localhost:8081) or [open Foxglove](https://app.foxglove.dev/~/view?ds=foxglove-websocket&ds.url=ws%3A%2F%2Flocalhost%3A8765)
(`ws://localhost:8765`). With Docker the bridge is only exposed on this computer.
Press Ctrl+C to stop. Use `--no-open-browser` to reuse existing tabs.
Spielberg starts at `(0, 0)` facing down and left along the straight. Try a first
goal near `(-4, -1.1)`. Set `map_start_poses` in `sim_ws/src/f1tenth_gym_ros/config/sim.yaml`
to give another track its own start instead of the Levine default.

For Foxglove, use **Layouts → Import from file** once and choose
[`RoboRacer.json`](sim_ws/src/f1tenth_gym_ros/config/foxglove/RoboRacer.json).
It sets both frames to `map`. Use **2D pose** to drag a goal on the track
(`/planner/goal_pose`); **2D pose estimate** resets the car (`/initialpose`).
To always select a saved layout with `--foxglove`, set `ROBORACER_FOXGLOVE_LAYOUT_ID`
to the `layoutId` value in the Foxglove address bar.

Run the same lightweight UI against the real-car localization/planning stack:

```bash
./scripts/pathplanning_real.sh --map map_1761949489
```

Both scripts:

- auto-detect whether to run natively or in the Docker ROS container
- optionally rebuild the relevant workspace
- launch planning plus the browser UI on [http://localhost:8081](http://localhost:8081)
- use the same click-to-goal workflow by publishing to `/planner/goal_pose`

When native ROS 2 Humble is available, the scripts run directly on the host. Otherwise they fall back to the `ubuntu` Docker service. You can override the choice with `--runtime native` or `--runtime docker`.

The real-car script assumes the low-level hardware stack is already running. The sim script reuses or bootstraps `sim_ws/.venv` before launch so the upstream `f1tenth_gym` Python dependencies are present in both native and Docker runs. The regular `gym_bridge_launch.py` still supports Foxglove and now accepts `map_path:=...` plus `start_foxglove_bridge:=false` when you want to customize it directly.
