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
  planning/         # shared planner and path follower
  planner_web_ui/   # shared lightweight browser UI for planning

sim_ws/src/
  f1tenth_gym_ros/  # simulator bridge and simulator-specific launch/config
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

## Standard autonomy interfaces

The main autonomy-facing pose contract is:

- `/localization/pose` as `geometry_msgs/PoseWithCovarianceStamped`

Both real and simulated flows publish that same topic:

- real car:
  - SLAM Toolbox mapping mode publishes `/pose`, which `localization` relays to `/localization/pose`
  - AMCL localization mode publishes `/amcl_pose`, which `localization` relays to `/localization/pose`
- simulation:
  - `f1tenth_gym_ros` publishes the exact ground-truth map pose directly to `/localization/pose`

`planning` subscribes to `/localization/pose` in both workspaces, so planning code does not need separate real/sim pose topic names anymore.

Lower-level motion topics still exist and are intentionally separate from the autonomy pose contract:

- real car: `/odom`
- sim: `/ego_racecar/odom`

## Development setup

From the repository root, build and start the Ubuntu 22.04 container with ROS 2 Humble.
Docker uses the host architecture by default.

```bash
docker compose up -d --build ubuntu
```

The simulator command installs the bundled Gym into `sim_ws/.venv`, builds the simulation workspace, and serves the planner at [http://localhost:8081](http://localhost:8081).

```bash
./scripts/pathplanning_sim.sh --runtime docker --map maps/Spielberg
```

Open a development shell with `docker compose exec ubuntu bash`.
The repository is mounted at `/workspace`.
Build the hardware workspace inside that shell, or from the corresponding repository directory on a native ROS 2 Humble installation.

```bash
cd f1tenth_ws
source /opt/ros/humble/setup.bash
colcon build
```

Rebuild the affected workspace after editing its source or installed configuration.
Run `docker compose stop ubuntu` from the host to stop the container.
If the real-car SSH tunnel needs local port 8765, set `ROBORACER_FOXGLOVE_PORT=8766` in the repository-root `.env` file and run `docker compose up -d ubuntu` to apply it.
Connect local simulator Foxglove sessions to `ws://localhost:8766` with that setting.

## Common workflows

Run each command from the repository root unless you are already in the indicated workspace.

Bring up the real car stack:

```bash
cd f1tenth_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch f1tenth_stack bringup_launch.py
```

### Record a map

The robot needs tmux and a checkout of this repository with the hardware workspace built.
If tmux is missing, install it on the robot with `sudo apt install tmux`.
After updating the robot checkout, source ROS 2 Humble and run `colcon build --packages-up-to localization` from `f1tenth_ws` on the robot.
Connect the controller to the robot before starting.
From the repository root on your laptop, run the command below with the robot's hostname or IP.

```bash
./scripts/mapping.sh --robot ROBOT_IP
```

The script logs in as `curc` by default and expects the checkout at `~/Desktop/roboracer-2025` on the robot.
Use `--robot USER@HOST` for a different account or `--robot-repo PATH` for a different checkout.
To start from a shell already on the robot, run `./scripts/mapping.sh`.

Wait for **Ready to map**, then drive with the controller.
Stop the car and press Enter to save the timestamped YAML and PGM files in the robot's `~/maps` and shut down the session.
If saving fails, the session stays open for a retry.
Ctrl+C stops the session without saving.

The robot runs the session in tmux, so closing the laptop terminal or losing Wi-Fi leaves mapping running.
Press Ctrl+B then D to detach deliberately, and rerun the same command to reconnect.
The terminal reports which inputs it is waiting for and where the robot's launch log is stored.

Pass `--foxglove` when starting a new session to enable the bridge and forward its port over SSH.
Run the same command with the flag after reconnecting to restore the tunnel.
The laptop command prints the Foxglove WebSocket address.
Use `--foxglove-port PORT` if the default local port 8765 is already in use.

To launch only the mapping stack from a sourced robot workspace, use the underlying ROS command.

```bash
cd f1tenth_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch localization mapping.launch.py mode:=mapping
```

Run map-based localization on the real car:

```bash
cd f1tenth_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch localization mapping.launch.py mode:=localization map_file:=maps/map_1761949489.yaml
```

Run the simulator directly in the environment where `pathplanning_sim.sh` built it:

```bash
cd sim_ws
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

Run lightweight map-based pathplanning in sim with the browser UI instead of Foxglove:

```bash
./scripts/pathplanning_sim.sh --map Spielberg
```

Run the same lightweight UI against the real-car localization/planning stack:

```bash
./scripts/pathplanning_real.sh --map f1tenth_ws/src/localization/maps/map_1761949489.yaml
```

Both scripts:

- auto-detect whether to run natively or in the Docker ROS container
- optionally rebuild the relevant workspace
- launch planning plus the browser UI on [http://localhost:8081](http://localhost:8081)
- use the same click-to-goal workflow by publishing to `/planner/goal_pose`

When native ROS 2 Humble is available, the scripts run directly on the host. Otherwise they fall back to the `ubuntu` Docker service. You can override the choice with `--runtime native` or `--runtime docker`.

The real-car script assumes the low-level hardware stack is already running. The sim script reuses or bootstraps `sim_ws/.venv` before launch so the upstream `f1tenth_gym` Python dependencies are present in both native and Docker runs. The regular `gym_bridge_launch.py` still supports Foxglove and now accepts `map_path:=...` plus `start_foxglove_bridge:=false` when you want to customize it directly.
