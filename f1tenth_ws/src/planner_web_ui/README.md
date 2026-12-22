# planner_web_ui

`planner_web_ui` is a lightweight browser alternative to Foxglove and RViz for map-based path planning workflows.

It serves a small HTTP app that:

- renders the current `/map`
- overlays `/localization/pose`, `/planner/path`, and the latest goal
- publishes `/planner/goal_pose` when you click on the map

## Launch files

- `ros2 launch planner_web_ui web_ui.launch.py`
- `ros2 launch planner_web_ui sim_pathplanning.launch.py map:=Spielberg pose_adapter:="$PWD/roboracer-start/sim_pose_adapter.py"` (from `sim_ws`, with the sim venv active)
- `ros2 launch planner_web_ui real_pathplanning.launch.py map_file:=/path/to/map.yaml`

By default the UI is served on `http://localhost:8081`. The simulation also serves Foxglove at `ws://localhost:8765`; `scripts/pathplanning_sim.sh --map Spielberg --foxglove` opens Foxglove in the host browser.

The repo-level wrapper scripts `scripts/pathplanning_sim.sh` and `scripts/pathplanning_real.sh` auto-detect native ROS versus Docker so the same command can be used on a Jetson or in the project container.
