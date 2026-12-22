# Localization

This package owns map building and map-frame pose publication for the real car.

## Inputs

- `/scan` from the LiDAR bringup stack
- `/odom` from the driver stack

## Output

- `/localization/pose` as the standard `PoseWithCovarianceStamped` topic used by autonomy code

The package normalizes two backends to that single output:

- Mapping mode: SLAM Toolbox publishes `/pose`, which is relayed to `/localization/pose`
- Localization mode: AMCL publishes `/amcl_pose`, which is relayed to `/localization/pose`

## Launch

### Mapping

```bash
ros2 launch localization mapping.launch.py mode:=mapping
```

This starts SLAM Toolbox, RViz, Nav2 navigation, and the pose relay.

Save the map into the shared `maps` package by running this from `f1tenth_ws` while mapping is running, then rebuild that package:

```bash
ros2 run nav2_map_server map_saver_cli -f src/maps/map_$(date +%Y%m%d_%H%M%S)
colcon build --packages-select maps
```

### Localization

```bash
ros2 launch localization mapping.launch.py mode:=localization map_file:=map_1761949489
```

`map_file` accepts a map name from `f1tenth_ws/src/maps`, or an absolute or current-directory-relative path to a map YAML.

This starts `nav2_map_server`, `nav2_amcl`, RViz, and the pose relay.

## Utilities

```bash
ros2 run localization test_setup.py
ros2 run localization print_scan.py
```

`test_setup.py` checks that scans, odometry, TF, and `/localization/pose` are all present.
