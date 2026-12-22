# Planning

This package provides map-based path planning and path following for the F1TENTH stack.

## Nodes

### `occupancy_grid_planner`

Builds a collision-free path from the current localized pose to a requested goal pose.

**Inputs**

- `/map` as `nav_msgs/OccupancyGrid`
- `/localization/pose` as `PoseWithCovarianceStamped`
- `/planner/goal_pose` as `PoseStamped`
- `/initialpose` as `PoseWithCovarianceStamped` to cancel the route on a pose reset
- `/ego_racecar/collision` as `Bool` in simulation only; a collision cancels the route
- `/planner/path/completed` as `nav_msgs/Path` from the follower; clears that route once the car reaches its goal

**Outputs**

- `/planner/path` as `nav_msgs/Path`
- `/planner/waypoints` as `geometry_msgs/PoseArray`

The localization and goal frames must match the nonempty map frame. A reset or failed plan clears both outputs and stops the follower. No frame conversion is attempted.

**How it works**

- Converts the occupancy grid into a boolean obstacle map using `occupancy_threshold`
- Blocks unknown cells unless `allow_unknown` is set. `inflation_radius` is a hard exclusion around obstacles and the map edge.
- In simulation, keeps a 0.20 m minimum buffer and prefers 0.50 m. Where the track narrows, A* penalizes cells closer to obstacles instead of closing the passage. The hardware configuration keeps its existing 0.20 m inflation.
- A pose in the buffer can move to a nearby free cell without crossing a wall. A blocked goal snaps to the nearest reachable cell within `max_goal_search_radius`. A free goal on a disconnected part of the map is rejected, not moved across a wall.
- Searches in eight directions without squeezing diagonally through corners. Shortcuts must keep the preferred clearance. Long segments are subdivided to at most `waypoint_spacing` meters.
- Publishes waypoint headings aligned with the next segment of the path

The route describes the car's center on the grid. It does not guarantee that the car can make every turn or track every narrow passage.

### `pure_pursuit_follower`

Consumes `/planner/path` and publishes `/drive` commands using a pure-pursuit controller. With `stop_at_goal`, it stops within `goal_tolerance` of the last waypoint, drops the route and reports it on `/planner/path/completed`.
