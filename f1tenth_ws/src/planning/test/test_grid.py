import math
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
from scipy import ndimage
import yaml

from planning.grid import PlanningGrid


def sampled_cells(path):
    for start, end in zip(path, path[1:]):
        steps = math.ceil(math.dist(start, end) * 4)
        yield from np.rint(np.linspace(start, end, steps + 1)).astype(int)


@pytest.fixture(scope="module")
def levine():
    package = Path(__file__).resolve().parents[1]
    maps = package.parent / "maps"
    spec = yaml.safe_load((maps / "levine_obs.yaml").read_text())
    params = yaml.safe_load((package / "config/sim.yaml").read_text())
    params = params["occupancy_grid_planner"]["ros__parameters"]
    with Image.open(maps / spec["image"]) as image:
        occupied = np.flipud(np.asarray(image)) <= 255 * (1 - spec["free_thresh"])
    resolution = spec["resolution"]
    radius = params["inflation_radius"]
    grid = PlanningGrid(occupied, resolution, radius, params["preferred_clearance"])
    blocked = ndimage.maximum_filter(occupied, size=2 * math.ceil(radius / resolution) + 1)

    def cell(point):
        return tuple(math.floor((p - o) / resolution) for p, o in zip(point, spec["origin"]))

    return grid, blocked, cell


@pytest.mark.parametrize("start,goal", [
    ((-12.0, 0.0), (9.65, 0.0)),  # Rectangle, slalom and oval on the bottom straight.
    ((-6.53, 8.53), (7.0, 8.55)),  # Both triangular obstructions on the top straight.
    ((-12.0, 0.0), (9.65, 4.0)),  # Turn into the right-hand corridor.
])
def test_levine_obstacle_routes(levine, start, goal):
    grid, blocked, cell = levine
    path = grid.path(cell(start), cell(goal))
    assert path and path[0] == cell(start) and path[-1] == cell(goal)
    assert all(not blocked[y, x] for x, y in sampled_cells(path))


def test_narrow_passage_stays_centered_even_after_shortcuts():
    occupied = np.zeros((15, 40), dtype=bool)
    occupied[:8, 10:30] = True
    grid = PlanningGrid(occupied, 1.0, inflation_radius=1.0, preferred_clearance=6.0)
    path = grid.path((4, 9), (35, 9))
    assert {y for x, y in sampled_cells(path) if x == 20} == {11}


def test_hard_clearance_cannot_be_relaxed_to_fit():
    occupied = np.zeros((11, 15), dtype=bool)
    occupied[:, 7] = True
    occupied[4:6, 7] = False
    grid = PlanningGrid(occupied, 1.0, inflation_radius=1.0, preferred_clearance=3.0)
    assert not grid.path((3, 5), (11, 5))


def test_neither_search_nor_pruning_can_cut_a_blocked_corner():
    occupied = np.array([[False, True], [False, False]])
    grid = PlanningGrid(occupied, 1.0, 0.0, 0.0)
    assert grid.path((0, 0), (1, 1)) == [(0, 0), (0, 1), (1, 1)]
    occupied[1, 0] = True
    grid = PlanningGrid(occupied, 1.0, 0.0, 0.0)
    assert not grid.path((0, 0), (1, 1))


def test_blocked_goal_uses_reachable_side_but_free_goal_is_not_replaced():
    occupied = np.zeros((9, 10), dtype=bool)
    occupied[:, 4:7] = True
    grid = PlanningGrid(occupied, 1.0, 0.0, 0.0)
    start = (1, 4)
    assert grid.nearest_free((6, 4), 3.0, reachable_from=start) == (3, 4)
    assert grid.nearest_free((6, 4), 2.9, reachable_from=start) is None
    goal = grid.nearest_free((7, 4), 5.0, reachable_from=start)
    assert goal == (7, 4) and not grid.path(start, goal)
    assert grid.nearest_free((6, 4), 3.0) is None


def test_snap_distance_is_circular_and_zero_disables_snapping():
    occupied = np.array([[True, True], [True, False]])
    grid = PlanningGrid(occupied, 1.0, 0.0, 0.0)
    assert grid.nearest_free((0, 0), 1.0, reachable_from=(1, 1)) is None
    assert grid.nearest_free((1, 0), 0.0, reachable_from=(1, 1)) is None


def test_snap_includes_exact_radius_with_ros_resolution():
    occupied = np.array([[False, True, True, True]])
    grid = PlanningGrid(occupied, float(np.float32(0.05)), 0.0, 0.0)
    assert grid.nearest_free((3, 0), 0.15, reachable_from=(0, 0)) == (0, 0)
