import heapq
import math

import numpy as np
from scipy import ndimage


Cell = tuple[int, int]
_DIAGONAL = math.sqrt(2.0)
_STEPS = (
    (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
    (-1, -1, _DIAGONAL), (-1, 1, _DIAGONAL), (1, -1, _DIAGONAL), (1, 1, _DIAGONAL),
)


def _heuristic(cell: Cell, goal: Cell) -> float:
    dx, dy = abs(goal[0] - cell[0]), abs(goal[1] - cell[1])
    return max(dx, dy) + (_DIAGONAL - 1.0) * min(dx, dy)


class PlanningGrid:
    def __init__(
        self, occupied: np.ndarray, resolution: float, inflation_radius: float,
        preferred_clearance: float,
    ) -> None:
        self.resolution = resolution
        self.height, self.width = occupied.shape
        # Chessboard distance preserves square inflation. The map edge is also a wall.
        distance = ndimage.distance_transform_cdt(np.pad(~occupied, 1), metric="chessboard")[1:-1, 1:-1]
        blocked = max(0, math.ceil(inflation_radius / resolution))
        self._preferred = max(blocked + 1, math.ceil(preferred_clearance / resolution))
        # A legal diagonal always has a two-step cardinal alternative, so four-connected
        # components describe exactly which destinations A* can reach.
        regions, _ = ndimage.label(distance > blocked)
        # Scalar lookups in the search loop need Python integers, not NumPy scalars.
        self._clearance = memoryview(distance)
        self._regions = memoryview(regions)

    def nearest_free(
        self, cell: Cell, max_radius_m: float, *, reachable_from: Cell | None = None
    ) -> Cell | None:
        x, y = cell
        if self._regions[y, x]:
            return cell
        if reachable_from is None and not self._clearance[y, x]:
            return None  # Never start a drive from inside a wall or unknown space.

        # OccupancyGrid resolution is float32. Include cells exactly on the radius.
        radius_sq = math.floor((max(0.0, max_radius_m) / self.resolution) ** 2
                               * (1.0 + np.finfo(np.float32).eps))
        limit = math.isqrt(radius_sq)
        region = None
        if reachable_from is not None:
            region = self._regions[reachable_from[1], reachable_from[0]]
        best = None
        best_sq = math.inf
        for cy in range(max(0, y - limit), min(self.height, y + limit + 1)):
            for cx in range(max(0, x - limit), min(self.width, x + limit + 1)):
                d_sq = (cx - x) ** 2 + (cy - y) ** 2
                if d_sq >= best_sq or d_sq > radius_sq:
                    continue
                candidate = self._regions[cy, cx]
                if not candidate or (region is not None and candidate != region):
                    continue
                if reachable_from is None and not self._visible(cell, (cx, cy), 1):
                    continue
                best, best_sq = (cx, cy), d_sq
        return best

    def _weight(self, x: int, y: int) -> float:
        clearance = self._clearance[y, x]
        return 1.0 if clearance >= self._preferred else (self._preferred / clearance) ** 2

    def path(self, start: Cell, goal: Cell) -> list[Cell]:
        region = self._regions[start[1], start[0]]
        if not region or region != self._regions[goal[1], goal[0]]:
            return []
        if start == goal:
            return [start]
        if self._visible(start, goal, self._preferred):
            return [start, goal]

        queue = [(0.0, 0.0, start)]
        parent: dict[Cell, Cell] = {}
        costs = {start: 0.0}
        while queue:
            _, cost, current = heapq.heappop(queue)
            if cost > costs[current]:
                continue
            if current == goal:
                path = [goal]
                while current != start:
                    current = parent[current]
                    path.append(current)
                path.reverse()
                return self._prune(path)

            x, y = current
            weight = self._weight(x, y)
            for dx, dy, length in _STEPS:
                nx, ny = x + dx, y + dy
                if not (0 <= nx < self.width and 0 <= ny < self.height and self._regions[ny, nx]):
                    continue
                if dx and dy and not (self._regions[y, nx] and self._regions[ny, x]):
                    continue
                neighbor = (nx, ny)
                new_cost = cost + length * (weight + self._weight(nx, ny)) / 2.0
                if new_cost >= costs.get(neighbor, math.inf):
                    continue
                parent[neighbor] = current
                costs[neighbor] = new_cost
                heapq.heappush(queue, (new_cost + _heuristic(neighbor, goal), new_cost, neighbor))
        return []

    def _prune(self, path: list[Cell]) -> list[Cell]:
        bends = [path[0]]
        for i in range(1, len(path) - 1):
            ax, ay = path[i - 1]
            bx, by = path[i]
            cx, cy = path[i + 1]
            if (bx - ax, by - ay) != (cx - bx, cy - by):
                bends.append(path[i])
        bends.append(path[-1])

        # Only shortcut in open space. In a pinch, keep the route A* centered.
        result = [bends[0]]
        for i in range(2, len(bends)):
            if not self._visible(result[-1], bends[i], self._preferred):
                result.append(bends[i - 1])
        result.append(bends[-1])
        return result

    def _visible(self, start: Cell, goal: Cell, clearance: int) -> bool:
        """Check every cell touched by the segment between two cell centers."""
        x, y = start
        dx, dy = goal[0] - x, goal[1] - y
        sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
        dx, dy = abs(dx), abs(dy)
        # Compare distances to the next grid boundaries in integer units. A tie
        # crosses a corner, so both cells beside the diagonal must also be clear.
        cross_x, cross_y = dy, dx
        while self._clearance[y, x] >= clearance:
            if (x, y) == goal:
                return True
            if cross_x == cross_y:
                if min(self._clearance[y, x + sx], self._clearance[y + sy, x]) < clearance:
                    return False
            step_x, step_y = cross_x <= cross_y, cross_y <= cross_x
            if step_x:
                x += sx
                cross_x += 2 * dy
            if step_y:
                y += sy
                cross_y += 2 * dx
        return False
