
import heapq
import numpy as np
import cv2


# ==========================================
# 1. MAP CONFIGURATION
# ==========================================

MAP_WIDTH_CM = 840
MAP_HEIGHT_CM = 480
CELL_SIZE_CM = 10

GRID_COLS = MAP_WIDTH_CM // CELL_SIZE_CM  # 84
GRID_ROWS = MAP_HEIGHT_CM // CELL_SIZE_CM  # 48

# 1 = Walkable
# 0 = Wall

def build_grid():
    """Create the T-junction occupancy grid."""

    grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.uint8)

    # Horizontal corridor: x = 0 to 840, y = 0 to 120
    grid[0:12, 0:84] = 1

    # Vertical corridor: x = 360 to 480, y = 120 to 480
    grid[12:48, 36:48] = 1

    return grid


OCCUPANCY_GRID = build_grid()


# Currently active beacons (centimetres)
ACTIVE_BEACONS = {
    "B1": (0, 60),
    "B2": (420, 60)
}


# ==========================================
# 2. CHECK WALKABILITY
# ==========================================

def is_walkable(x_arr, y_arr):
    """
    Check whether multiple positions are walkable.

    Inputs:
        x_arr: 1D NumPy array of X coordinates in cm.
        y_arr: 1D NumPy array of Y coordinates in cm.

    Output:
        1D Boolean NumPy array.
    """

    x_arr = np.asarray(x_arr, dtype=float)
    y_arr = np.asarray(y_arr, dtype=float)

    if x_arr.ndim != 1 or y_arr.ndim != 1:
        raise ValueError("Coordinates must be 1D arrays.")

    if x_arr.shape != y_arr.shape:
        raise ValueError("X and Y arrays must have equal lengths.")

    # Check map boundaries
    valid = (
        np.isfinite(x_arr)
        & np.isfinite(y_arr)
        & (x_arr >= 0)
        & (x_arr < MAP_WIDTH_CM)
        & (y_arr >= 0)
        & (y_arr < MAP_HEIGHT_CM)
    )

    # Convert centimetres to grid indices
    grid_x = np.zeros(len(x_arr), dtype=int)
    grid_y = np.zeros(len(y_arr), dtype=int)

    grid_x[valid] = (x_arr[valid] // CELL_SIZE_CM).astype(int)
    grid_y[valid] = (y_arr[valid] // CELL_SIZE_CM).astype(int)

    # Vectorized NumPy lookup
    result = np.zeros(len(x_arr), dtype=bool)

    result[valid] = (
        OCCUPANCY_GRID[grid_y[valid], grid_x[valid]] == 1
    )

    return result


# ==========================================
# 3. FIND NEAREST WALKABLE CELL
# ==========================================

def nearest_walkable_cell(x, y):
    """Find the nearest walkable grid cell to a position."""

    walkable_cells = np.argwhere(OCCUPANCY_GRID == 1)

    # Convert grid positions into centimetre cell centres
    cell_centres = np.column_stack((
        walkable_cells[:, 1] * CELL_SIZE_CM + CELL_SIZE_CM / 2,
        walkable_cells[:, 0] * CELL_SIZE_CM + CELL_SIZE_CM / 2
    ))

    distances = (
        (cell_centres[:, 0] - x) ** 2
        + (cell_centres[:, 1] - y) ** 2
    )

    nearest_index = np.argmin(distances)

    row, col = walkable_cells[nearest_index]

    return int(col), int(row)


# ==========================================
# 4. A* PATHFINDING
# ==========================================

def get_path(start_xy, goal_xy):
    """
    Find a route using the A* algorithm.

    Inputs:
        start_xy: (x, y) starting position in cm.
        goal_xy: (x, y) destination in cm.

    Output:
        List of waypoint tuples in centimetres.
        Returns [] if unreachable.
    """

    sx, sy = start_xy
    gx, gy = goal_xy

    if not all(np.isfinite(v) for v in (sx, sy, gx, gy)):
        return []

    # Convert coordinates into grid indices
    start_col = int(np.floor(sx / CELL_SIZE_CM))
    start_row = int(np.floor(sy / CELL_SIZE_CM))

    goal_col = int(np.floor(gx / CELL_SIZE_CM))
    goal_row = int(np.floor(gy / CELL_SIZE_CM))

    # Snap invalid or wall-occupied start to nearest corridor cell
    start_valid = (
        0 <= sx < MAP_WIDTH_CM
        and 0 <= sy < MAP_HEIGHT_CM
        and OCCUPANCY_GRID[start_row, start_col] == 1
    )

    if start_valid:
        start = (start_col, start_row)
    else:
        start = nearest_walkable_cell(sx, sy)

    # Goal must be inside a walkable cell
    if not (
        0 <= gx < MAP_WIDTH_CM
        and 0 <= gy < MAP_HEIGHT_CM
    ):
        return []

    if OCCUPANCY_GRID[goal_row, goal_col] != 1:
        return []

    goal = (goal_col, goal_row)

    # A* uses four-directional movement
    directions = [
        (0, 1),
        (0, -1),
        (1, 0),
        (-1, 0)
    ]

    def heuristic(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    open_list = []
    heapq.heappush(open_list, (0, start))

    came_from = {}
    g_score = {start: 0}

    visited = set()

    while open_list:

        _, current = heapq.heappop(open_list)

        if current in visited:
            continue

        if current == goal:
            # Reconstruct the path
            path = [current]

            while current in came_from:
                current = came_from[current]
                path.append(current)

            path.reverse()

            # Convert grid cells to centimetre coordinates
            return [
                (
                    col * CELL_SIZE_CM + CELL_SIZE_CM / 2,
                    row * CELL_SIZE_CM + CELL_SIZE_CM / 2
                )
                for col, row in path
            ]

        visited.add(current)

        for dx, dy in directions:

            nx = current[0] + dx
            ny = current[1] + dy

            if not (
                0 <= nx < GRID_COLS
                and 0 <= ny < GRID_ROWS
            ):
                continue

            if OCCUPANCY_GRID[ny, nx] == 0:
                continue

            neighbour = (nx, ny)

            if neighbour in visited:
                continue

            tentative_g = g_score[current] + 1

            if tentative_g < g_score.get(neighbour, float("inf")):

                came_from[neighbour] = current
                g_score[neighbour] = tentative_g

                f_score = tentative_g + heuristic(neighbour, goal)

                heapq.heappush(
                    open_list,
                    (f_score, neighbour)
                )

    return []


# ==========================================
# 5. OPENCV VISUALIZATION
# ==========================================

def visualize_path(path, start_xy, goal_xy):
    """Display the occupancy grid and A* path."""

    # Convert grid to image.
    # Flip vertically because map coordinates start at bottom-left.
    image = np.flipud(OCCUPANCY_GRID * 255)

    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    # Enlarge the image for easier viewing
    scale = 10

    image = cv2.resize(
        image,
        (GRID_COLS * scale, GRID_ROWS * scale),
        interpolation=cv2.INTER_NEAREST
    )

    def to_pixel(point):
        x, y = point

        px = int(x / CELL_SIZE_CM * scale)
        py = int((MAP_HEIGHT_CM - y) / CELL_SIZE_CM * scale)

        return px, py

    # Draw A* path
    if path:
        points = np.array(
            [to_pixel(p) for p in path],
            dtype=np.int32
        )

        cv2.polylines(
            image,
            [points],
            False,
            (0, 0, 255),
            3
        )

    # Draw start and destination
    start_pixel = to_pixel(start_xy)
    goal_pixel = to_pixel(goal_xy)

    cv2.circle(image, start_pixel, 6, (0, 255, 0), -1)
    cv2.circle(image, goal_pixel, 6, (255, 0, 0), -1)

    # Draw active beacon positions
    for name, position in ACTIVE_BEACONS.items():
        px, py = to_pixel(position)

        cv2.circle(image, (px, py), 5, (0, 255, 255), -1)

        cv2.putText(
            image,
            name,
            (px + 5, py - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 0),
            1
        )

    cv2.imshow("Indoor T-Junction Navigation", image)

    print("Press any key inside the image window to close.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ==========================================
# 6. MAIN TEST
# ==========================================

if __name__ == "__main__":

    start = (1160, 1160)
    goal = (420, 420)

    print("Occupancy Grid Shape:", OCCUPANCY_GRID.shape)

    # Test walkability
    test_x = np.array([60, 420, 800, 900])
    test_y = np.array([60, 60, 60, 100])

    print("\nWalkability Results:")
    print(is_walkable(test_x, test_y))

    # Calculate route
    path = get_path(start, goal)

    print("\nA* Waypoint List:")
    print(path)

    print("\nTotal Waypoints:", len(path))

    if path:
        visualize_path(path, start, goal)
    else:
        print("No valid route found.")
