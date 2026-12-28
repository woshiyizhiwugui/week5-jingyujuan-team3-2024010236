import csv
import json
import math
import os
from decimal import Decimal

# ==========================================
# Week 5 - Task 1
# Grid Coordinate Transformation
# Name: Jing Yujuan
# Student ID: 2024010236
# ==========================================

D = Decimal

# Grid parameters
resolution = D("0.10")
margin = D("0.50")

output_dir = "results/res_010"

os.makedirs(output_dir, exist_ok=True)
os.makedirs("images", exist_ok=True)
os.makedirs("logs", exist_ok=True)

# ==========================================
# Step 1: Read Week 4 installation parameters
# ==========================================

with open(
    "data/installation.json",
    "r",
    encoding="utf-8"
) as f:
    installation = json.load(f)

# ==========================================
# Step 2: Read Week 4 laser rays
# ==========================================

rays = []

with open(
    "data/points_base.csv",
    "r",
    encoding="utf-8-sig"
) as f:

    reader = csv.DictReader(f)

    for row in reader:

        beam_id = int(row["beam_id"])

        ox = D(row["origin_x_m"])
        oy = D(row["origin_y_m"])

        hx = D(row["hit_x_m"])
        hy = D(row["hit_y_m"])

        rays.append(
            (beam_id, ox, oy, hx, hy)
        )

if not rays:
    raise ValueError("No laser rays found")

if installation["parent_frame"] != "base_link":
    raise ValueError("Incorrect coordinate frame")

if len(set(r[0] for r in rays)) != len(rays):
    raise ValueError("Duplicate beam IDs")

for beam_id, ox, oy, hx, hy in rays:

    if not all(
        v.is_finite() for v in (ox, oy, hx, hy)
    ):
        raise ValueError("Invalid coordinates")

    if ox != D(str(installation["translation_x_m"])):
        raise ValueError("Incorrect X origin")

    if oy != D(str(installation["translation_y_m"])):
        raise ValueError("Incorrect Y origin")

# ==========================================
# Step 3: Calculate coordinate ranges
# ==========================================

origin_x = [r[1] for r in rays]
origin_y = [r[2] for r in rays]

hit_x = [r[3] for r in rays]
hit_y = [r[4] for r in rays]

all_x = origin_x + hit_x
all_y = origin_y + hit_y

min_x = min(all_x)
max_x = max(all_x)

min_y = min(all_y)
max_y = max(all_y)

# ==========================================
# Step 4: Determine map boundaries
# ==========================================

alignment = D("0.10")

map_x = (
    math.floor((min_x - margin) / alignment)
    * alignment
)

map_y = (
    math.floor((min_y - margin) / alignment)
    * alignment
)

upper_x = (
    math.ceil((max_x + margin) / alignment)
    * alignment
)

upper_y = (
    math.ceil((max_y + margin) / alignment)
    * alignment
)

width = int((upper_x - map_x) / resolution)
height = int((upper_y - map_y) / resolution)

total_cells = width * height

# ==========================================
# Step 5: Display grid parameters
# ==========================================

parameters = []

parameters.append("=" * 60)
parameters.append("04 - GRID PARAMETERS")
parameters.append("=" * 60)

parameters.append("Student: Jing Yujuan")
parameters.append("Student ID: 2024010236")
parameters.append("Coordinate frame: base_link")

parameters.append(
    f"Total beams: {len(rays)}"
)

parameters.append(
    f"Origin X range: [{min(origin_x)}, {max(origin_x)}]"
)

parameters.append(
    f"Origin Y range: [{min(origin_y)}, {max(origin_y)}]"
)

parameters.append(
    f"Hit X range: [{min(hit_x)}, {max(hit_x)}]"
)

parameters.append(
    f"Hit Y range: [{min(hit_y)}, {max(hit_y)}]"
)

parameters.append(
    f"Resolution: {resolution} m/cell"
)

parameters.append(
    f"Minimum margin: {margin} m"
)

parameters.append(
    f"Map origin: ({map_x}, {map_y})"
)

parameters.append(
    f"Map X range: [{map_x}, {upper_x})"
)

parameters.append(
    f"Map Y range: [{map_y}, {upper_y})"
)

parameters.append(f"Map width: {width} cells")
parameters.append(f"Map height: {height} cells")
parameters.append(f"Total cells: {total_cells}")

parameters.append("X coordinate -> Column")
parameters.append("Y coordinate -> Row")
parameters.append("Array indexing: grid[row, column]")

parameter_text = "\n".join(parameters)

print(parameter_text)

with open(
    output_dir + "/parameters.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(parameter_text + "\n")

# Save grid configuration

grid_config = {
    "frame_id": "base_link",
    "origin_m": [float(map_x), float(map_y)],
    "upper_exclusive_m": [
        float(upper_x),
        float(upper_y)
    ],
    "width": width,
    "height": height,
    "resolution_m": float(resolution),
    "margin_m": float(margin),
    "indexing": "array[row_y, col_x]"
}

with open(
    output_dir + "/grid.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(grid_config, f, indent=4)

# ==========================================
# Step 6: World to grid transformation
# ==========================================

def world_to_grid(x, y):

    x = D(str(x))
    y = D(str(y))

    # Check boundaries before array access
    if x < map_x or x >= upper_x:
        return None

    if y < map_y or y >= upper_y:
        return None

    col = math.floor((x - map_x) / resolution)
    row = math.floor((y - map_y) / resolution)

    if not (0 <= col < width):
        return None

    if not (0 <= row < height):
        return None

    return col, row


# ==========================================
# Step 7: Grid to world transformation
# ==========================================

def grid_to_world(col, row):

    if not (0 <= col < width):
        raise IndexError("Column outside map")

    if not (0 <= row < height):
        raise IndexError("Row outside map")

    x = map_x + (D(col) + D("0.5")) * resolution

    y = map_y + (D(row) + D("0.5")) * resolution

    return x, y


# ==========================================
# Step 8: Convert all laser rays
# ==========================================

grid_pairs = []

print()
print("=" * 60)
print("05 - GRID COORDINATE TRANSFORMATION")
print("=" * 60)

for beam_id, ox, oy, hx, hy in rays:

    start = world_to_grid(ox, oy)
    end = world_to_grid(hx, hy)

    if start is None or end is None:
        raise ValueError(
            f"Beam {beam_id} outside the map"
        )

    sc, sr = start
    ec, er = end

    grid_pairs.append(
        (beam_id, sc, sr, ec, er)
    )

    print(
        f"Beam {beam_id:2d} | "
        f"Start=({sc:2d}, {sr:2d}) | "
        f"Hit=({ec:2d}, {er:2d})"
    )

# Save grid coordinates

with open(
    output_dir + "/grid_pairs.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "beam_id",
        "start_col",
        "start_row",
        "hit_col",
        "hit_row"
    ])

    writer.writerows(grid_pairs)

print()
print("Grid coordinate table saved.")

# ==========================================
# Step 9: Boundary tests
# ==========================================

epsilon = D("0.0001")

tests = [
    (
        "Lower left origin",
        map_x,
        map_y,
        (0, 0)
    ),
    (
        "Inside upper right",
        upper_x - epsilon,
        upper_y - epsilon,
        (width - 1, height - 1)
    ),
    (
        "Upper right boundary",
        upper_x,
        upper_y,
        None
    ),
    (
        "Right boundary",
        upper_x,
        map_y,
        None
    ),
    (
        "Top boundary",
        map_x,
        upper_y,
        None
    ),
    (
        "Negative X overflow",
        map_x - epsilon,
        map_y,
        None
    ),
    (
        "Negative Y overflow",
        map_x,
        map_y - epsilon,
        None
    )
]

boundary_log = []

boundary_log.append("=" * 65)
boundary_log.append("06 - BOUNDARY TESTS")
boundary_log.append("=" * 65)

passed = 0

for name, x, y, expected in tests:

    result = world_to_grid(x, y)

    if result == expected:
        status = "PASS"
        passed += 1
    else:
        status = "FAIL"

    line = (
        f"{name:22s} | "
        f"Result: {str(result):10s} | "
        f"{status}"
    )

    boundary_log.append(line)

boundary_log.append("")
boundary_log.append(
    f"Passed tests: {passed}/{len(tests)}"
)

boundary_log.append(
    "None means rejected before array access."
)

boundary_text = "\n".join(boundary_log)

print()
print(boundary_text)

with open(
    output_dir + "/boundary.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(boundary_text + "\n")

if passed != len(tests):
    raise ValueError("Boundary test failed")

# ==========================================
# Step 10: Cell center error checking
# ==========================================

error_log = []

error_log.append("=" * 72)
error_log.append("07 - CELL CENTER ERROR VERIFICATION")
error_log.append("=" * 72)

error_log.append(
    "Beam     Start_dx    Start_dy      Hit_dx      Hit_dy"
)

max_dx = D("0")
max_dy = D("0")

details = []

for beam_id, ox, oy, hx, hy in rays:

    sc, sr = world_to_grid(ox, oy)
    ec, er = world_to_grid(hx, hy)

    start_x, start_y = grid_to_world(sc, sr)
    end_x, end_y = grid_to_world(ec, er)

    start_dx = abs(ox - start_x)
    start_dy = abs(oy - start_y)

    hit_dx = abs(hx - end_x)
    hit_dy = abs(hy - end_y)

    max_dx = max(max_dx, start_dx, hit_dx)
    max_dy = max(max_dy, start_dy, hit_dy)

    if world_to_grid(start_x, start_y) != (sc, sr):
        raise ValueError("Start cell mismatch")

    if world_to_grid(end_x, end_y) != (ec, er):
        raise ValueError("Hit cell mismatch")

    error_log.append(
        f"{beam_id:4d} "
        f"{start_dx:12.9f} "
        f"{start_dy:12.9f} "
        f"{hit_dx:12.9f} "
        f"{hit_dy:12.9f}"
    )

    details.append([
        beam_id,
        "start",
        ox, oy,
        sc, sr,
        start_x, start_y,
        start_dx, start_dy
    ])

    details.append([
        beam_id,
        "hit",
        hx, hy,
        ec, er,
        end_x, end_y,
        hit_dx, hit_dy
    ])

limit = resolution / D("2")

error_log.append("")
error_log.append(f"Maximum X error: {max_dx:.9f} m")
error_log.append(f"Maximum Y error: {max_dy:.9f} m")
error_log.append(f"Allowed error: {limit} m")
error_log.append(f"Checked endpoints: {len(details)}")

if max_dx <= limit and max_dy <= limit:
    error_log.append("Verification result: PASS")
else:
    error_log.append("Verification result: FAIL")

error_text = "\n".join(error_log)

print()
print(error_text)

with open(
    output_dir + "/errors.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(error_text + "\n")

# Save detailed center coordinates

with open(
    output_dir + "/center_check.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "beam_id",
        "kind",
        "x_m",
        "y_m",
        "col",
        "row",
        "cx_m",
        "cy_m",
        "abs_dx_m",
        "abs_dy_m"
    ])

    writer.writerows(details)

if max_dx > limit or max_dy > limit:
    raise ValueError("Center verification failed")

print()
print("=" * 60)
print("TASK 1 COMPLETED SUCCESSFULLY")
print("=" * 60)
