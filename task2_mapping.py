import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


# ==========================================
# Week 5 - Task 2
# Occupancy Grid Mapping
# Jing Yujuan - 2024010236
# ==========================================


# Bresenham ray traversal
def line(x, y, X, Y):

    dx = abs(X - x)
    dy = -abs(Y - y)

    sx = 1 if x < X else -1
    sy = 1 if y < Y else -1

    e = dx + dy

    while True:

        yield x, y

        if (x, y) == (X, Y):
            break

        t = 2 * e

        if t >= dy:
            e += dy
            x += sx

        if t <= dx:
            e += dx
            y += sy


# ==========================================
# Log-Odds probability update
# ==========================================

def update(L, seen, path):

    for i, (x, y) in enumerate(path):

        if not (
            0 <= x < L.shape[1]
            and 0 <= y < L.shape[0]
        ):
            raise IndexError((x, y))

        hit = i == len(path) - 1

        old = L[y, x]

        if hit:
            increment = 0.85
        else:
            increment = -0.4

        new = max(
            -4,
            min(4, old + increment)
        )

        L[y, x] = new
        seen[y, x] = True

        probability = 1 / (
            1 + math.exp(-new)
        )

        kind = "hit" if hit else "free"

        yield x, y, kind, old, new, probability


# ==========================================
# Main program
# ==========================================

def main():

    if len(sys.argv) > 1:
        folder = sys.argv[1]
    else:
        folder = "res_010"

    d = Path("results") / folder

    # Read grid configuration
    g = json.loads(
        (d / "grid.json").read_text()
    )

    # Initialize evidence array
    L = np.zeros(
        (g["height"], g["width"])
    )

    # Initialize observation mask
    seen = np.zeros_like(
        L,
        dtype=bool
    )

    paths = {}

    # Read grid coordinates
    with (d / "grid_pairs.csv").open() as f:

        reader = csv.reader(f)

        next(reader)

        for row in reader:

            bid, sc, sr, ec, er = map(int, row)

            paths[bid] = list(
                line(sc, sr, ec, er)
            )

    # Save text files
    def log(name, rows):

        text = "\n".join(rows) + "\n"

        (d / name).write_text(text)

    # ======================================
    # Step 1: Ray traversal
    # ======================================

    path_records = []

    for b, p in paths.items():

        path_records.append(
            f"Beam {b:2}: "
            f"{p[0]} -> {p[-1]} "
            f"cells={len(p)}"
        )

    log("paths.txt", path_records)

    # ======================================
    # Step 2: Probability updates
    # ======================================

    trace = [
        "Beam 10   col row type   before  after  P(occ)"
    ]

    with (d / "updates.csv").open(
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "beam_id",
            "col",
            "row",
            "type",
            "before",
            "after",
            "probability"
        ])

        for b, p in paths.items():

            for x, y, k, a, z, q in update(
                L, seen, p
            ):

                writer.writerow([
                    b, x, y, k, a, z, q
                ])

                # Detailed records for Beam 10
                if b == 10:

                    trace.append(
                        f"          "
                        f"{x:3} {y:3} "
                        f"{k:5} "
                        f"{a:6.2f} "
                        f"{z:6.2f} "
                        f"{q:.4f}"
                    )

    log("beam10.txt", trace)

    # ======================================
    # Step 3: Special case verification
    # ======================================

    A = np.zeros((1, 3))

    S = np.zeros_like(
        A,
        dtype=bool
    )

    # Same start and end cell
    one = list(
        update(
            A, S,
            list(line(0, 0, 0, 0))
        )
    )

    assert len(one) == 1
    assert A[0, 0] == 0.85
    assert S[0, 0]

    # Repeated occupied evidence
    for i in range(8):

        list(
            update(A, S, [(1, 0)])
        )

    # Opposite free evidence
    for i in range(10):

        list(
            update(
                A, S,
                [(1, 0), (0, 0)]
            )
        )

    # Observed but balanced evidence
    assert S[0, 1]
    assert abs(A[0, 1]) < 1e-9

    # Unknown cell
    assert not S[0, 2]
    assert A[0, 2] == 0

    # Check original map
    assert np.all(L[~seen] == 0)

    log("special.txt", [
        "Same cell: one hit, L=0.85 PASS",
        "Cancelled: seen=True, L=0 PASS",
        "Unknown: seen=False, L=0 PASS"
    ])

    # ======================================
    # Step 4: Map statistics
    # ======================================

    n = int(seen.sum())

    total = sum(
        map(len, paths.values())
    )

    stats = [
        f"Beams: {len(paths)}",
        f"Visits: {total}",
        f"Observed: {n}",
        f"Unknown: {L.size - n}",
        f"Repeated visits: {total - n}",
        f"Free: {(L < 0).sum()}",
        f"Occupied: {(L > 0).sum()}",
        f"Total: {L.size}"
    ]

    log("stats.txt", stats)

    print("=" * 50)
    print("TASK 2 - OCCUPANCY GRID MAPPING")
    print("=" * 50)

    print(*stats, sep="\n")

    # ======================================
    # Step 5: Save occupancy map
    # ======================================

    np.savez_compressed(
        d / "map.npz",
        grid=json.dumps(g),
        L=L,
        seen=seen,
        initial=0.0,
        free=-0.4,
        hit=0.85,
        lower=-4.0,
        upper=4.0
    )

    # ======================================
    # Step 6: Visualization
    # ======================================

    x0, y0 = g["origin_m"]

    X, Y = g["upper_exclusive_m"]

    r = g["resolution_m"]

    # 0 = unknown
    # 1 = free
    # 2 = occupied
    # 3 = balanced

    C = np.select(
        [~seen, L < 0, L > 0],
        [0, 1, 2],
        default=3
    )

    colors = ListedColormap([
        "#bec8d2",
        "#ffffff",
        "#b42318",
        "#e9bc52"
    ])

    for focus in (False, True):

        fig, ax = plt.subplots(
            figsize=(9, 7)
        )

        pic = ax.imshow(
            C,
            origin="lower",
            extent=(x0, X, y0, Y),
            interpolation="nearest",
            cmap=colors,
            vmin=-0.5,
            vmax=3.5
        )

        bar = fig.colorbar(
            pic,
            ax=ax,
            ticks=range(4),
            shrink=0.65
        )

        bar.ax.set_yticklabels([
            "Unknown",
            "Free",
            "Occupied",
            "Balanced"
        ])

        # Highlight Beam 10

        x, y = (
            np.array(paths[10]).T + 0.5
        ) * r

        ax.plot(
            x + x0,
            y + y0,
            "o-" if focus else "-",
            color="#0069b4",
            ms=4,
            label="Beam 10"
        )

        ax.plot(
            x0 + x[-1],
            y0 + y[-1],
            "rx",
            ms=10,
            label="Hit"
        )

        ax.plot(
            x0 + x[0],
            y0 + y[0],
            "k*",
            ms=12,
            label="Start"
        )

        if focus:

            ax.set_xlim(
                min(x) + x0 - 3*r,
                max(x) + x0 + 3*r
            )

            ax.set_ylim(
                min(y) + y0 - 3*r,
                max(y) + y0 + 3*r
            )

        ax.set_xlabel("Base X (m)")
        ax.set_ylabel("Base Y (m)")

        ax.set_title(
            f"Occupancy grid | {r} m/cell"
        )

        ax.legend(loc="upper right")

        fig.tight_layout()

        if focus:
            filename = "beam10.png"
        else:
            filename = "map.png"

        fig.savefig(
            d / filename,
            dpi=180
        )

        plt.close(fig)

    print()
    print("Map saved successfully.")
    print("Visualization completed.")
    print("TASK 2 COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
