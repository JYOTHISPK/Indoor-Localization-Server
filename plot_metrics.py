import sys
import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from map_nav import OCCUPANCY_GRID, CELL_SIZE_CM

# Ground truth L-turn centerline segments: (x1, y1) -> (x2, y2) in cm
GT_SEGMENTS = [
    ((0.0, 60.0), (420.0, 60.0)),    # Horizontal corridor (B1 -> B2)
    ((420.0, 60.0), (420.0, 420.0)), # Vertical corridor (B2 -> Goal)
]

BEACONS = {"B1": (0, 60), "B2": (420, 60)}
GOAL = (420, 420)


def load_csv(filepath):
    xs, ys = [], []
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            xs.append(float(row["x_cm"]))
            ys.append(float(row["y_cm"]))
    return np.column_stack((xs, ys))


def point_to_segment_dist(pts, p1, p2):
    """Vectorized minimum Euclidean distance from points (N, 2) to segment p1->p2."""
    a = np.array(p1, dtype=float)
    b = np.array(p2, dtype=float)
    ab = b - a
    ab_len_sq = np.dot(ab, ab)
    t = np.clip(np.dot(pts - a, ab) / ab_len_sq, 0.0, 1.0)
    proj = a + np.outer(t, ab)
    return np.linalg.norm(pts - proj, axis=1)


def compute_errors(pts):
    """Distance of each estimated point to the nearest ground-truth centerline segment."""
    dists = np.column_stack([point_to_segment_dist(pts, s[0], s[1]) for s in GT_SEGMENTS])
    min_err = np.min(dists, axis=1)
    return {
        "rmse": float(np.sqrt(np.mean(min_err ** 2))),
        "mean": float(np.mean(min_err)),
        "median": float(np.median(min_err)),
        "max": float(np.max(min_err)),
        "errors": min_err,
    }


def main():
    if len(sys.argv) < 2:
        print("Usage: python plot_metrics.py logs/run_fused.csv [logs/run_pdr_only.csv]")
        sys.exit(1)

    fused_path = sys.argv[1]
    pdr_path = sys.argv[2] if len(sys.argv) >= 3 else None

    fused_pts = load_csv(fused_path)
    fused_stats = compute_errors(fused_pts)

    print(f"\n--- FUSED (BLE + IMU + Map) [{os.path.basename(fused_path)}] ---")
    print(f"Samples : {len(fused_pts)}")
    print(f"RMSE    : {fused_stats['rmse']:.2f} cm")
    print(f"Mean    : {fused_stats['mean']:.2f} cm")
    print(f"Median  : {fused_stats['median']:.2f} cm")
    print(f"Max     : {fused_stats['max']:.2f} cm")

    pdr_pts, pdr_stats = None, None
    if pdr_path:
        pdr_pts = load_csv(pdr_path)
        pdr_stats = compute_errors(pdr_pts)
        improv = ((pdr_stats["rmse"] - fused_stats["rmse"]) / pdr_stats["rmse"]) * 100.0
        print(f"\n--- PDR-ONLY [{os.path.basename(pdr_path)}] ---")
        print(f"RMSE    : {pdr_stats['rmse']:.2f} cm")
        print(f"Mean    : {pdr_stats['mean']:.2f} cm")
        print(f"Max     : {pdr_stats['max']:.2f} cm")
        print(f"\n>>> Fused RMSE Improvement over PDR-only: {improv:.1f}%")

    # --- PLOT ---
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

    # Render T-junction occupancy grid (gray walkable, black walls)
    h, w = OCCUPANCY_GRID.shape
    extent = [0, w * CELL_SIZE_CM, 0, h * CELL_SIZE_CM]
    ax.imshow(OCCUPANCY_GRID, origin="lower", extent=extent, cmap="gray", vmin=0, vmax=2.5, alpha=0.85)

    # Ground Truth centerline
    gt_x = [0, 420, 420]
    gt_y = [60, 60, 420]
    ax.plot(gt_x, gt_y, linestyle="--", color="lime", linewidth=2.2, label="Ground Truth Path")

    # PDR-only path (optional)
    if pdr_pts is not None:
        ax.plot(pdr_pts[:, 0], pdr_pts[:, 1], color="orange", linewidth=1.8, alpha=0.85,
                label=f"PDR-Only (RMSE: {pdr_stats['rmse']:.1f} cm)")

    # Fused path
    ax.plot(fused_pts[:, 0], fused_pts[:, 1], color="cyan", marker="o", markersize=3.5, linewidth=2.2,
            label=f"Fused PF (RMSE: {fused_stats['rmse']:.1f} cm)")

    # Beacons & Goal
    for name, (bx, by) in BEACONS.items():
        ax.scatter(bx, by, color="dodgerblue", s=90, edgecolors="white", zorder=5)
        ax.text(bx + 12, by - 22, name, color="white", fontsize=9, fontweight="bold")

    ax.scatter(GOAL[0], GOAL[1], color="magenta", s=110, marker="*", edgecolors="white", zorder=5, label="Goal")

    ax.set_title("T-Junction Indoor Localization Trajectory & Accuracy", fontsize=13, fontweight="bold")
    ax.set_xlabel("X Position (cm)")
    ax.set_ylabel("Y Position (cm)")
    ax.set_xlim(-10, w * CELL_SIZE_CM)
    ax.set_ylim(-10, h * CELL_SIZE_CM)
    ax.set_aspect("equal")
    ax.legend(loc="upper left", framealpha=0.9)
    ax.grid(True, linestyle=":", alpha=0.3)

    out_path = os.path.join("logs", "trajectory_plot.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    print(f"\nSaved high-res plot to: {out_path}")
    plt.show()


if __name__ == "__main__":
    main()