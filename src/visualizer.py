"""
Visualization utilities for Catan Visualizer:
- 2D digital Catan board renderer (reusable for both Frame-0 calibration and live move updates).
- Multi-panel diagnostic view for calibration verification.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import RegularPolygon


DIGITAL_COLORS = {
    "Wood":   "#2E6F40",
    "Sheep":  "#90D850",
    "Wheat":  "#F2C94C",
    "Brick":  "#D1603D",
    "Ore":    "#7D8491",
    "Desert": "#E5D3B3",
}


def render_digital_board(ax, digital_board: list, title: str = "Digital Catan Board"):
    """Draws the virtual 2D Catan board onto a Matplotlib axis."""
    ax.set_facecolor("#2B7BBA")
    hex_r = 1.0

    for t in digital_board:
        q, r = t["q"], t["r"]
        # Pointy-top axial to Cartesian (flip y so r=-2 renders at the top)
        x = hex_r * np.sqrt(3) * (q + r / 2.0)
        y = -hex_r * 1.5 * r

        poly = RegularPolygon(
            (x, y),
            numVertices=6,
            radius=hex_r * 0.96,
            orientation=0,
            facecolor=DIGITAL_COLORS[t["resource"]],
            edgecolor="#222222",
            linewidth=2,
        )
        ax.add_patch(poly)
        ax.text(
            x, y + 0.18, t["resource"],
            ha="center", va="center", fontsize=10, fontweight="bold", color="#111111",
        )
        ax.text(
            x, y - 0.18, f"#{t['id']} ({t['confidence']:+.2f})",
            ha="center", va="center", fontsize=8, color="#222222",
        )

    ax.set_xlim(-5.2, 5.2)
    ax.set_ylim(-5.2, 5.2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)


def visualize_calibration_pipeline(
    frame_rgb: np.ndarray,
    src_pts: np.ndarray,
    warped_rgb: np.ndarray,
    ordered_tiles: list,
    digital_board: list,
):
    """Displays a 3-panel summary: raw corners, segmented tiles, and digital board."""
    corners_viz = frame_rgb.copy()
    for i, (x, y) in enumerate(src_pts.astype(int)):
        cv2.circle(corners_viz, (x, y), 14, (255, 0, 0), -1)
        cv2.putText(
            corners_viz, str(i), (x + 18, y + 10),
            cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 0), 3,
        )

    tiles_viz = warped_rgb.copy()
    for t in ordered_tiles:
        cv2.drawContours(tiles_viz, [t["contour"]], -1, (255, 0, 255), 3)
        cx, cy = int(t["center"][0]), int(t["center"][1])
        cv2.putText(
            tiles_viz, str(t["id"]), (cx - 14, cy + 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 0), 2,
        )

    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    axes[0].imshow(corners_viz)
    axes[0].set_title("1. Raw Keyframe & 6 Outer Corners")
    axes[0].axis("off")

    axes[1].imshow(tiles_viz)
    axes[1].set_title(f"2. Warped Board + {len(ordered_tiles)} SAM2 Tiles")
    axes[1].axis("off")

    render_digital_board(axes[2], digital_board, title="3. Digital Board (Fused CLIP + Color)")
    plt.tight_layout()
    plt.show()