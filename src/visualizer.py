import cv2
import numpy as np
from src.grid_geometry import CatanGrid

# Colors in BGR format for OpenCV
TERRAIN_COLORS_BGR = {
    "wood": (45, 110, 45),       # Forest green
    "brick": (50, 75, 175),      # Terracotta red-brown
    "sheep": (85, 195, 115),     # Pasture light green
    "wheat": (55, 200, 240),     # Golden yellow
    "ore": (130, 125, 125),      # Mountain slate gray
    "desert": (145, 205, 230),   # Sand beige
    "unknown": (190, 190, 190),
}

PLAYER_COLORS_BGR = {
    "red": (45, 45, 220),
    "blue": (220, 100, 35),
    "orange": (30, 145, 245),
    "white": (245, 245, 245),
}


def draw_grid_overlay(warped_bgr: np.ndarray, grid: CatanGrid) -> np.ndarray:
    """Draws the 19 hex outlines, IDs, 54 vertices, and 72 edge midpoints onto a warped frame."""
    vis = warped_bgr.copy()

    for hid, poly in grid.hex_polygons.items():
        cv2.polylines(vis, [poly], isClosed=True, color=(0, 255, 255), thickness=2)
        cx, cy = map(int, grid.hex_centers[hid])
        cv2.putText(
            vis, str(hid), (cx - 10, cy + 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA
        )

    for eid, (mx, my) in grid.edge_midpoints.items():
        cv2.circle(vis, (int(mx), int(my)), 4, (255, 180, 0), -1)

    for vid, (vx, vy) in grid.vertices.items():
        cv2.circle(vis, (int(vx), int(vy)), 5, (0, 0, 255), -1)

    return vis


def render_virtual_board(grid: CatanGrid, board_state: dict) -> np.ndarray:
    """
    Renders a canonical virtual Catan board from a state dictionary.

    Expected board_state keys (all optional):
      - hex_terrains: dict[int, str]        e.g. {0: "wood", 1: "wheat", ...}
      - hex_numbers:  dict[int, int]        e.g. {0: 8, 1: 5, ...}
      - robber_hex:   int | None            e.g. 9
      - roads:        dict[int, str]        e.g. {edge_id: "red"}
      - settlements:  dict[int, str]        e.g. {vertex_id: "blue"}
      - cities:       dict[int, str]        e.g. {vertex_id: "orange"}
    """
    size = grid.canvas_size
    canvas = np.full((size, size, 3), (185, 130, 45), dtype=np.uint8)  # Ocean blue

    hex_terrains = board_state.get("hex_terrains", {})
    hex_numbers = board_state.get("hex_numbers", {})
    robber_hex = board_state.get("robber_hex", None)
    roads = board_state.get("roads", {})
    settlements = board_state.get("settlements", {})
    cities = board_state.get("cities", {})

    # 1. Draw the 19 terrain hex tiles
    for hid, poly in grid.hex_polygons.items():
        terrain = hex_terrains.get(hid, "unknown")
        color = TERRAIN_COLORS_BGR.get(terrain, TERRAIN_COLORS_BGR["unknown"])
        cv2.fillPoly(canvas, [poly], color)
        cv2.polylines(canvas, [poly], isClosed=True, color=(210, 225, 235), thickness=4)

        # 2. Draw dice number token (if present)
        cx, cy = map(int, grid.hex_centers[hid])
        if hid in hex_numbers and hex_numbers[hid] is not None:
            num = hex_numbers[hid]
            cv2.circle(canvas, (cx, cy), 22, (220, 235, 245), -1)
            cv2.circle(canvas, (cx, cy), 22, (60, 60, 60), 2)
            text_color = (40, 40, 210) if num in (6, 8) else (30, 30, 30)
            label = str(num)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
            cv2.putText(
                canvas, label, (cx - tw // 2, cy + th // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, text_color, 2, cv2.LINE_AA
            )
        else:
            # Show terrain abbreviation when numbers aren't parsed yet
            tag = terrain[:3].upper()
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.putText(
                canvas, tag, (cx - tw // 2, cy + th // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
            )

    # 3. Draw the robber
    if robber_hex is not None and robber_hex in grid.hex_centers:
        rx, ry = map(int, grid.hex_centers[robber_hex])
        cv2.circle(canvas, (rx + 22, ry - 18), 14, (45, 45, 45), -1)
        cv2.circle(canvas, (rx + 22, ry - 18), 14, (220, 220, 220), 2)
        cv2.putText(canvas, "R", (rx + 16, ry - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    # 4. Draw roads
    for eid, player in roads.items():
        if eid not in grid.edges:
            continue
        u, v = grid.edges[eid]
        p1 = tuple(map(int, grid.vertices[u]))
        p2 = tuple(map(int, grid.vertices[v]))
        color = PLAYER_COLORS_BGR.get(player, (200, 200, 200))
        cv2.line(canvas, p1, p2, (20, 20, 20), 12, cv2.LINE_AA)
        cv2.line(canvas, p1, p2, color, 8, cv2.LINE_AA)

    # 5. Draw settlements (house pentagon)
    for vid, player in settlements.items():
        if vid not in grid.vertices:
            continue
        vx, vy = map(int, grid.vertices[vid])
        color = PLAYER_COLORS_BGR.get(player, (200, 200, 200))
        house = np.array(
            [[vx, vy - 15], [vx + 13, vy - 4], [vx + 13, vy + 12], [vx - 13, vy + 12], [vx - 13, vy - 4]],
            dtype=np.int32,
        )
        cv2.fillPoly(canvas, [house], color)
        cv2.polylines(canvas, [house], True, (20, 20, 20), 2, cv2.LINE_AA)

    # 6. Draw cities (larger stepped silhouette)
    for vid, player in cities.items():
        if vid not in grid.vertices:
            continue
        vx, vy = map(int, grid.vertices[vid])
        color = PLAYER_COLORS_BGR.get(player, (200, 200, 200))
        city = np.array(
            [
                [vx - 16, vy + 14], [vx - 16, vy - 14], [vx - 2, vy - 14],
                [vx - 2, vy - 4], [vx + 16, vy - 4], [vx + 16, vy + 14],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(canvas, [city], color)
        cv2.polylines(canvas, [city], True, (20, 20, 20), 2, cv2.LINE_AA)

    return canvas


def create_side_by_side(warped_bgr: np.ndarray, virtual_bgr: np.ndarray, title_left="Warped Keyframe", title_right="Virtual Catan Board") -> np.ndarray:
    """Combines the warped physical board and virtual board side-by-side with a header bar."""
    h = warped_bgr.shape[0]
    virtual_resized = cv2.resize(virtual_bgr, (h, h))
    combined = np.hstack([warped_bgr, virtual_resized])

    # Add top title banner
    banner = np.full((55, combined.shape[1], 3), (30, 30, 30), dtype=np.uint8)
    cv2.putText(banner, title_left, (25, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(banner, title_right, (h + 25, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([banner, combined])