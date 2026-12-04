"""
Frame-0 board calibration for Catan Visualizer:
1. Outer board segmentation (SAM2) & canonical top-down homography warp.
2. Inner 19-hex tile mapping via center-seeded SAM2 prompting.
3. Lighting-invariant resource classification (Z-scored CLIP + CIE-Lab/Saturation + Hungarian assignment).
4. Calibration artifact persistence (homography, warped reference frame, initial board JSON).
"""

import json
import os
import cv2
import clip
import torch
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sam2.sam2_image_predictor import SAM2ImagePredictor


# ==========================================
# Constants: CLIP Prompts & Catan Pool
# ==========================================
PROMPT_ENSEMBLE = {
    "Wood": [
        "a dark green forest of pine trees on a board game tile",
        "dense dark green woodland trees, Catan board game hex",
        "deep green forest terrain tile",
    ],
    "Sheep": [
        "a bright light green grassy pasture with white sheep on a board game tile",
        "light green meadow field with sheep, Catan board game hex",
        "pastel green grassland pasture tile",
    ],
    "Wheat": [
        "a golden yellow field of wheat crops on a board game tile",
        "bright yellow grain and hay fields, Catan board game hex",
        "yellow wheat farm terrain tile",
    ],
    "Brick": [
        "reddish orange clay hills and bricks on a board game tile",
        "terracotta red brown brick quarry hills, Catan board game hex",
        "orange-red clay hills terrain tile",
    ],
    "Ore": [
        "grey rocky mountains and stone ore on a board game tile",
        "silver grey mountain peaks and rocks, Catan board game hex",
        "grey stone mountain terrain tile",
    ],
    "Desert": [
        "a tan sandy desert with a brown wooden pawn on a board game tile",
        "beige sand dunes desert, Catan board game hex",
        "empty light tan desert terrain tile",
    ],
}

RESOURCE_POOL = (
    ["Wood"] * 4 + ["Sheep"] * 4 + ["Wheat"] * 4 +
    ["Brick"] * 3 + ["Ore"] * 3 + ["Desert"] * 1
)


# ==========================================
# 1. Outer Board Segmentation & Canonical Warp
# ==========================================
def order_hex_vertices(pts: np.ndarray) -> np.ndarray:
    """Orders 6 vertices clockwise starting with the vertex closest to 0 deg (rightmost)."""
    center = pts.mean(axis=0)
    angles = np.degrees(np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])) % 360
    order = np.argsort(angles)
    pts_sorted, angles_sorted = pts[order], angles[order]
    dist_to_zero = np.minimum(angles_sorted, 360 - angles_sorted)
    start_idx = int(np.argmin(dist_to_zero))
    return np.roll(pts_sorted, -start_idx, axis=0)


def get_canonical_flat_bottom_hex(canvas_size: int = 1000, radius: float = 450.0) -> np.ndarray:
    """Returns 6 target (x, y) vertices for a centered flat-bottom regular hexagon."""
    cx, cy = canvas_size / 2.0, canvas_size / 2.0
    angles = np.radians([0, 60, 120, 180, 240, 300])
    return np.stack([cx + radius * np.cos(angles), cy + radius * np.sin(angles)], axis=1).astype(np.float32)


def extract_hex_corners(binary_mask: np.ndarray) -> np.ndarray:
    """Approximates the largest contour's convex hull to 6 ordered (x, y) board corners."""
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(largest)
    perimeter = cv2.arcLength(hull, True)

    for eps_factor in np.linspace(0.01, 0.10, 90):
        approx = cv2.approxPolyDP(hull, eps_factor * perimeter, True)
        if len(approx) == 6:
            return order_hex_vertices(approx.reshape(6, 2).astype(np.float32))

    raise ValueError("Could not approximate outer board mask to 6 vertices.")


def segment_outer_board(frame_rgb: np.ndarray, predictor: SAM2ImagePredictor, device: str = "cuda") -> np.ndarray:
    """Segments the full Catan board using SAM2 with 3 central foreground prompts."""
    h, w = frame_rgb.shape[:2]
    input_points = np.array([
        [w * 0.50, h * 0.50],
        [w * 0.40, h * 0.45],
        [w * 0.60, h * 0.55],
    ], dtype=np.float32)
    input_labels = np.array([1, 1, 1])

    with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
        predictor.set_image(frame_rgb)
        masks, _, _ = predictor.predict(
            point_coords=input_points,
            point_labels=input_labels,
            multimask_output=True,
        )

    largest_idx = int(np.argmax([m.sum() for m in masks]))
    binary_mask = (masks[largest_idx] > 0).astype(np.uint8) * 255
    kernel = np.ones((15, 15), np.uint8)
    return cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)


def warp_board_to_canonical(frame_rgb: np.ndarray, binary_mask: np.ndarray, canvas_size: int = 1000):
    """Computes homography from detected outer corners to a canonical flat-bottom board."""
    src_pts = extract_hex_corners(binary_mask)
    dst_pts = get_canonical_flat_bottom_hex(canvas_size=canvas_size, radius=canvas_size * 0.45)
    H, _ = cv2.findHomography(src_pts, dst_pts, method=0)
    warped_rgb = cv2.warpPerspective(frame_rgb, H, (canvas_size, canvas_size))
    return warped_rgb, H, src_pts


# ==========================================
# 2. Inner 19-Hex Tile Mapping (Center-Seeded SAM2)
# ==========================================
def map_inner_tiles_sam2(
    warped_rgb: np.ndarray,
    predictor: SAM2ImagePredictor,
    canvas_size: int = 1000,
    hex_step: float = 148.0,
    device: str = "cuda",
) -> list:
    """
    Generates 19 canonical pointy-top hex prompts in 3-4-5-4-3 axial order
    and segments each tile with SAM2.
    """
    cx, cy = canvas_size / 2.0, canvas_size / 2.0
    axial_coords = [(q, r) for r in range(-2, 3) for q in range(-2, 3) if abs(q + r) <= 2]
    s = hex_step / np.sqrt(3)  # circumradius from center-to-center spacing

    ordered_tiles = []
    with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
        predictor.set_image(warped_rgb)
        for i, (q, r) in enumerate(axial_coords):
            hx = cx + hex_step * (q + r / 2.0)
            hy = cy + s * 1.5 * r

            # Offset prompt 25px from center so it lands on terrain art rather than the number token
            prompt_pt = np.array([[hx + 25, hy]], dtype=np.float32)
            masks, _, _ = predictor.predict(
                point_coords=prompt_pt,
                point_labels=np.array([1]),
                multimask_output=True,
            )
            areas = [int(m.sum()) for m in masks]
            best_idx = int(np.argmin([abs(a - 17500) for a in areas]))

            seg = (masks[best_idx] > 0).astype(np.uint8) * 255
            cnts, _ = cv2.findContours(seg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hull = cv2.convexHull(max(cnts, key=cv2.contourArea))

            ordered_tiles.append({
                "id": i,
                "q": q,
                "r": r,
                "contour": hull,
                "center": np.array([hx, hy]),
                "area": areas[best_idx],
                "source": "sam2",
            })

    return ordered_tiles


# ==========================================
# 3. Resource Classification (Fused CLIP + Relative Color)
# ==========================================
def _zscore(arr) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    return (arr - arr.mean()) / (arr.std() + 1e-6)


def compute_clip_zscores(
    warped_rgb: np.ndarray,
    ordered_tiles: list,
    clip_model,
    clip_preprocess,
    class_names: list,
    device: str = "cuda",
) -> np.ndarray:
    """Computes column-wise z-scored CLIP similarities with 4-way rotation averaging."""
    with torch.no_grad():
        text_features = []
        for cname in class_names:
            tokens = clip.tokenize(PROMPT_ENSEMBLE[cname]).to(device)
            feats = clip_model.encode_text(tokens)
            feats /= feats.norm(dim=-1, keepdim=True)
            mean_feat = feats.mean(dim=0)
            mean_feat /= mean_feat.norm()
            text_features.append(mean_feat)
        text_features = torch.stack(text_features, dim=0)

        tile_features = []
        for tile in ordered_tiles:
            x, y, w, h = cv2.boundingRect(tile["contour"])
            pad_x, pad_y = int(w * 0.12), int(h * 0.12)
            crop = warped_rgb[y + pad_y : y + h - pad_y, x + pad_x : x + w - pad_x]
            rot_tensors = torch.stack([
                clip_preprocess(Image.fromarray(np.rot90(crop, k))) for k in range(4)
            ]).to(device)
            feats = clip_model.encode_image(rot_tensors)
            feats /= feats.norm(dim=-1, keepdim=True)
            mean_img_feat = feats.mean(dim=0)
            mean_img_feat /= mean_img_feat.norm()
            tile_features.append(mean_img_feat)

        tile_features = torch.stack(tile_features, dim=0)
        raw_sim = (tile_features @ text_features.T).cpu().numpy()

    return (raw_sim - raw_sim.mean(axis=0, keepdims=True)) / (raw_sim.std(axis=0, keepdims=True) + 1e-6)


def compute_relative_color_zscores(
    warped_rgb: np.ndarray,
    ordered_tiles: list,
    class_names: list,
) -> np.ndarray:
    """Computes board-relative CIE-Lab and HSV Saturation z-scores from each tile's donut ring."""
    lab_img = cv2.cvtColor(warped_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv_img = cv2.cvtColor(warped_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)

    tile_L, tile_a, tile_b, tile_S = [], [], [], []
    for tile in ordered_tiles:
        mask = np.zeros(warped_rgb.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, [tile["contour"]], -1, 255, -1)
        mask = cv2.erode(mask, np.ones((15, 15), np.uint8), iterations=1)
        cx, cy = int(tile["center"][0]), int(tile["center"][1])
        cv2.circle(mask, (cx, cy), 32, 0, -1)  # exclude center number token

        lab_px = lab_img[mask > 0]
        hsv_px = hsv_img[mask > 0]
        tile_L.append(np.median(lab_px[:, 0]))
        tile_a.append(np.median(lab_px[:, 1]))
        tile_b.append(np.median(lab_px[:, 2]))
        tile_S.append(np.median(hsv_px[:, 1]))

    zL, za, zb, zS = _zscore(tile_L), _zscore(tile_a), _zscore(tile_b), _zscore(tile_S)
    z_color = np.zeros((len(ordered_tiles), len(class_names)), dtype=np.float32)
    z_color[:, class_names.index("Wood")]   = -0.6 * za - 0.6 * zL + 0.2 * zS
    z_color[:, class_names.index("Sheep")]  = -0.8 * za + 0.4 * zL + 0.3 * zb
    z_color[:, class_names.index("Wheat")]  =  0.8 * zb + 0.4 * zS
    z_color[:, class_names.index("Brick")]  =  0.9 * za + 0.3 * zb
    z_color[:, class_names.index("Ore")]    = -1.2 * zS - 0.4 * zL
    z_color[:, class_names.index("Desert")] =  0.2 * zL
    return z_color


def classify_board_tiles(
    warped_rgb: np.ndarray,
    ordered_tiles: list,
    clip_model,
    clip_preprocess,
    color_weight: float = 0.45,
    device: str = "cuda",
) -> list:
    """Classifies all 19 tiles using fused CLIP + relative color scores and 4-4-4-3-3-1 assignment."""
    class_names = list(PROMPT_ENSEMBLE.keys())
    z_clip = compute_clip_zscores(warped_rgb, ordered_tiles, clip_model, clip_preprocess, class_names, device=device)
    z_color = compute_relative_color_zscores(warped_rgb, ordered_tiles, class_names)
    combined = z_clip + color_weight * z_color

    cost_matrix = np.zeros((19, 19), dtype=np.float32)
    for i in range(19):
        for j, res_name in enumerate(RESOURCE_POOL):
            cost_matrix[i, j] = -combined[i, class_names.index(res_name)]

    _, col_ind = linear_sum_assignment(cost_matrix)

    digital_board = []
    for i, tile in enumerate(ordered_tiles):
        res_name = RESOURCE_POOL[col_ind[i]]
        score = float(combined[i, class_names.index(res_name)])
        digital_board.append({
            "id": tile["id"],
            "q": tile["q"],
            "r": tile["r"],
            "resource": res_name,
            "confidence": round(score, 2),
            "source": tile["source"],
            "center_px": [float(tile["center"][0]), float(tile["center"][1])],
        })
    return digital_board


# ==========================================
# 4. Artifact Persistence (Save / Load)
# ==========================================
def save_calibration_artifacts(output_dir: str, H: np.ndarray, warped_rgb: np.ndarray, digital_board: list):
    """Saves homography matrix, warped Frame 0 image, and initial board_state.json."""
    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, "board_homography.npy"), H)
    cv2.imwrite(
        os.path.join(output_dir, "warped_frame_0.png"),
        cv2.cvtColor(warped_rgb, cv2.COLOR_RGB2BGR),
    )
    state_path = os.path.join(output_dir, "board_state.json")
    with open(state_path, "w") as f:
        json.dump({"tiles": digital_board, "settlements": [], "cities": [], "roads": []}, f, indent=2)
    print(f"Saved artifacts to {output_dir}/ (board_homography.npy, warped_frame_0.png, board_state.json)")


def load_calibration_artifacts(output_dir: str):
    """Reloads saved Frame-0 calibration artifacts so Part 2 can run without re-calibrating."""
    H = np.load(os.path.join(output_dir, "board_homography.npy"))
    warped_bgr = cv2.imread(os.path.join(output_dir, "warped_frame_0.png"))
    if warped_bgr is None:
        raise FileNotFoundError(f"warped_frame_0.png not found in {output_dir}")
    warped_rgb = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB)
    with open(os.path.join(output_dir, "board_state.json"), "r") as f:
        board_state = json.load(f)
    return H, warped_rgb, board_state