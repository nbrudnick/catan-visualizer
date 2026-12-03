import numpy as np


class CatanGrid:
    """Canonical 2D geometry for a standard 19-hex, 54-vertex, 72-edge Catan board."""

    def __init__(
        self,
        canvas_size: int = 1000,
        hex_size: float = 78.0,
        pointy_top: bool = True,
        rotation_deg: float = 0.0,
        offset_xy: tuple[float, float] = (0.0, 0.0),
    ):
        self.canvas_size = canvas_size
        self.hex_size = hex_size
        self.pointy_top = pointy_top
        self.rotation_deg = rotation_deg
        self.center = np.array(
            [canvas_size / 2.0 + offset_xy[0], canvas_size / 2.0 + offset_xy[1]],
            dtype=np.float32,
        )

        # Standard Catan axial coordinates (q, r) in 3-4-5-4-3 row order
        self.axial_coords: list[tuple[int, int]] = []
        for r in range(-2, 3):
            for q in range(-2, 3):
                if abs(q + r) <= 2:
                    self.axial_coords.append((q, r))

        self.hex_centers: dict[int, tuple[float, float]] = {}
        self.hex_polygons: dict[int, np.ndarray] = {}
        self.vertices: dict[int, tuple[float, float]] = {}
        self.edges: dict[int, tuple[int, int]] = {}
        self.edge_midpoints: dict[int, tuple[float, float]] = {}

        self._build_geometry()

    def _rotate(self, pts: np.ndarray) -> np.ndarray:
        if self.rotation_deg == 0.0:
            return pts
        rad = np.deg2rad(self.rotation_deg)
        c, s = np.cos(rad), np.sin(rad)
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        return (pts - self.center) @ rot.T + self.center

    def _build_geometry(self) -> None:
        s = self.hex_size
        angle_offset = -90.0 if self.pointy_top else 0.0
        corner_angles = np.deg2rad([angle_offset + 60.0 * i for i in range(6)])

        unique_verts: list[np.ndarray] = []
        edge_set: set[tuple[int, int]] = set()
        merge_tol = s * 0.15

        def get_or_add_vertex(pt: np.ndarray) -> int:
            for vid, existing in enumerate(unique_verts):
                if np.linalg.norm(pt - existing) < merge_tol:
                    return vid
            unique_verts.append(pt.copy())
            return len(unique_verts) - 1

        for hid, (q, r) in enumerate(self.axial_coords):
            if self.pointy_top:
                dx = s * np.sqrt(3.0) * (q + r / 2.0)
                dy = s * 1.5 * r
            else:
                dx = s * 1.5 * q
                dy = s * np.sqrt(3.0) * (r + q / 2.0)

            center_pt = self._rotate(self.center + np.array([dx, dy], dtype=np.float32))
            self.hex_centers[hid] = (float(center_pt[0]), float(center_pt[1]))

            raw_corners = np.stack(
                [
                    self.center[0] + dx + s * np.cos(corner_angles),
                    self.center[1] + dy + s * np.sin(corner_angles),
                ],
                axis=1,
            ).astype(np.float32)
            corners = self._rotate(raw_corners)
            self.hex_polygons[hid] = np.round(corners).astype(np.int32)