"""Terrain processing: slope, roughness, obstacle detection, and traversability cost map."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dem_loader import DEMData


@dataclass
class TerrainAnalysis:
    """Processed terrain metrics derived from a DEM."""

    dem: DEMData
    grad_x: np.ndarray          # dz/dx
    grad_y: np.ndarray          # dz/dy
    slope_deg: np.ndarray       # slope angle in degrees
    roughness: np.ndarray       # local 3x3 elevation std in meters
    obstacle_mask: np.ndarray   # bool (ny, nx): True = non-traversable
    inflated_mask: np.ndarray   # bool (ny, nx): obstacles + rover safety margin
    cost_map: np.ndarray        # float64 (ny, nx): traversal cost (>= 1.0, inf for obstacles)
    max_slope_deg: float
    max_roughness: float


def _local_std_3x3(arr: np.ndarray) -> np.ndarray:
    """Compute 3x3 neighborhood standard deviation using pure NumPy (NaN-safe, warning-free)."""
    padded = np.pad(arr, pad_width=1, mode="edge")
    neighbors = [
        padded[dy : dy + arr.shape[0], dx : dx + arr.shape[1]]
        for dy in range(3)
        for dx in range(3)
    ]
    stack = np.stack(neighbors, axis=0)
    valid_cnt = np.sum(np.isfinite(stack), axis=0)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    has_data = valid_cnt > 0
    if np.any(has_data):
        valid_cols = stack[:, has_data]
        mean = np.nansum(valid_cols, axis=0) / valid_cnt[has_data]
        diff = np.where(np.isfinite(valid_cols), valid_cols - mean[None, :], 0.0)
        var = np.sum(diff * diff, axis=0) / valid_cnt[has_data]
        out[has_data] = np.sqrt(var)
    return out


def _dilate_mask(mask: np.ndarray, radius_cells: int) -> np.ndarray:
    """Binary circular dilation without requiring SciPy."""
    if radius_cells <= 0:
        return mask.copy()
    ny, nx = mask.shape
    out = mask.copy()
    r2 = radius_cells * radius_cells
    for dy in range(-radius_cells, radius_cells + 1):
        for dx in range(-radius_cells, radius_cells + 1):
            if dx * dx + dy * dy > r2:
                continue
            y_src_start = max(0, -dy)
            y_src_end = min(ny, ny - dy)
            x_src_start = max(0, -dx)
            x_src_end = min(nx, nx - dx)

            y_dst_start = max(0, dy)
            y_dst_end = min(ny, ny + dy)
            x_dst_start = max(0, dx)
            x_dst_end = min(nx, nx + dx)

            out[y_dst_start:y_dst_end, x_dst_start:x_dst_end] |= mask[
                y_src_start:y_src_end, x_src_start:x_src_end
            ]
    return out


def analyze_terrain(
    dem: DEMData,
    max_slope_deg: float = 22.0,
    max_roughness: float = 1.2,
    safety_margin_cells: int = 2,
) -> TerrainAnalysis:
    """Compute slope, roughness, obstacles, and rover traversability cost map."""
    z = dem.elevation
    cs = dem.cell_size

    # np.gradient returns [d/d(row), d/d(col)] = [dz/dy, dz/dx]
    grad_y, grad_x = np.gradient(z, cs, cs)
    slope_rad = np.arctan(np.hypot(grad_x, grad_y))
    slope_deg = np.degrees(slope_rad)

    roughness = _local_std_3x3(z)

    invalid = ~np.isfinite(z) | ~np.isfinite(slope_deg)
    obstacle_mask = invalid | (slope_deg > max_slope_deg) | (roughness > max_roughness)
    inflated_mask = _dilate_mask(obstacle_mask, radius_cells=safety_margin_cells)

    # Normalized traversability cost:
    # 1.0 on flat smooth terrain, smoothly rising as slope/roughness approach limits
    slope_ratio = np.clip(slope_deg / max(max_slope_deg, 1e-6), 0.0, 2.0)
    rough_ratio = np.clip(roughness / max(max_roughness, 1e-6), 0.0, 2.0)

    # Extra soft buffer around obstacles so the rover stays comfortably away from cliffs
    near_obstacle = _dilate_mask(inflated_mask, radius_cells=2) & ~inflated_mask

    cost_map = (
        1.0
        + 4.5 * (slope_ratio**2)
        + 2.0 * (rough_ratio**2)
        + 1.8 * near_obstacle.astype(np.float64)
    )
    cost_map[inflated_mask] = np.inf

    return TerrainAnalysis(
        dem=dem,
        grad_x=grad_x,
        grad_y=grad_y,
        slope_deg=slope_deg,
        roughness=roughness,
        obstacle_mask=obstacle_mask,
        inflated_mask=inflated_mask,
        cost_map=cost_map,
        max_slope_deg=max_slope_deg,
        max_roughness=max_roughness,
    )


def sample_elevation(dem: DEMData, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinearly interpolate DEM elevation at continuous metric (x, y) coordinates."""
    cs = dem.cell_size
    z = dem.elevation
    ny, nx = z.shape

    fx = np.clip(np.asarray(x, dtype=np.float64) / cs, 0.0, nx - 1.000001)
    fy = np.clip(np.asarray(y, dtype=np.float64) / cs, 0.0, ny - 1.000001)

    x0 = np.floor(fx).astype(int)
    y0 = np.floor(fy).astype(int)
    x1 = np.minimum(x0 + 1, nx - 1)
    y1 = np.minimum(y0 + 1, ny - 1)

    wx = fx - x0
    wy = fy - y0

    z00 = z[y0, x0]
    z10 = z[y0, x1]
    z01 = z[y1, x0]
    z11 = z[y1, x1]

    return (
        (1.0 - wx) * (1.0 - wy) * z00
        + wx * (1.0 - wy) * z10
        + (1.0 - wx) * wy * z01
        + wx * wy * z11
    )


def sample_normal(analysis: TerrainAnalysis, x: float, y: float) -> np.ndarray:
    """Compute the unit surface normal vector (nx, ny, nz) at metric (x, y)."""
    cs = analysis.dem.cell_size
    ny, nx = analysis.dem.elevation.shape
    col = int(np.clip(round(x / cs), 0, nx - 1))
    row = int(np.clip(round(y / cs), 0, ny - 1))
    gx = float(analysis.grad_x[row, col])
    gy = float(analysis.grad_y[row, col])
    n = np.array([-gx, -gy, 1.0], dtype=np.float64)
    norm = np.linalg.norm(n)
    return n / norm if norm > 1e-9 else np.array([0.0, 0.0, 1.0])
