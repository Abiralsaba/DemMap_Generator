"""DEM input loader and procedural Mars terrain generator.

Handles real DEM files (.npy, .csv, .tif/.tiff) with proper NoData masking,
or generates a realistic synthetic Martian DEM for immediate testing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class DEMData:
    """Container for a Digital Elevation Model on a regular metric grid.

    Coordinate convention (consistent across 2D planning and 3D PyVista):
      - elevation has shape (ny, nx) indexed as elevation[row, col]
      - col -> X axis: x = col * cell_size  (West -> East, 0 .. (nx-1)*cell_size)
      - row -> Y axis: y = row * cell_size  (South -> North, 0 .. (ny-1)*cell_size)
    Using a single Cartesian (row -> y, col -> x) mapping prevents the classic
    PyVista DEM bug where the 3D terrain and 2D path are mirrored or rotated 90 deg.
    """

    elevation: np.ndarray  # shape (ny, nx), float64, meters (NaN for invalid/nodata)
    cell_size: float       # meters per pixel (dx = dy)
    name: str = "Synthetic Mars DEM"

    @property
    def ny(self) -> int:
        return int(self.elevation.shape[0])

    @property
    def nx(self) -> int:
        return int(self.elevation.shape[1])

    @property
    def x_coords(self) -> np.ndarray:
        return np.arange(self.nx, dtype=np.float64) * self.cell_size

    @property
    def y_coords(self) -> np.ndarray:
        return np.arange(self.ny, dtype=np.float64) * self.cell_size

    def meshgrid_xy(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (X, Y) arrays of shape (ny, nx) matching elevation[row, col]."""
        return np.meshgrid(self.x_coords, self.y_coords, indexing="xy")


def _clean_nodata(arr: np.ndarray, nodata: Optional[float] = None) -> np.ndarray:
    """Replace NoData sentinels (e.g. -9999, -3.4e38) with NaN and fill isolated holes."""
    z = np.asarray(arr, dtype=np.float64).copy()
    if nodata is not None:
        z[np.isclose(z, nodata)] = np.nan
    # Common DEM sentinel values
    z[np.abs(z) > 1e6] = np.nan
    z[z < -9000.0] = np.nan
    return z


def load_dem(
    path: str | Path,
    cell_size: float = 1.0,
    nodata: Optional[float] = None,
    downsample: int = 1,
    z_scale: float = 1.0,
) -> DEMData:
    """Load a DEM from .npy, .csv, or .tif/.tiff/.png."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"DEM file not found: {file_path}")

    suffix = file_path.suffix.lower()
    detected_cell_size = cell_size
    detected_nodata = nodata

    if suffix == ".npy":
        arr = np.load(file_path)
    elif suffix in {".csv", ".txt"}:
        arr = np.loadtxt(file_path, delimiter="," if suffix == ".csv" else None)
    elif suffix in {".tif", ".tiff", ".png", ".jpg", ".jpeg"}:
        arr = None
        if suffix in {".tif", ".tiff"}:
            try:
                import rasterio  # type: ignore

                with rasterio.open(file_path) as src:
                    arr = src.read(1).astype(np.float64)
                    if detected_nodata is None:
                        detected_nodata = src.nodata
                    # Use pixel resolution if projected in metric CRS
                    res_x, res_y = src.res
                    if res_x > 0.01 and res_x < 10000:
                        detected_cell_size = float(0.5 * (res_x + res_y))
                    # Rasterio row 0 is North (top); flip vertically so row 0 is South (y=0)
                    arr = np.flipud(arr)
            except ImportError:
                pass

        if arr is None:
            from PIL import Image

            img = Image.open(file_path)
            arr = np.asarray(img, dtype=np.float64)
            if arr.ndim == 3:
                arr = arr[..., 0]
            # Image row 0 is top; flip to Cartesian (row 0 = y = 0)
            arr = np.flipud(arr)
    else:
        raise ValueError(f"Unsupported DEM format: {suffix}")

    if arr.ndim != 2:
        raise ValueError(f"Expected 2D DEM array, got shape {arr.shape}")

    arr = _clean_nodata(arr, nodata=detected_nodata) * z_scale
    if downsample > 1:
        arr = arr[::downsample, ::downsample]
        detected_cell_size *= downsample

    return DEMData(elevation=arr, cell_size=detected_cell_size, name=file_path.name)


def generate_mars_dem(
    size: int = 160,
    cell_size: float = 1.0,
    seed: int = 42,
) -> DEMData:
    """Generate a realistic Martian DEM with ridges, craters, valleys, and steep obstacles."""
    rng = np.random.default_rng(seed)
    x = np.arange(size, dtype=np.float64) * cell_size
    y = np.arange(size, dtype=np.float64) * cell_size
    X, Y = np.meshgrid(x, y, indexing="xy")

    L = size * cell_size
    xn = X / L
    yn = Y / L

    # 1. Broad rolling Martian terrain (realistic 3-12 deg gentle slopes)
    z = (
        2.8 * np.sin(2.0 * np.pi * xn * 1.0 + 0.4) * np.cos(2.0 * np.pi * yn * 0.85 - 0.3)
        + 2.0 * np.sin(2.0 * np.pi * (xn * 1.2 - yn * 0.9) + 1.1)
        + 0.8 * np.cos(2.0 * np.pi * (xn * 1.9 + yn * 1.7))
        + 5.5 * xn  # gentle ~2 deg regional uphill slope toward goal
    )

    # 2. Central rocky ridge (steep flanks with a clear traversable saddle pass at yn ~ 0.58)
    ridge_center = 0.50 * L + 0.08 * L * np.sin(2.0 * np.pi * yn)
    ridge_dist = (X - ridge_center) / (0.075 * L)
    pass_notch = 1.0 - 0.92 * np.exp(-((yn - 0.58) / 0.16) ** 2)
    z += 9.5 * np.exp(-0.5 * ridge_dist**2) * pass_notch

    # 3. Impact craters with realistic steep inner walls and raised rims
    craters = [
        # (cx_frac, cy_frac, radius_frac, depth_m, rim_height_m)
        (0.28, 0.30, 0.10, 4.6, 1.3),
        (0.73, 0.33, 0.11, 5.2, 1.6),
        (0.27, 0.76, 0.085, 3.8, 1.1),
        (0.76, 0.80, 0.072, 3.4, 1.0),
        (0.55, 0.20, 0.065, 3.6, 1.0),
    ]
    for cx_f, cy_f, r_f, depth, rim_h in craters:
        r = np.hypot(X - cx_f * L, Y - cy_f * L)
        R = r_f * L
        u = r / R
        bowl = -depth * np.clip(1.0 - u**2, 0.0, 1.0) ** 1.6
        rim = rim_h * np.exp(-((u - 1.05) / 0.25) ** 2)
        z += bowl + rim

    # 4. Steep boulder outcrops (localized high-slope obstacles)
    boulders = [
        (0.18, 0.50, 0.032, 3.8),
        (0.38, 0.44, 0.028, 3.6),
        (0.67, 0.58, 0.030, 4.0),
        (0.84, 0.52, 0.032, 3.8),
        (0.45, 0.82, 0.026, 3.4),
    ]
    for bx_f, by_f, br_f, bh in boulders:
        r2 = ((X - bx_f * L) ** 2 + (Y - by_f * L) ** 2) / (br_f * L) ** 2
        z += bh * np.exp(-r2)

    # 5. Subtle fine-scale surface roughness (multi-pass smoothed noise)
    raw_noise = rng.normal(0.0, 1.0, size=(size, size))
    smooth = raw_noise.copy()
    for _ in range(12):
        smooth = (
            np.roll(smooth, 1, axis=0)
            + np.roll(smooth, -1, axis=0)
            + np.roll(smooth, 1, axis=1)
            + np.roll(smooth, -1, axis=1)
            + 4.0 * smooth
        ) / 8.0
    z += 0.85 * smooth

    # Shift minimum elevation to ~0 m for clean visualization
    z -= np.nanmin(z)

    return DEMData(elevation=z, cell_size=cell_size, name="Mars Jezero-Style Synthetic DEM")
