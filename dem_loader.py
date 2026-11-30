"""DEM input loader, custom DEM library manager, and procedural Mars terrain generator.

Supports adding and loading custom DEM files (.tif/.tiff, .asc, .npy, .csv, .png/.jpg)
with NoData masking, auto-downsampling for large rasters, and a built-in `dems/` catalog.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

SUPPORTED_DEM_EXTENSIONS = (".vrt", ".tif", ".tiff", ".asc", ".grd", ".npy", ".csv", ".txt", ".png", ".jpg", ".jpeg")
DEM_LIBRARY_DIR = Path(__file__).resolve().parent / "dems"
DEM_CATALOG_FILE = DEM_LIBRARY_DIR / "catalog.json"


@dataclass
class DEMData:
    """Container for a Digital Elevation Model on a regular metric grid.

    Coordinate convention (consistent across 2D planning and 3D PyVista):
      - elevation has shape (ny, nx) indexed as elevation[row, col]
      - col -> X axis: x = col * cell_size  (West -> East, 0 .. (nx-1)*cell_size)
      - row -> Y axis: y = row * cell_size  (South -> North, 0 .. (ny-1)*cell_size)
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
    """Replace NoData sentinels (e.g. -9999, -3.4e38) with NaN."""
    z = np.asarray(arr, dtype=np.float64).copy()
    if nodata is not None:
        z[np.isclose(z, nodata)] = np.nan
    z[np.abs(z) > 1e6] = np.nan
    z[z < -9000.0] = np.nan
    return z


def _load_esri_ascii(file_path: Path) -> tuple[np.ndarray, Optional[float], Optional[float]]:
    """Parse an ESRI ASCII Grid (.asc / .grd) DEM file."""
    header: dict[str, float] = {}
    header_lines = 0
    with file_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2 and parts[0].lower() in {
                "ncols",
                "nrows",
                "xllcorner",
                "yllcorner",
                "xllcenter",
                "yllcenter",
                "cellsize",
                "nodata_value",
            }:
                header[parts[0].lower()] = float(parts[1])
                header_lines += 1
            else:
                break

    arr = np.loadtxt(file_path, skiprows=header_lines, dtype=np.float64)
    # ESRI ASCII row 0 is North (top); flip vertically so row 0 is South (y=0)
    arr = np.flipud(arr)
    cell_size = header.get("cellsize")
    nodata = header.get("nodata_value")
    return arr, cell_size, nodata


def _load_vrt_mosaic(
    vrt_path: Path,
    downsample: int = 0,
    max_grid_dim: int = 480,
) -> tuple[np.ndarray, float, Optional[float]]:
    """Load a GDAL Virtual Raster (.vrt) mosaic in pure Python (no GDAL install required)."""
    import xml.etree.ElementTree as ET
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    tree = ET.parse(vrt_path)
    root = tree.getroot()

    full_w = int(root.attrib["rasterXSize"])
    full_h = int(root.attrib["rasterYSize"])

    # Parse pixel size from GeoTransform: x0, dx, rot1, y0, rot2, dy
    gt_elem = root.find("GeoTransform")
    base_dx = 1.0
    if gt_elem is not None and gt_elem.text:
        vals = [float(v.strip()) for v in gt_elem.text.split(",")]
        if len(vals) >= 6:
            base_dx = 0.5 * (abs(vals[1]) + abs(vals[5]))

    stride = downsample
    if stride <= 0:
        largest = max(full_w, full_h)
        stride = max(1, int(np.ceil(largest / max_grid_dim))) if largest > max_grid_dim else 1

    out_w = max(1, int(round(full_w / stride)))
    out_h = max(1, int(round(full_h / stride)))
    scale_x = out_w / float(full_w)
    scale_y = out_h / float(full_h)

    band = root.find("VRTRasterBand")
    if band is None:
        raise ValueError(f"No VRTRasterBand found in {vrt_path}")

    band_nodata_elem = band.find("NoDataValue")
    band_nodata = float(band_nodata_elem.text) if band_nodata_elem is not None and band_nodata_elem.text else None

    canvas = np.full((out_h, out_w), np.nan, dtype=np.float64)
    vrt_dir = vrt_path.parent

    sources = list(band.findall("ComplexSource")) + list(band.findall("SimpleSource"))
    for src in sources:
        fn_elem = src.find("SourceFilename")
        if fn_elem is None or not fn_elem.text:
            continue
        rel = fn_elem.attrib.get("relativeToVRT", "1") == "1"
        src_path = (vrt_dir / fn_elem.text) if rel else Path(fn_elem.text)
        if not src_path.exists():
            continue

        dst_rect = src.find("DstRect")
        src_rect = src.find("SrcRect")
        if dst_rect is None:
            continue

        dx0 = float(dst_rect.attrib["xOff"])
        dy0 = float(dst_rect.attrib["yOff"])
        dw = float(dst_rect.attrib["xSize"])
        dh = float(dst_rect.attrib["ySize"])

        ox0 = max(0, int(round(dx0 * scale_x)))
        oy0 = max(0, int(round(dy0 * scale_y)))
        ox1 = min(out_w, int(round((dx0 + dw) * scale_x)))
        oy1 = min(out_h, int(round((dy0 + dh) * scale_y)))
        tw, th = ox1 - ox0, oy1 - oy0
        if tw <= 0 or th <= 0:
            continue

        src_nd_elem = src.find("NODATA")
        src_nd = float(src_nd_elem.text) if src_nd_elem is not None and src_nd_elem.text else band_nodata

        try:
            with Image.open(src_path) as im:
                if src_rect is not None:
                    sx0 = int(round(float(src_rect.attrib["xOff"])))
                    sy0 = int(round(float(src_rect.attrib["yOff"])))
                    sw = int(round(float(src_rect.attrib["xSize"])))
                    sh = int(round(float(src_rect.attrib["ySize"])))
                    if (sx0, sy0, sw, sh) != (0, 0, im.width, im.height):
                        im = im.crop((sx0, sy0, sx0 + sw, sy0 + sh))
                im_resized = im.resize((tw, th), resample=Image.NEAREST)
                tile = np.asarray(im_resized, dtype=np.float64)
                if tile.ndim == 3:
                    tile = tile[..., 0]
        except Exception:
            continue

        tile = _clean_nodata(tile, nodata=src_nd)
        tile[tile < -1000.0] = np.nan

        valid_mask = np.isfinite(tile)
        region = canvas[oy0:oy1, ox0:ox1]
        region[valid_mask] = tile[valid_mask]
        canvas[oy0:oy1, ox0:ox1] = region

    # VRT row 0 is North (top); flip vertically so row 0 is South (y=0)
    canvas = np.flipud(canvas)
    eff_cell_size = base_dx * (full_w / float(out_w))
    return canvas, eff_cell_size, band_nodata


def load_dem(
    path: str | Path,
    cell_size: float = 1.0,
    nodata: Optional[float] = None,
    downsample: int = 0,
    max_grid_dim: int = 420,
    z_scale: float = 1.0,
) -> DEMData:
    """Load a DEM from .vrt, .tif/.tiff, .asc/.grd, .npy, .csv, or heightmap .png/.jpg.

    When downsample == 0 (default), automatically downsamples very large rasters
    (> max_grid_dim per side) so PyVista rendering and A* planning stay fast.
    """
    file_path = Path(path).expanduser()
    if not file_path.exists():
        raise FileNotFoundError(f"DEM file not found: {file_path}")

    suffix = file_path.suffix.lower()
    detected_cell_size = cell_size
    detected_nodata = nodata

    if suffix == ".vrt":
        arr, vrt_cs, vrt_nd = _load_vrt_mosaic(file_path, downsample=downsample, max_grid_dim=max_grid_dim)
        detected_cell_size = vrt_cs
        detected_nodata = vrt_nd if nodata is None else nodata
        arr = _clean_nodata(arr, nodata=detected_nodata) * z_scale
        return DEMData(elevation=arr, cell_size=detected_cell_size, name=file_path.stem)

    if suffix == ".npy":
        arr = np.load(file_path)
    elif suffix in {".asc", ".grd"}:
        arr, asc_cs, asc_nd = _load_esri_ascii(file_path)
        if asc_cs is not None and asc_cs > 0:
            detected_cell_size = asc_cs
        if detected_nodata is None and asc_nd is not None:
            detected_nodata = asc_nd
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
                    res_x, res_y = src.res
                    if 0.01 < res_x < 10000:
                        detected_cell_size = float(0.5 * (res_x + res_y))
                    arr = np.flipud(arr)
            except ImportError:
                pass

        if arr is None:
            from PIL import Image

            Image.MAX_IMAGE_PIXELS = None
            with Image.open(file_path) as img:
                # Resize large GeoTIFFs before converting to float64 to avoid huge RAM spikes
                stride = downsample
                if stride <= 0 and max(img.width, img.height) > max_grid_dim:
                    stride = max(1, int(np.ceil(max(img.width, img.height) / max_grid_dim)))
                if stride > 1:
                    new_w = max(1, int(round(img.width / stride)))
                    new_h = max(1, int(round(img.height / stride)))
                    img = img.resize((new_w, new_h), resample=Image.NEAREST)
                    detected_cell_size *= stride
                    downsample = 1  # already downsampled
                arr = np.asarray(img, dtype=np.float64)
            if arr.ndim == 3:
                arr = arr[..., 0]
            arr = np.flipud(arr)
    else:
        raise ValueError(
            f"Unsupported DEM format '{suffix}'. Supported: {', '.join(SUPPORTED_DEM_EXTENSIONS)}"
        )

    if arr.ndim != 2:
        raise ValueError(f"Expected 2D DEM array, got shape {arr.shape}")

    arr = _clean_nodata(arr, nodata=detected_nodata) * z_scale

    # Auto-downsample huge rasters so PyVista & A* remain responsive
    stride = downsample
    if stride <= 0:
        largest = max(arr.shape)
        stride = max(1, int(np.ceil(largest / max_grid_dim))) if largest > max_grid_dim else 1

    if stride > 1:
        arr = arr[::stride, ::stride]
        detected_cell_size *= stride

    return DEMData(elevation=arr, cell_size=detected_cell_size, name=file_path.stem)


# ---------------------------------------------------------------------------
# Custom DEM library (`dems/`) + interactive native file picker
# ---------------------------------------------------------------------------

def _load_catalog() -> dict[str, dict]:
    if not DEM_CATALOG_FILE.exists():
        return {}
    try:
        return json.loads(DEM_CATALOG_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _save_catalog(catalog: dict[str, dict]) -> None:
    DEM_LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    DEM_CATALOG_FILE.write_text(json.dumps(catalog, indent=2), encoding="utf-8")


def list_custom_dems() -> list[dict]:
    """List all custom DEM maps stored in the `dems/` directory."""
    DEM_LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    catalog = _load_catalog()
    entries: list[dict] = []
    seen_files: set[str] = set()

    for key, meta in sorted(catalog.items()):
        fpath = DEM_LIBRARY_DIR / meta["filename"]
        if fpath.exists():
            seen_files.add(meta["filename"])
            entries.append({"name": key, "path": str(fpath), **meta})

    # Also discover DEM files dropped directly into `dems/` or immediate subdirectories (e.g. `dems/DEM-2/com_dem.vrt`)
    for fpath in sorted(DEM_LIBRARY_DIR.iterdir()):
        if (
            fpath.is_file()
            and fpath.suffix.lower() in SUPPORTED_DEM_EXTENSIONS
            and fpath.name not in seen_files
        ):
            entries.append(
                {
                    "name": fpath.stem,
                    "filename": fpath.name,
                    "path": str(fpath),
                    "cell_size": 1.0,
                    "z_scale": 1.0,
                    "nodata": None,
                }
            )
        elif fpath.is_dir():
            for sub in sorted(fpath.iterdir()):
                if sub.is_file() and sub.suffix.lower() in {".vrt", ".tif", ".tiff", ".asc", ".npy"}:
                    entries.append(
                        {
                            "name": f"{fpath.name}/{sub.stem}",
                            "filename": f"{fpath.name}/{sub.name}",
                            "path": str(sub),
                            "cell_size": 1.0,
                            "z_scale": 1.0,
                            "nodata": None,
                        }
                    )
    return entries


def add_custom_dem(
    source_path: str | Path,
    name: Optional[str] = None,
    cell_size: float = 1.0,
    z_scale: float = 1.0,
    nodata: Optional[float] = None,
) -> tuple[str, Path, DEMData]:
    """Validate a user DEM file, copy it into `dems/`, and register it in `dems/catalog.json`."""
    src = Path(source_path).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Cannot add DEM — file not found: {src}")
    if src.suffix.lower() not in SUPPORTED_DEM_EXTENSIONS:
        raise ValueError(
            f"Unsupported DEM file '{src.name}'. Supported formats: {', '.join(SUPPORTED_DEM_EXTENSIONS)}"
        )

    # Validate before copying
    dem = load_dem(src, cell_size=cell_size, z_scale=z_scale, nodata=nodata)
    valid_count = int(np.isfinite(dem.elevation).sum())
    if valid_count < 25:
        raise ValueError(f"DEM '{src.name}' has too few valid elevation pixels ({valid_count}).")

    DEM_LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    clean_name = (name or src.stem).strip().replace(" ", "_")
    dest = DEM_LIBRARY_DIR / f"{clean_name}{src.suffix.lower()}"

    if src != dest.resolve():
        shutil.copy2(src, dest)

    catalog = _load_catalog()
    catalog[clean_name] = {
        "filename": dest.name,
        "cell_size": float(dem.cell_size),
        "z_scale": float(z_scale),
        "nodata": nodata,
        "shape": [dem.ny, dem.nx],
        "elev_min": round(float(np.nanmin(dem.elevation)), 3),
        "elev_max": round(float(np.nanmax(dem.elevation)), 3),
    }
    _save_catalog(catalog)
    dem.name = clean_name
    return clean_name, dest, dem


def resolve_dem_input(dem_arg: str) -> tuple[Path, dict]:
    """Resolve `--dem` from a file path, a directory containing a .vrt/.tif, or a saved name in `dems/`."""
    candidate = Path(dem_arg).expanduser()
    if candidate.exists() and candidate.is_file():
        return candidate, {}
    if candidate.exists() and candidate.is_dir():
        for preferred in ("com_dem.vrt", "combined_dem.vrt"):
            if (candidate / preferred).exists():
                return candidate / preferred, {"name": candidate.name}
        for ext in (".vrt", ".tif", ".tiff", ".asc", ".npy"):
            matches = sorted(candidate.glob(f"*{ext}"))
            if matches:
                return matches[0], {"name": candidate.name}

    # Check catalog or filename inside `dems/` (including folder names like `DEM-2`)
    for entry in list_custom_dems():
        if (
            entry["name"].lower() == dem_arg.lower()
            or entry["filename"].lower() == dem_arg.lower()
            or Path(entry["path"]).stem.lower() == dem_arg.lower()
        ):
            return Path(entry["path"]), entry

    direct_in_lib = DEM_LIBRARY_DIR / dem_arg
    if direct_in_lib.exists():
        if direct_in_lib.is_file():
            return direct_in_lib, {}
        if direct_in_lib.is_dir():
            for preferred in ("com_dem.vrt", "combined_dem.vrt"):
                if (direct_in_lib / preferred).exists():
                    return direct_in_lib / preferred, {"name": direct_in_lib.name}
            for ext in (".vrt", ".tif", ".tiff", ".asc", ".npy"):
                matches = sorted(direct_in_lib.glob(f"*{ext}"))
                if matches:
                    return matches[0], {"name": direct_in_lib.name}

    available = [e["name"] for e in list_custom_dems()]
    hint = f" Available in dems/: {', '.join(available)}" if available else " (dems/ is currently empty — use --add-dem)"
    raise FileNotFoundError(f"DEM '{dem_arg}' not found as a file or saved map.{hint}")


def pick_dem_file_dialog() -> Optional[Path]:
    """Open a native OS file picker so anyone can select their own DEM file.

    Uses AppleScript (`osascript`) on macOS so it never conflicts with VTK/PyVista's
    Cocoa event loop, `tkinter.filedialog` on Linux/Windows, and falls back to a
    terminal path prompt if no GUI is available.
    """
    if sys.platform == "darwin":
        script = (
            'POSIX path of (choose file with prompt '
            '"Select a DEM map (.tif, .tiff, .asc, .npy, .csv, .png, .jpg)")'
        )
        try:
            proc = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True,
                text=True,
                check=False,
            )
            chosen = proc.stdout.strip()
            if proc.returncode == 0 and chosen:
                return Path(chosen)
            return None
        except OSError:
            pass

    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askopenfilename(
            title="Select a DEM map file",
            filetypes=[
                ("DEM files", "*.tif *.tiff *.asc *.grd *.npy *.csv *.txt *.png *.jpg *.jpeg"),
                ("GeoTIFF", "*.tif *.tiff"),
                ("ESRI ASCII Grid", "*.asc *.grd"),
                ("NumPy / CSV", "*.npy *.csv *.txt"),
                ("Heightmap Image", "*.png *.jpg *.jpeg"),
                ("All files", "*.*"),
            ],
        )
        root.destroy()
        return Path(selected) if selected else None
    except Exception:
        try:
            typed = input("Enter path to your DEM file (.tif/.asc/.npy/.csv/.png) [blank to cancel]: ").strip()
            return Path(typed).expanduser() if typed else None
        except EOFError:
            return None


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
        + 5.5 * xn
    )

    # 2. Central rocky ridge (steep flanks with a clear traversable saddle pass at yn ~ 0.58)
    ridge_center = 0.50 * L + 0.08 * L * np.sin(2.0 * np.pi * yn)
    ridge_dist = (X - ridge_center) / (0.075 * L)
    pass_notch = 1.0 - 0.92 * np.exp(-((yn - 0.58) / 0.16) ** 2)
    z += 9.5 * np.exp(-0.5 * ridge_dist**2) * pass_notch

    # 3. Impact craters with realistic steep inner walls and raised rims
    craters = [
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

    z -= np.nanmin(z)
    return DEMData(elevation=z, cell_size=cell_size, name="Mars Jezero-Style Synthetic DEM")
