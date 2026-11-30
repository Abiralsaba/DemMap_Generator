# DEM → Path Chain → 3D Terrain Simulation (PyVista)

End-to-end 5-stage autonomous rover navigation pipeline built with **PyVista**, **NumPy**, and **Matplotlib**:

1. **DEM Input & Custom Map Library** (`dem_loader.py`, `dems/`) — Add and run your own `.tif`/`.tiff`, `.asc`/`.grd`, `.npy`, `.csv`, or `.png`/`.jpg` DEM maps (with NoData masking & auto-downsampling), or use the built-in synthetic DEM.
2. **Terrain Processing** (`terrain_analysis.py`) — Computes elevation gradients, slope (deg), 3×3 roughness, obstacle/hazard masks, and a traversability cost map.
3. **Path Planning** (`path_planner.py`) — 8-connected A\* search minimizing 3D distance weighted by terrain slope and roughness while avoiding steep hazards.
4. **Smooth Path & Path Chain Generation** (`path_planner.py`) — Obstacle-safe Laplacian smoothing + Catmull-Rom spline resampling draped onto the DEM surface, plus ordered waypoint export (`path_chain.json` / `path_chain.csv`).
5. **3D Terrain Visualization** (`visualizer.py`) — PyVista 3D terrain reconstruction with a glowing terrain-hugging path, clean `START`/`GOAL` markers, live **Add DEM** button (`O`), 2D top-view DEM map, combined presentation dashboard, and optional rover animation.

![DEM 3D Terrain & Autonomous Path Dashboard](outputs/3_combined_dashboard.png)

## Add Your Own DEM Map

Anyone can add and visualize their own DEM map in **3 ways**:

### 1. From Inside the Interactive PyVista Window
Run `python3 main.py`, then click the **`Add DEM (O)`** button (bottom-left) or press **`O`** to pick any DEM file from your computer—it automatically saves into `dems/`, recomputes the autonomous path, and updates the 3D scene live.

### 2. Using `--add-dem` from the Terminal
```bash
# Open the native file picker to select and save your own DEM into dems/
python3 main.py --add-dem

# Or add a file directly with a custom name
python3 main.py --add-dem /path/to/your_terrain.tif --dem-name crater_site

# List all saved DEM maps in dems/
python3 main.py --list-dems

# Run any saved DEM map by name (or pass any file path directly)
python3 main.py --dem crater_site
```

### 3. Pick Once Without Saving (`--browse`)
```bash
python3 main.py --browse
```

Supported formats: **`.tif` / `.tiff`**, **`.asc` / `.grd`** (ESRI ASCII Grid), **`.npy`**, **`.csv` / `.txt`**, and **`.png` / `.jpg`** heightmaps.

## Quick Start & Options

```bash
# Run default DEM, export outputs, and open the interactive PyVista 3D window
python3 main.py

# Headless export only (PNGs + JSON/CSV waypoints)
python3 main.py --offscreen

# Optional flags: Mars colormap, 3D rover mesh, obstacle overlay, intermediate waypoints, or animated GIF
python3 main.py --cmap mars --rover --show-obstacles --show-waypoints --gif
```
