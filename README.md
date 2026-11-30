# DEM → Path Chain → 3D Terrain Simulation (PyVista)

End-to-end 5-stage autonomous rover navigation pipeline built with **PyVista**, **NumPy**, and **Matplotlib**:

1. **DEM Input** (`dem_loader.py`) — Loads `.tif`/`.tiff`, `.npy`, `.csv` DEM files (with NoData masking & downsampling) or generates a realistic synthetic DEM.
2. **Terrain Processing** (`terrain_analysis.py`) — Computes elevation gradients, slope (deg), 3×3 roughness, obstacle/hazard masks, and a traversability cost map.
3. **Path Planning** (`path_planner.py`) — 8-connected A\* search minimizing 3D distance weighted by terrain slope and roughness while avoiding steep hazards.
4. **Smooth Path & Path Chain Generation** (`path_planner.py`) — Obstacle-safe Laplacian smoothing + Catmull-Rom spline resampling draped onto the DEM surface, plus ordered waypoint export (`path_chain.json` / `path_chain.csv`).
5. **3D Terrain Visualization** (`visualizer.py`) — PyVista 3D terrain reconstruction with a glowing terrain-hugging path, clean `START`/`GOAL` markers, 2D top-view DEM map, combined presentation dashboard, and optional rover animation.

![DEM 3D Terrain & Autonomous Path Dashboard](outputs/3_combined_dashboard.png)

## Quick Start

```bash
# Run full pipeline, export outputs, and open the interactive PyVista 3D window
python3 main.py

# Headless export only (PNGs + JSON/CSV waypoints)
python3 main.py --offscreen

# Run on your own DEM file (.tif, .npy, or .csv)
python3 main.py --dem path/to/your_dem.tif --max-slope 20 --downsample 2

# Optional flags: Mars colormap, 3D rover mesh, obstacle overlay, intermediate waypoints, or animated GIF
python3 main.py --cmap mars --rover --show-obstacles --show-waypoints --gif
```
