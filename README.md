# DEM → Path Chain → 3D Terrain Simulation (PyVista)

End-to-end 5-stage autonomous rover navigation & interactive route studio built with **PyVista**, **NumPy**, and **Matplotlib**:

1. **DEM Input & Custom Map Library** (`dem_loader.py`, `dems/`) — Add and run your own `.tif`/`.tiff`, `.asc`/`.grd`, `.npy`, `.csv`, or `.png`/`.jpg` DEM maps (with NoData masking & auto-downsampling), or use the built-in synthetic DEM.
2. **Terrain Processing** (`terrain_analysis.py`) — Computes elevation gradients, slope (deg), 3×3 roughness, obstacle/hazard masks, and a traversability cost map.
3. **Path Planning** (`path_planner.py`) — 8-connected A\* search minimizing 3D distance weighted by terrain slope and roughness while avoiding steep hazards, plus a custom hand-drawn route builder.
4. **Smooth Path & Path Chain Generation** (`path_planner.py`) — Obstacle-safe Laplacian smoothing + Catmull-Rom spline resampling draped onto the DEM surface, plus ordered waypoint export (`path_chain.json` / `path_chain.csv`).
5. **Interactive PyVista 3D Route Studio** (`visualizer.py`) — Drop **START → GOAL** pins to auto-generate routes, **freehand draw** routes by dragging or hovering on the 3D terrain, add custom DEMs live, and export publication-grade PNG/JSON/CSV outputs.

![DEM 3D Terrain & Autonomous Path Dashboard](outputs/3_combined_dashboard.png)

## Interactive 3D Controls (`python3 main.py`)

Click the **`•••` (3-dot) menu** in the **top-right corner** to expand all tools (or use keyboard shortcuts directly):

| Shortcut | Menu Item | How to Use |
|---|---|---|
| **`P`** | **Drop Pins: 1st Start -> 2nd End** *(default)* | 1st touchpad/left click drops **START**, 2nd click drops **GOAL** → automatically generates the smooth glowing A\* route. |
| **`D`** | **Freehand Drag-Draw** | Press & drag across the 3D terrain to draw your own route live; release anywhere to stop and build the smooth route. |
| **`H`** | **Hover-Draw Route** | 1st click starts tracing, move/hover your cursor across the terrain without holding, 2nd click stops and builds the route. |
| **`V`** | **Orbit / Rotate View** | Left-drag rotates freely *(in every mode: Right-drag or `Shift`+Left-drag rotates, `Ctrl`/Middle-drag pans, Scroll zooms)*. |
| **`O`** | **+ Add Your Own DEM** | Opens a native file picker, saves your DEM into `dems/`, and reloads the 3D terrain & route live. |
| **`S`** | **Save Route Outputs** | Exports the current route (auto-planned or hand-drawn) to `outputs/` (2D PNG, 3D PNG, Dashboard PNG, `path_chain.json`, `path_chain.csv`). |
| **`C`** | **Clear Route & Pins** | Clears current pins and route. |

You can also launch directly into any mode:
```bash
python3 main.py --mode pin    # Drop START & GOAL pins (default)
python3 main.py --mode drag   # Start immediately in Left-drag freehand draw mode
python3 main.py --mode hover  # Start immediately in Hover-draw mode
```

## Add Your Own DEM Map

Anyone can add and visualize their own DEM map in **3 ways**:

1. **Inside PyVista**: Click **`Add DEM (O)`** or press **`O`** while viewing the 3D terrain.
2. **Terminal CLI**:
   ```bash
   python3 main.py --add-dem                                        # Pick via file dialog & save to dems/
   python3 main.py --add-dem /path/to/your_map.tif --dem-name site1 # Add directly with a custom name
   python3 main.py --list-dems                                      # List saved DEM maps
   python3 main.py --dem site1                                      # Run a saved DEM by name (or any file path)
   python3 main.py --browse                                         # Pick once without saving
   ```
3. **Supported Formats**: `.tif` / `.tiff`, `.asc` / `.grd` (ESRI ASCII Grid), `.npy`, `.csv` / `.txt`, and `.png` / `.jpg` heightmaps.

## Additional Options

```bash
# Headless export only (PNGs + JSON/CSV waypoints)
python3 main.py --offscreen

# Optional visual flags: Mars colormap, 3D rover mesh, obstacle overlay, intermediate waypoints, or animated GIF
python3 main.py --cmap mars --rover --show-obstacles --show-waypoints --gif
```
