#!/usr/bin/env python3
"""DEM -> Path Chain -> 3D Terrain Simulation (PyVista)

Complete 5-stage autonomous rover pipeline:
  1. DEM Input (load .tif/.npy/.csv or generate realistic Martian DEM)
  2. Terrain Processing (elevation, slope, roughness, obstacle/cost map)
  3. Path Planning (8-connected traversability A*)
  4. Path Chain Generation (ordered waypoints START -> WP1 -> ... -> GOAL + JSON/CSV)
  5. 3D Terrain Simulation (PyVista 3D terrain + 2D DEM + slope-aligned 3D rover)

Usage:
  python3 main.py                        # Run pipeline, export outputs, open interactive PyVista window
  python3 main.py --offscreen            # Headless export of all PNGs + JSON/CSV
  python3 main.py --offscreen --gif      # Also generate animated rover traversal GIF
  python3 main.py --dem path/to/dem.tif  # Run on your own DEM file
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dem_loader import generate_mars_dem, load_dem
from path_planner import astar_plan, build_path_chain, export_path_chain
from terrain_analysis import analyze_terrain
from visualizer import (
    launch_interactive_pyvista,
    record_rover_gif,
    render_2d_dem_path_chain,
    render_3d_pyvista_image,
    render_combined_dashboard,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DEM -> Path Chain -> 3D Terrain Simulation in PyVista")
    parser.add_argument("--dem", type=str, default=None, help="Path to DEM file (.tif, .npy, .csv). Omit for synthetic Mars DEM.")
    parser.add_argument("--size", type=int, default=160, help="Grid size for synthetic DEM (default: 160).")
    parser.add_argument("--cell-size", type=float, default=1.0, help="Meters per DEM pixel (default: 1.0).")
    parser.add_argument("--downsample", type=int, default=1, help="Downsample stride for large input DEMs (default: 1).")
    parser.add_argument("--z-scale", type=float, default=1.0, help="Multiply raw DEM elevations by this factor (default: 1.0).")
    parser.add_argument("--z-exag", type=float, default=1.4, help="Visual vertical exaggeration in 3D PyVista (default: 1.4).")
    parser.add_argument("--cmap", type=str, choices=["terrain", "mars"], default="terrain", help="Terrain elevation colormap (default: terrain).")
    parser.add_argument("--show-obstacles", action="store_true", help="Overlay semi-transparent red hazard masks in 3D.")
    parser.add_argument("--show-waypoints", action="store_true", help="Show intermediate WP 1..N markers instead of START/GOAL only.")
    parser.add_argument("--rover", action="store_true", help="Show the 3D rover mesh on static renders.")
    parser.add_argument("--max-slope", type=float, default=22.0, help="Max traversable rover slope in degrees (default: 22).")
    parser.add_argument("--max-roughness", type=float, default=1.35, help="Max local 3x3 elevation std in meters (default: 1.35).")
    parser.add_argument("--safety-margin", type=int, default=2, help="Obstacle inflation radius in cells (default: 2).")
    parser.add_argument("--start", type=int, nargs=2, metavar=("ROW", "COL"), default=None, help="Start grid cell (row col).")
    parser.add_argument("--goal", type=int, nargs=2, metavar=("ROW", "COL"), default=None, help="Goal grid cell (row col).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for synthetic Mars DEM (default: 42).")
    parser.add_argument("--out-dir", type=str, default="outputs", help="Output directory for figures and waypoints.")
    parser.add_argument("--offscreen", action="store_true", help="Skip interactive PyVista window (render files only).")
    parser.add_argument("--gif", action="store_true", help="Also render an animated 3D rover traversal GIF.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. DEM Input
    if args.dem:
        print(f"[1/5] Loading DEM from {args.dem} ...")
        dem = load_dem(args.dem, cell_size=args.cell_size, downsample=args.downsample, z_scale=args.z_scale)
    else:
        print(f"[1/5] Generating synthetic Martian DEM ({args.size}x{args.size}, {args.cell_size} m/px) ...")
        dem = generate_mars_dem(size=args.size, cell_size=args.cell_size, seed=args.seed)

    print(
        f"      DEM '{dem.name}': {dem.nx}x{dem.ny} cells, "
        f"elevation range {dem.elevation.min():.2f} m .. {dem.elevation.max():.2f} m"
    )

    # 2. Terrain Processing
    print(f"[2/5] Analyzing terrain (max_slope={args.max_slope} deg, max_roughness={args.max_roughness} m) ...")
    analysis = analyze_terrain(
        dem,
        max_slope_deg=args.max_slope,
        max_roughness=args.max_roughness,
        safety_margin_cells=args.safety_margin,
    )
    obs_pct = 100.0 * float(analysis.obstacle_mask.mean())
    print(f"      Detected {obs_pct:.1f}% non-traversable obstacle area (max terrain slope: {analysis.slope_deg.max():.1f} deg)")

    # 3. Path Planning (A*)
    start_rc = tuple(args.start) if args.start else (int(dem.ny * 0.14), int(dem.nx * 0.12))
    goal_rc = tuple(args.goal) if args.goal else (int(dem.ny * 0.84), int(dem.nx * 0.88))
    print(f"[3/5] Planning traversable route via A* from {start_rc} -> {goal_rc} ...")
    grid_path = astar_plan(analysis, start_rc=start_rc, goal_rc=goal_rc)
    print(f"      Raw A* grid path: {len(grid_path)} cells")

    # 4. Path Chain Generation
    print("[4/5] Building ordered Path Chain waypoints & 3D draped route ...")
    path_chain = build_path_chain(analysis, grid_path)
    json_path, csv_path = export_path_chain(path_chain, out_dir)
    print(
        f"      Path Chain: {len(path_chain.waypoints)} waypoints | "
        f"3D length: {path_chain.total_distance_m:.1f} m | "
        f"Gain/Loss: +{path_chain.elevation_gain_m:.1f}m / -{path_chain.elevation_loss_m:.1f}m | "
        f"Max slope: {path_chain.max_path_slope_deg:.1f} deg"
    )
    for wp in path_chain.waypoints:
        print(
            f"        {wp.label:<6s}  (x={wp.x:6.1f}, y={wp.y:6.1f}, z={wp.z:5.1f} m)  "
            f"slope={wp.slope_deg:4.1f} deg  cum_dist={wp.cumulative_dist_m:6.1f} m"
        )

    # 5. 3D Terrain Visualization & Outputs
    print("[5/5] Rendering PyVista 3D terrain, 2D DEM Path Chain, and combined dashboard ...")
    img_2d = render_2d_dem_path_chain(
        analysis,
        path_chain,
        out_dir / "1_dem_path_chain_2d.png",
        cmap_name=args.cmap,
        show_waypoints=args.show_waypoints,
    )
    img_3d = render_3d_pyvista_image(
        analysis,
        path_chain,
        out_dir / "2_terrain_3d_pyvista.png",
        z_exaggeration=args.z_exag,
        cmap_name=args.cmap,
        show_rover=args.rover,
        show_obstacles=args.show_obstacles,
        show_waypoints=args.show_waypoints,
    )
    img_dash = render_combined_dashboard(
        analysis,
        path_chain,
        img_3d,
        out_dir / "3_combined_dashboard.png",
        cmap_name=args.cmap,
    )

    print(f"      Saved: {img_2d}")
    print(f"      Saved: {img_3d}")
    print(f"      Saved: {img_dash}")
    print(f"      Saved: {json_path}")
    print(f"      Saved: {csv_path}")

    if args.gif:
        print("      Recording animated 3D rover traversal GIF ...")
        gif_path = record_rover_gif(
            analysis,
            path_chain,
            out_dir / "4_rover_simulation.gif",
            z_exaggeration=args.z_exag,
            cmap_name=args.cmap,
        )
        print(f"      Saved: {gif_path}")

    if not args.offscreen:
        print("\nLaunching interactive PyVista window (close window to exit) ...")
        launch_interactive_pyvista(
            analysis,
            path_chain,
            z_exaggeration=args.z_exag,
            cmap_name=args.cmap,
            show_rover=args.rover,
            show_obstacles=args.show_obstacles,
            show_waypoints=args.show_waypoints,
        )


if __name__ == "__main__":
    main()
