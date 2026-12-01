#!/usr/bin/env python3
"""DEM -> Path Chain -> 3D Terrain Simulation (PyVista)

Complete 5-stage autonomous rover pipeline with custom DEM map import:
  1. DEM Input (add your own .tif/.asc/.npy/.csv/.png map, pick via dialog, or use synthetic DEM)
  2. Terrain Processing (elevation, slope, roughness, obstacle/cost map)
  3. Path Planning (8-connected traversability A*)
  4. Smooth Path & Path Chain Generation (spline route + JSON/CSV export)
  5. 3D Terrain Visualization (PyVista glowing path + live 'Add DEM' button + 2D DEM & dashboard)

Usage:
  python3 main.py                                   # Run default DEM and open interactive PyVista window
  python3 main.py --add-dem                         # Pick your own DEM via file dialog, save to dems/, and run
  python3 main.py --add-dem map.tif --dem-name mars # Add a DEM file into dems/ under a custom name and run
  python3 main.py --list-dems                       # Show all custom DEM maps saved in dems/
  python3 main.py --dem mars                        # Run on a saved DEM name or any file path
  python3 main.py --browse                          # Pick any DEM file once without saving to dems/
  python3 main.py --offscreen                       # Headless export of PNGs + JSON/CSV
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np

from dem_loader import (
    DEMData,
    add_custom_dem,
    generate_mars_dem,
    list_custom_dems,
    load_dem,
    pick_dem_file_dialog,
    resolve_dem_input,
)
from path_planner import (
    PathChain,
    astar_chain,
    astar_plan,
    build_custom_drawn_path,
    build_path_chain,
    export_path_chain,
    pick_default_start_goal,
)
from terrain_analysis import TerrainAnalysis, analyze_terrain
from visualizer import (
    launch_interactive_pyvista,
    record_rover_gif,
    render_2d_dem_path_chain,
    render_3d_pyvista_image,
    render_combined_dashboard,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DEM -> Path Chain -> 3D Terrain Simulation in PyVista")
    parser.add_argument(
        "--add-dem",
        nargs="?",
        const="__PICK__",
        default=None,
        metavar="PATH",
        help="Add your own DEM file (.tif/.asc/.npy/.csv/.png) into dems/. Omit PATH to open a file picker.",
    )
    parser.add_argument("--dem-name", type=str, default=None, help="Optional saved name when using --add-dem.")
    parser.add_argument("--list-dems", action="store_true", help="List all custom DEM maps saved in dems/ and exit.")
    parser.add_argument("--browse", action="store_true", help="Open a file picker to load a DEM map directly.")
    parser.add_argument("--dem", type=str, default=None, help="DEM file path, folder (e.g. DEM-2), or saved map name from dems/.")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic DEM even if dems/DEM-2 is present.")
    parser.add_argument("--size", type=int, default=160, help="Grid size for synthetic DEM (default: 160).")
    parser.add_argument("--cell-size", type=float, default=1.0, help="Meters per DEM pixel (default: 1.0).")
    parser.add_argument("--nodata", type=float, default=None, help="Optional NoData sentinel value for custom DEM.")
    parser.add_argument("--downsample", type=int, default=0, help="Downsample stride (0 = auto for >420px rasters).")
    parser.add_argument("--z-scale", type=float, default=1.0, help="Multiply raw DEM elevations by this factor (default: 1.0).")
    parser.add_argument("--z-exag", type=float, default=None, help="Visual vertical exaggeration in 3D PyVista (default: 6.0 for DEM-2, 1.4 for synthetic).")
    parser.add_argument("--cmap", type=str, choices=["terrain", "mars"], default="terrain", help="Terrain elevation colormap (default: terrain).")
    parser.add_argument("--show-obstacles", action="store_true", help="Overlay semi-transparent red hazard masks in 3D.")
    parser.add_argument("--show-waypoints", action="store_true", help="Show intermediate WP 1..N markers instead of START/GOAL only.")
    parser.add_argument("--rover", action="store_true", help="Show the 3D rover mesh on static renders and interactive slider.")
    parser.add_argument("--max-slope", type=float, default=22.0, help="Max traversable rover slope in degrees (default: 22).")
    parser.add_argument("--max-roughness", type=float, default=None, help="Max local 3x3 elevation std in meters (default: auto).")
    parser.add_argument("--safety-margin", type=int, default=2, help="Obstacle inflation radius in cells (default: 2).")
    parser.add_argument("--start", type=int, nargs=2, metavar=("ROW", "COL"), default=None, help="Start grid cell (row col).")
    parser.add_argument("--goal", type=int, nargs=2, metavar=("ROW", "COL"), default=None, help="Goal grid cell (row col).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for synthetic DEM (default: 42).")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["pin", "drag", "hover", "orbit"],
        default="pin",
        help="Initial interactive mode: pin (1st click START -> 2nd click GOAL), drag (left-drag draw), hover (click-move-click), orbit (rotate).",
    )
    parser.add_argument("--out-dir", type=str, default="outputs", help="Output directory for figures and waypoints.")
    parser.add_argument("--offscreen", action="store_true", help="Skip interactive PyVista window (render files only).")
    parser.add_argument("--gif", action="store_true", help="Also render an animated 3D rover traversal GIF.")
    return parser.parse_args()


def _print_dem_library() -> None:
    entries = list_custom_dems()
    if not entries:
        print("No custom DEM maps saved in dems/ yet.")
        print("Add one with:  python3 main.py --add-dem /path/to/your_map.tif")
        print("Or open dialog: python3 main.py --add-dem")
        return
    print(f"Saved custom DEM maps in dems/ ({len(entries)}):")
    for entry in entries:
        shape = entry.get("shape")
        shape_str = f"{shape[1]}x{shape[0]}" if shape else "auto"
        elev_str = (
            f"{entry['elev_min']}..{entry['elev_max']} m"
            if "elev_min" in entry and "elev_max" in entry
            else ""
        )
        print(f"  - {entry['name']:<20s}  file={entry['filename']:<24s}  grid={shape_str:<10s}  {elev_str}")
    print("\nRun any saved DEM with:  python3 main.py --dem <name>")


def _default_z_exag(dem: DEMData, requested: Optional[float]) -> float:
    """Use 6.0x dramatic relief for DEM-2 (matching the reference 3D map) unless overridden."""
    if requested is not None:
        return float(requested)
    if "DEM-2" in dem.name:
        return 6.0
    return 1.4


def _dem2_landmark_camera(analysis: TerrainAnalysis, z_exag: float) -> Optional[list]:
    """Return the exact NE->SW camera framing the North-520k plateau->saddle->mesa landmark on DEM-2."""
    if "DEM-2" not in analysis.dem.name:
        return None
    z_ref = float(np.nanmedian(analysis.dem.elevation))
    cam_dz = 920.0 if z_exag >= 3.0 else 660.0
    focal = (5740.0, 8240.0, z_ref + (45.0 if z_exag >= 3.0 else 0.0))
    pos = (6820.0, 9620.0, z_ref + cam_dz)
    return [pos, focal, (0.0, 0.0, 1.0)]


def _dem2_landmark_waypoints(dem: DEMData) -> list[tuple[int, int]]:
    """Exact North-520k plateau -> around mini-butte -> saddle ramp -> upper mesa waypoints."""
    cs = dem.cell_size
    ctrl_xy = [
        (6320.0, 8620.0),  # START: smooth green foreground bench behind yellow-tan dome
        (6000.0, 8650.0),  # past front of small center cone
        (5660.0, 8610.0),  # across open green bench
        (5320.0, 8460.0),  # outer right sweep around twin-peaked mini-butte
        (5450.0, 8180.0),  # sharp left hook behind mini-butte into saddle notch
        (5390.0, 7900.0),  # climb straight up green ramp next to curved mesa cliff
        (5140.0, 7680.0),  # bend right onto flat upper green mesa
        (5020.0, 7420.0),  # gentle curve across upper plateau
        (5120.0, 7180.0),  # GOAL on upper mesa
    ]
    return [
        (
            int(np.clip(round(y / cs), 0, dem.ny - 1)),
            int(np.clip(round(x / cs), 0, dem.nx - 1)),
        )
        for x, y in ctrl_xy
    ]


def run_pipeline(
    dem: DEMData,
    args: argparse.Namespace,
    out_dir: Path,
    custom_start: Optional[tuple[int, int]] = None,
    custom_goal: Optional[tuple[int, int]] = None,
) -> tuple[TerrainAnalysis, PathChain]:
    """Run stages 2-5 (terrain analysis, A*, smooth path, exports, and image renders) on a DEM."""
    z_min = float(np.nanmin(dem.elevation))
    z_max = float(np.nanmax(dem.elevation))
    print(f"      DEM '{dem.name}': {dem.nx}x{dem.ny} cells ({dem.cell_size:.2f} m/px), elevation {z_min:.2f} m .. {z_max:.2f} m")

    # Adaptive roughness threshold if user didn't explicitly override --max-roughness
    max_rough = args.max_roughness
    if max_rough is None:
        max_rough = max(1.35, dem.cell_size * np.tan(np.radians(args.max_slope)) * 3.2)

    margin = 1 if ("DEM-2" in dem.name and args.safety_margin == 2) else args.safety_margin
    print(f"[2/5] Analyzing terrain (max_slope={args.max_slope} deg, max_roughness={max_rough:.2f} m) ...")
    analysis = analyze_terrain(
        dem,
        max_slope_deg=args.max_slope,
        max_roughness=max_rough,
        safety_margin_cells=margin,
    )
    obs_pct = 100.0 * float(analysis.obstacle_mask.mean())
    print(f"      Detected {obs_pct:.1f}% non-traversable obstacle area (max terrain slope: {np.nanmax(analysis.slope_deg):.1f} deg)")

    if custom_start is None and custom_goal is None and "DEM-2" in dem.name:
        guide_wps = _dem2_landmark_waypoints(dem)
        print(f"[3/5] Planning exact landmark A* route {guide_wps[0]} -> {guide_wps[-1]} ({len(guide_wps)} guide points) ...")
        grid_path = astar_chain(analysis, guide_wps)
    else:
        if custom_start is None or custom_goal is None:
            auto_start, auto_goal = pick_default_start_goal(analysis)
            start_rc = custom_start if custom_start is not None else auto_start
            goal_rc = custom_goal if custom_goal is not None else auto_goal
        else:
            start_rc, goal_rc = custom_start, custom_goal
        print(f"[3/5] Planning traversable route via A* from {start_rc} -> {goal_rc} ...")
        grid_path = astar_plan(analysis, start_rc=start_rc, goal_rc=goal_rc)
    print(f"      Raw A* grid path: {len(grid_path)} cells")

    print("[4/5] Building smooth terrain-draped route & Path Chain waypoints ...")
    path_chain = build_path_chain(analysis, grid_path)
    json_path, csv_path = export_path_chain(path_chain, out_dir)
    print(
        f"      Route: {len(path_chain.waypoints)} waypoints | "
        f"3D length: {path_chain.total_distance_m:.1f} m | "
        f"Gain/Loss: +{path_chain.elevation_gain_m:.1f}m / -{path_chain.elevation_loss_m:.1f}m | "
        f"Max slope: {path_chain.max_path_slope_deg:.1f} deg"
    )

    z_exag = _default_z_exag(dem, args.z_exag)
    cam_pos = _dem2_landmark_camera(analysis, z_exag)
    scale_label = "true 1:1 scale" if abs(z_exag - 1.0) < 1e-3 else f"{z_exag:.1f}x relief"

    print(f"[5/5] Rendering PyVista 3D terrain ({scale_label}), 2D DEM map, and combined dashboard ...")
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
        z_exaggeration=z_exag,
        cmap_name=args.cmap,
        show_rover=args.rover,
        show_obstacles=args.show_obstacles,
        show_waypoints=args.show_waypoints,
        camera_position=cam_pos,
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
            z_exaggeration=z_exag,
            cmap_name=args.cmap,
        )
        print(f"      Saved: {gif_path}")

    return analysis, path_chain


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.list_dems:
        _print_dem_library()
        return

    # 1. DEM Input (Add custom DEM, browse via dialog, load by name/path, or synthetic default)
    if args.add_dem is not None:
        src_path = pick_dem_file_dialog() if args.add_dem == "__PICK__" else Path(args.add_dem)
        if src_path is None:
            print("Cancelled — no DEM file selected.")
            return
        print(f"[1/5] Adding custom DEM '{src_path}' into dems/ library ...")
        saved_name, saved_path, dem = add_custom_dem(
            src_path,
            name=args.dem_name,
            cell_size=args.cell_size,
            z_scale=args.z_scale,
            nodata=args.nodata,
        )
        print(f"      Saved to dems/ as '{saved_name}' ({saved_path})")
    elif args.browse:
        src_path = pick_dem_file_dialog()
        if src_path is None:
            print("Cancelled — no DEM file selected.")
            return
        print(f"[1/5] Loading selected DEM from {src_path} ...")
        dem = load_dem(
            src_path,
            cell_size=args.cell_size,
            nodata=args.nodata,
            downsample=args.downsample,
            z_scale=args.z_scale,
        )
    elif args.dem:
        resolved_path, meta = resolve_dem_input(args.dem)
        cell_size = float(meta.get("cell_size", args.cell_size)) if args.cell_size == 1.0 else args.cell_size
        z_scale = float(meta.get("z_scale", args.z_scale)) if args.z_scale == 1.0 else args.z_scale
        nodata = meta.get("nodata", args.nodata) if args.nodata is None else args.nodata
        print(f"[1/5] Loading DEM from {resolved_path} ...")
        dem = load_dem(
            resolved_path,
            cell_size=cell_size,
            nodata=nodata,
            downsample=args.downsample,
            z_scale=z_scale,
        )
        if meta.get("name"):
            dem.name = str(meta["name"])
    else:
        default_dem2 = Path(__file__).resolve().parent / "dems" / "DEM-2" / "com_dem.vrt"
        if not args.synthetic and default_dem2.exists():
            dem2_stride = args.downsample if args.downsample > 0 else 20  # 800x900 (10 m/px) sharp detail
            print(f"[1/5] Loading DEM-2 mosaic from {default_dem2} (stride={dem2_stride}) ...")
            dem = load_dem(
                default_dem2,
                cell_size=args.cell_size,
                nodata=args.nodata,
                downsample=dem2_stride,
                z_scale=args.z_scale,
            )
            dem.name = "DEM-2 (com_dem.vrt)"
        else:
            print(f"[1/5] Generating synthetic DEM ({args.size}x{args.size}, {args.cell_size} m/px) ...")
            dem = generate_mars_dem(size=args.size, cell_size=args.cell_size, seed=args.seed)

    start_rc = tuple(args.start) if args.start else None
    goal_rc = tuple(args.goal) if args.goal else None
    analysis, path_chain = run_pipeline(dem, args, out_dir, custom_start=start_rc, custom_goal=goal_rc)
    z_exag_live = _default_z_exag(dem, args.z_exag)

    if not args.offscreen:
        def _export_current_route(cur_analysis: TerrainAnalysis, cur_chain: PathChain) -> None:
            cur_z_exag = _default_z_exag(cur_analysis.dem, args.z_exag)
            json_p, csv_p = export_path_chain(cur_chain, out_dir)
            img_2d = render_2d_dem_path_chain(
                cur_analysis,
                cur_chain,
                out_dir / "1_dem_path_chain_2d.png",
                cmap_name=args.cmap,
                show_waypoints=args.show_waypoints,
            )
            img_3d = render_3d_pyvista_image(
                cur_analysis,
                cur_chain,
                out_dir / "2_terrain_3d_pyvista.png",
                z_exaggeration=cur_z_exag,
                cmap_name=args.cmap,
                show_rover=args.rover,
                show_obstacles=args.show_obstacles,
                show_waypoints=args.show_waypoints,
            )
            img_dash = render_combined_dashboard(
                cur_analysis,
                cur_chain,
                img_3d,
                out_dir / "3_combined_dashboard.png",
                cmap_name=args.cmap,
            )
            print(f"[Export] Saved {img_2d}, {img_3d}, {img_dash}, {json_p}, {csv_p}")

        def _interactive_add_dem() -> Optional[tuple[TerrainAnalysis, PathChain]]:
            picked = pick_dem_file_dialog()
            if picked is None:
                return None
            print(f"\n[Add DEM] Importing '{picked}' into dems/ ...")
            saved_name, saved_path, new_dem = add_custom_dem(
                picked,
                cell_size=args.cell_size,
                z_scale=args.z_scale,
                nodata=args.nodata,
            )
            print(f"[Add DEM] Saved '{saved_name}' ({saved_path}) — recomputing 3D terrain & path ...")
            return run_pipeline(new_dem, args, out_dir)

        def _interactive_plan_pins(
            cur_analysis: TerrainAnalysis,
            pin_start: tuple[int, int],
            pin_goal: tuple[int, int],
        ) -> PathChain:
            print(f"\n[Drop Pins] Planning A* route {pin_start} -> {pin_goal} ...")
            gp = astar_plan(cur_analysis, start_rc=pin_start, goal_rc=pin_goal)
            chain = build_path_chain(cur_analysis, gp)
            export_path_chain(chain, out_dir)
            print(f"[Drop Pins] Route ready: {chain.total_distance_m:.1f} m | Max slope: {chain.max_path_slope_deg:.1f} deg")
            return chain

        def _interactive_finish_draw(cur_analysis: TerrainAnalysis, drawn_xy: np.ndarray) -> PathChain:
            chain = build_custom_drawn_path(cur_analysis, drawn_xy)
            export_path_chain(chain, out_dir)
            print(
                f"\n[Custom Draw] Route built: {chain.total_distance_m:.1f} m | "
                f"Gain/Loss: +{chain.elevation_gain_m:.1f}m / -{chain.elevation_loss_m:.1f}m | "
                f"Max slope: {chain.max_path_slope_deg:.1f} deg"
            )
            return chain

        print(
            "\nLaunching interactive PyVista Route Studio:\n"
            "  [P] Pin Mode    — Left-click START then GOAL on terrain -> auto-plans A* path (Left-drag orbits)\n"
            "  [D] Drag-Draw   — Left-drag across terrain to draw your own path (Middle: pan, Right: zoom, Shift+Left: orbit)\n"
            "  [H] Hover-Draw  — Click to start, hover/move mouse across terrain to trace, click again to finish\n"
            "  [O] Add DEM     — Pick & load your own DEM file live\n"
            "  [S] Save        — Export current route to PNG + JSON + CSV  |  [C] Clear route\n"
        )
        launch_interactive_pyvista(
            analysis,
            path_chain,
            z_exaggeration=z_exag_live,
            cmap_name=args.cmap,
            show_rover=args.rover,
            show_obstacles=args.show_obstacles,
            show_waypoints=args.show_waypoints,
            initial_mode=args.mode,
            camera_position=_dem2_landmark_camera(analysis, z_exag_live),
            on_add_dem=_interactive_add_dem,
            on_plan_pins=_interactive_plan_pins,
            on_finish_draw=_interactive_finish_draw,
            on_save_outputs=_export_current_route,
        )


if __name__ == "__main__":
    main()
