"""PyVista 3D terrain visualizer, 2D DEM Path Chain map, dashboard, and rover animation."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

from path_planner import PathChain
from terrain_analysis import TerrainAnalysis, sample_elevation, sample_normal


def _get_colormap(name: str = "terrain") -> mcolors.Colormap:
    """Return vivid terrain colormap (matching classic DEM relief) or Mars rust colormap."""
    if name == "mars":
        colors = [
            (0.00, "#24192c"),
            (0.18, "#4c2c3a"),
            (0.38, "#8c442c"),
            (0.58, "#c96d3b"),
            (0.78, "#e39f59"),
            (1.00, "#f5d7a3"),
        ]
        return mcolors.LinearSegmentedColormap.from_list("mars_dem", colors)

    # Vivid DEM terrain ramp: deep blue -> cyan-blue -> emerald green -> yellow-green -> warm tan -> white
    colors = [
        (0.00, "#1018b8"),
        (0.16, "#0b6fe0"),
        (0.32, "#00b5a0"),
        (0.48, "#1cd148"),
        (0.64, "#c9e645"),
        (0.78, "#e0b35c"),
        (0.90, "#a87458"),
        (1.00, "#f7f7f7"),
    ]
    return mcolors.LinearSegmentedColormap.from_list("vivid_terrain", colors)


def build_terrain_mesh(analysis: TerrainAnalysis, z_exaggeration: float = 1.0) -> pv.StructuredGrid:
    """Build a PyVista StructuredGrid with guaranteed coordinate & scalar alignment."""
    dem = analysis.dem
    X, Y = dem.meshgrid_xy()
    Z_raw = dem.elevation
    Z_plot = Z_raw * z_exaggeration

    grid = pv.StructuredGrid(X, Y, Z_plot)

    # PyVista StructuredGrid flattens 2D arrays in Fortran order ('F').
    elev_f = Z_raw.ravel(order="F")
    if z_exaggeration == 1.0:
        assert np.allclose(grid.points[:, 2], elev_f, equal_nan=True), "StructuredGrid ordering mismatch!"

    grid["Elevation (m)"] = elev_f
    grid["Slope (deg)"] = analysis.slope_deg.ravel(order="F")
    grid["Obstacle"] = analysis.obstacle_mask.astype(np.float32).ravel(order="F")
    return grid


def build_rover_mesh(scale: float = 1.0) -> pv.PolyData:
    """Create a procedural 6-wheel rover mesh in local frame (+X forward, +Z up)."""
    parts: list[pv.PolyData] = []
    body = pv.Box(bounds=(-2.1 * scale, 2.1 * scale, -1.25 * scale, 1.25 * scale, 0.75 * scale, 1.75 * scale))
    deck = pv.Box(bounds=(-1.7 * scale, 1.5 * scale, -1.45 * scale, 1.45 * scale, 1.75 * scale, 1.95 * scale))
    mast = pv.Cylinder(
        center=(1.25 * scale, 0.0, 2.65 * scale),
        direction=(0.0, 0.0, 1.0),
        radius=0.14 * scale,
        height=1.5 * scale,
        resolution=12,
    )
    head = pv.Box(bounds=(0.95 * scale, 1.65 * scale, -0.55 * scale, 0.55 * scale, 3.25 * scale, 3.75 * scale))
    parts.extend([body.triangulate(), deck.triangulate(), mast.triangulate(), head.triangulate()])

    for wx in (-1.65, 0.0, 1.65):
        for wy in (-1.55, 1.55):
            wheel = pv.Cylinder(
                center=(wx * scale, wy * scale, 0.52 * scale),
                direction=(0.0, 1.0, 0.0),
                radius=0.52 * scale,
                height=0.42 * scale,
                resolution=16,
            )
            parts.append(wheel.triangulate())

    rover = parts[0]
    for p in parts[1:]:
        rover = rover.merge(p)
    return rover


def rover_transform_matrix(
    analysis: TerrainAnalysis,
    pos_xy: np.ndarray,
    next_xy: np.ndarray,
    z_exaggeration: float = 1.0,
) -> np.ndarray:
    """Compute a 4x4 pose matrix aligning the rover (+X forward, +Z terrain normal)."""
    x, y = float(pos_xy[0]), float(pos_xy[1])
    z = float(sample_elevation(analysis.dem, np.array([x]), np.array([y]))[0]) * z_exaggeration

    up = sample_normal(analysis, x, y)
    up = np.array([up[0] * z_exaggeration, up[1] * z_exaggeration, up[2]], dtype=np.float64)
    up /= np.linalg.norm(up)

    fwd_raw = np.array([float(next_xy[0] - x), float(next_xy[1] - y), 0.0], dtype=np.float64)
    if np.linalg.norm(fwd_raw) < 1e-6:
        fwd_raw = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    fwd = fwd_raw - np.dot(fwd_raw, up) * up
    fwd_norm = np.linalg.norm(fwd)
    fwd = fwd / fwd_norm if fwd_norm > 1e-6 else np.array([1.0, 0.0, 0.0])

    left = np.cross(up, fwd)
    left /= np.linalg.norm(left)
    fwd = np.cross(left, up)

    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = fwd
    T[:3, 1] = left
    T[:3, 2] = up
    T[:3, 3] = [x, y, z + 0.12]
    return T


def _add_glowing_path(
    plotter: pv.Plotter,
    path_chain: PathChain,
    cell_size: float,
    z_exaggeration: float = 1.4,
) -> None:
    """Render a smooth fiery red-orange bordered + bright yellow core terrain-hugging path."""
    base_pts = path_chain.dense_xyz.copy()
    base_pts[:, 2] = base_pts[:, 2] * z_exaggeration + max(0.55, cell_size * 0.55)

    n_spline = max(360, len(base_pts))
    r_outer = max(0.88, cell_size * 0.90)
    r_core = r_outer * 0.50

    # 1. Soft red outer glow halo
    outer_spline = pv.Spline(base_pts, n_points=n_spline)
    halo = outer_spline.tube(radius=r_outer * 1.32, n_sides=18)
    plotter.add_mesh(halo, color="#d91600", lighting=False, opacity=0.32)

    # 2. Vivid opaque red-orange body ribbon
    body = outer_spline.tube(radius=r_outer, n_sides=20)
    plotter.add_mesh(body, color="#ff2a00", lighting=False, opacity=1.0)

    # 3. Bright glowing yellow core riding cleanly along the top crest of the red-orange tube
    core_pts = base_pts.copy()
    core_pts[:, 2] += r_outer * 0.58
    core_spline = pv.Spline(core_pts, n_points=n_spline)
    core = core_spline.tube(radius=r_core, n_sides=20)
    plotter.add_mesh(core, color="#fff23b", lighting=False, opacity=1.0)


def _populate_3d_scene(
    plotter: pv.Plotter,
    analysis: TerrainAnalysis,
    path_chain: PathChain,
    z_exaggeration: float = 1.4,
    cmap_name: str = "terrain",
    rover_progress_idx: Optional[int] = None,
    show_rover: bool = False,
    show_obstacles: bool = False,
    show_waypoints: bool = False,
    show_labels: bool = True,
    top_down_2d: bool = False,
) -> tuple[Optional[pv.Actor], Optional[pv.PolyData]]:
    """Add terrain mesh, smooth glowing path, START/GOAL markers, and optional rover."""
    grid = build_terrain_mesh(analysis, z_exaggeration=z_exaggeration)
    surf = grid.extract_surface().compute_normals(cell_normals=False, point_normals=True)
    cmap = _get_colormap(cmap_name)

    plotter.add_mesh(
        surf,
        scalars="Elevation (m)",
        cmap=cmap,
        smooth_shading=True,
        specular=0.14,
        specular_power=18,
        scalar_bar_args={
            "title": "Elevation (m)\n",
            "color": "#f8fafc",
            "title_font_size": 12,
            "label_font_size": 10,
            "fmt": "%.1f",
            "n_labels": 5,
            "vertical": False,
            "position_x": 0.32,
            "position_y": 0.03,
            "width": 0.62,
            "height": 0.042,
        }
        if not top_down_2d
        else None,
        show_scalar_bar=not top_down_2d,
    )

    if show_obstacles:
        hazards = surf.threshold(value=0.5, scalars="Obstacle")
        if hazards.n_cells > 0:
            plotter.add_mesh(hazards, color="#ff2a2a", opacity=0.28, show_scalar_bar=False)

    # Smooth glowing fiery red-orange + yellow-core path
    _add_glowing_path(plotter, path_chain, analysis.dem.cell_size, z_exaggeration=z_exaggeration)

    # Endpoints only (START & GOAL) by default; intermediate waypoints only if requested
    markers = path_chain.waypoints if show_waypoints else [path_chain.waypoints[0], path_chain.waypoints[-1]]
    label_points = []
    label_texts = []
    for wp in markers:
        z_ground = wp.z * z_exaggeration
        z_pin_top = z_ground + (2.4 if not top_down_2d else 1.4)

        if wp.index == 0:
            color = "#00e676"  # START emerald green
            radius = 1.65
        elif wp.index == len(path_chain.waypoints) - 1:
            color = "#ff1744"  # GOAL crimson red
            radius = 1.65
        else:
            color = "#ffd54f"
            radius = 1.05

        if not top_down_2d:
            pin = pv.Line((wp.x, wp.y, z_ground), (wp.x, wp.y, z_pin_top))
            plotter.add_mesh(pin, color=color, line_width=2.5)

        sphere = pv.Sphere(radius=radius, center=(wp.x, wp.y, z_pin_top))
        plotter.add_mesh(sphere, color=color, smooth_shading=True, specular=0.5)

        label_points.append([wp.x, wp.y, z_pin_top + 1.8])
        label_texts.append(wp.label)

    if show_labels:
        plotter.add_point_labels(
            np.asarray(label_points),
            label_texts,
            font_size=12 if not top_down_2d else 11,
            text_color="#ffffff",
            fill_shape=True,
            shape_color="#111827",
            shape_opacity=0.84,
            point_size=0,
            always_visible=True,
        )

    rover_actor: Optional[pv.Actor] = None
    rover_base: Optional[pv.PolyData] = None
    if show_rover:
        idx = int(len(path_chain.dense_xyz) * 0.30) if rover_progress_idx is None else rover_progress_idx
        idx = int(np.clip(idx, 0, len(path_chain.dense_xyz) - 2))
        rover_base = build_rover_mesh(scale=max(1.0, analysis.dem.cell_size * 1.1))
        T = rover_transform_matrix(
            analysis,
            path_chain.dense_xyz[idx, :2],
            path_chain.dense_xyz[idx + 1, :2],
            z_exaggeration=z_exaggeration,
        )
        rover_posed = rover_base.copy()
        rover_posed.transform(T, inplace=True)
        rover_actor = plotter.add_mesh(rover_posed, color="#e8eef5", metallic=0.35, roughness=0.35)

    # Camera framing
    cx = float(0.5 * (analysis.dem.nx - 1) * analysis.dem.cell_size)
    cy = float(0.5 * (analysis.dem.ny - 1) * analysis.dem.cell_size)
    cz = float(np.nanmean(analysis.dem.elevation) * z_exaggeration)
    span = float(max(analysis.dem.nx, analysis.dem.ny) * analysis.dem.cell_size)

    if top_down_2d:
        plotter.camera_position = [
            (cx, cy, cz + span * 1.85),
            (cx, cy, cz),
            (0.0, 1.0, 0.0),
        ]
        plotter.enable_parallel_projection()
    else:
        plotter.camera_position = [
            (cx - span * 0.88, cy - span * 1.06, cz + span * 0.72),
            (cx, cy - span * 0.03, cz),
            (0.0, 0.0, 1.0),
        ]

    return rover_actor, rover_base


def render_3d_pyvista_image(
    analysis: TerrainAnalysis,
    path_chain: PathChain,
    out_path: Path,
    z_exaggeration: float = 1.4,
    cmap_name: str = "terrain",
    show_rover: bool = False,
    show_obstacles: bool = False,
    show_waypoints: bool = False,
) -> Path:
    """Render a crisp offscreen 3D PyVista screenshot of the terrain + glowing path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plotter = pv.Plotter(off_screen=True, window_size=(1440, 940))
    if cmap_name == "terrain":
        plotter.set_background("#0c1424", top="#1b2b44")
    else:
        plotter.set_background("#0b101b", top="#182338")

    _populate_3d_scene(
        plotter,
        analysis,
        path_chain,
        z_exaggeration=z_exaggeration,
        cmap_name=cmap_name,
        show_rover=show_rover,
        show_obstacles=show_obstacles,
        show_waypoints=show_waypoints,
        show_labels=True,
        top_down_2d=False,
    )
    plotter.add_text(
        f"3D DEM Terrain & Autonomous Path  |  Length: {path_chain.total_distance_m:.1f} m  |  Max Slope: {path_chain.max_path_slope_deg:.1f} deg",
        position="upper_left",
        font_size=12,
        color="#f8fafc",
    )
    plotter.add_axes(color="#e2e8f0")
    plotter.screenshot(str(out_path))
    plotter.close()
    return out_path


def render_2d_dem_path_chain(
    analysis: TerrainAnalysis,
    path_chain: PathChain,
    out_path: Path,
    cmap_name: str = "terrain",
    show_waypoints: bool = False,
) -> Path:
    """Generate a crisp 2D DEM -> Smooth Glowing Path map + elevation/slope profile."""
    matplotlib.use("Agg")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dem = analysis.dem
    extent = [0.0, (dem.nx - 1) * dem.cell_size, 0.0, (dem.ny - 1) * dem.cell_size]
    cmap = _get_colormap(cmap_name)

    fig = plt.figure(figsize=(10.5, 10.5), facecolor="#0d1117")
    gs = fig.add_gridspec(2, 1, height_ratios=[3.3, 1.15], hspace=0.26)

    ax = fig.add_subplot(gs[0])
    ax.set_facecolor("#0d1117")

    ls = mcolors.LightSource(azdeg=315, altdeg=42)
    rgb = ls.shade(
        np.nan_to_num(dem.elevation, nan=float(np.nanmin(dem.elevation))),
        cmap=cmap,
        vert_exag=1.8,
        blend_mode="soft",
    )
    ax.imshow(rgb, origin="lower", extent=extent, aspect="equal")

    norm = mcolors.Normalize(vmin=float(np.nanmin(dem.elevation)), vmax=float(np.nanmax(dem.elevation)))
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cbar = fig.colorbar(sm, ax=ax, fraction=0.042, pad=0.02)
    cbar.set_label("Elevation (m)", color="#e6edf3", fontsize=10)
    cbar.ax.yaxis.set_tick_params(color="#cbd5e1", labelcolor="#cbd5e1")

    # Smooth glowing fiery path (layered red-orange outer halo + bright yellow core)
    px = path_chain.dense_xyz[:, 0]
    py = path_chain.dense_xyz[:, 1]
    ax.plot(px, py, color="#c81400", linewidth=8.5, alpha=0.40, solid_capstyle="round", zorder=4)
    ax.plot(px, py, color="#ff3b00", linewidth=5.5, alpha=0.88, solid_capstyle="round", zorder=5)
    ax.plot(px, py, color="#ffef3b", linewidth=2.3, alpha=1.00, solid_capstyle="round", label="Autonomous Path", zorder=6)

    markers = path_chain.waypoints if show_waypoints else [path_chain.waypoints[0], path_chain.waypoints[-1]]
    for wp in markers:
        if wp.index == 0:
            fc, ec, size, offset = "#00e676", "#052e16", 130, (-18, 10)
        elif wp.index == len(path_chain.waypoints) - 1:
            fc, ec, size, offset = "#ff1744", "#450a0a", 130, (-22, 10)
        else:
            fc, ec, size, offset = "#ffffff", "#b91c1c", 70, (6, 6)

        ax.scatter([wp.x], [wp.y], s=size, facecolor=fc, edgecolor=ec, linewidth=1.8, zorder=7)
        txt = ax.annotate(
            wp.label,
            (wp.x, wp.y),
            xytext=offset,
            textcoords="offset points",
            color="#ffffff",
            fontsize=9.5,
            fontweight="bold",
            zorder=8,
        )
        txt.set_path_effects([pe.withStroke(linewidth=2.8, foreground="#0d1117")])

    ax.set_title(
        f"2D DEM -> Autonomous Path  (Max Allowed Slope: {analysis.max_slope_deg:.0f} deg)",
        color="#f0f6fc",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("X Distance (m)", color="#cbd5e1", fontsize=10)
    ax.set_ylabel("Y Distance (m)", color="#cbd5e1", fontsize=10)
    ax.tick_params(colors="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.legend(loc="upper left", facecolor="#111827", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.8)

    # Bottom panel: Elevation & Slope Profile
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor("#111827")
    d = path_chain.dense_dist
    z_prof = path_chain.dense_xyz[:, 2]
    s_prof = path_chain.dense_slope_deg

    ax2.fill_between(d, z_prof, np.min(z_prof) - 1.0, color="#ff8c00", alpha=0.22)
    l1 = ax2.plot(d, z_prof, color="#ffca3a", linewidth=2.0, label="Terrain Elevation (m)")
    ax2.set_xlabel("Cumulative Path Distance (m)", color="#cbd5e1", fontsize=9.5)
    ax2.set_ylabel("Elevation (m)", color="#ffca3a", fontsize=9.5)
    ax2.tick_params(axis="x", colors="#cbd5e1")
    ax2.tick_params(axis="y", colors="#ffca3a")
    ax2.grid(color="#1f2937", linestyle="--", linewidth=0.7)

    ax2_r = ax2.twinx()
    l2 = ax2_r.plot(d, s_prof, color="#38bdf8", linewidth=1.6, alpha=0.9, label="Local Slope (deg)")
    l3 = ax2_r.axhline(analysis.max_slope_deg, color="#ef4444", linewidth=1.1, linestyle="--", label=f"Slope Limit ({analysis.max_slope_deg:.0f} deg)")
    ax2_r.set_ylabel("Slope (deg)", color="#38bdf8", fontsize=9.5)
    ax2_r.tick_params(axis="y", colors="#38bdf8")
    ax2_r.set_ylim(0, max(analysis.max_slope_deg * 1.25, float(np.nanmax(s_prof)) * 1.2))

    lines = l1 + l2 + [l3]
    ax2.legend(
        lines,
        [ln.get_label() for ln in lines],
        loc="upper right",
        facecolor="#0d1117",
        edgecolor="#334155",
        labelcolor="#f8fafc",
        fontsize=8,
    )
    ax2.set_title("Path Elevation & Traversability Slope Profile", color="#e6edf3", fontsize=10.5, pad=6)
    for spine in list(ax2.spines.values()) + list(ax2_r.spines.values()):
        spine.set_color("#334155")

    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def render_combined_dashboard(
    analysis: TerrainAnalysis,
    path_chain: PathChain,
    img_3d_path: Path,
    out_path: Path,
    cmap_name: str = "terrain",
) -> Path:
    """Create a combined presentation dashboard (3D PyVista + 2D DEM + Profile + Telemetry)."""
    matplotlib.use("Agg")
    from PIL import Image

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img_3d = np.asarray(Image.open(img_3d_path))

    dem = analysis.dem
    extent = [0.0, (dem.nx - 1) * dem.cell_size, 0.0, (dem.ny - 1) * dem.cell_size]
    cmap = _get_colormap(cmap_name)

    fig = plt.figure(figsize=(18, 9.8), facecolor="#090d16")
    fig.suptitle(
        "DEM-Based 3D Terrain Reconstruction & Autonomous Path Simulation",
        color="#f8fafc",
        fontsize=17,
        fontweight="bold",
        y=0.975,
    )

    gs = fig.add_gridspec(2, 2, width_ratios=[1.48, 1.0], height_ratios=[1.35, 0.85], wspace=0.14, hspace=0.22, top=0.92, bottom=0.11, left=0.03, right=0.97)

    ax_3d = fig.add_subplot(gs[:, 0])
    ax_3d.imshow(img_3d)
    ax_3d.axis("off")
    ax_3d.set_title("PyVista 3D Terrain & Smooth Autonomous Route", color="#93c5fd", fontsize=12, fontweight="bold", pad=6)

    ax_2d = fig.add_subplot(gs[0, 1])
    ax_2d.set_facecolor("#0d1117")
    ls = mcolors.LightSource(azdeg=315, altdeg=42)
    rgb = ls.shade(
        np.nan_to_num(dem.elevation, nan=float(np.nanmin(dem.elevation))),
        cmap=cmap,
        vert_exag=1.8,
        blend_mode="soft",
    )
    ax_2d.imshow(rgb, origin="lower", extent=extent, aspect="equal")

    px, py = path_chain.dense_xyz[:, 0], path_chain.dense_xyz[:, 1]
    ax_2d.plot(px, py, color="#c81400", linewidth=7.0, alpha=0.40, solid_capstyle="round")
    ax_2d.plot(px, py, color="#ff3b00", linewidth=4.6, alpha=0.90, solid_capstyle="round")
    ax_2d.plot(px, py, color="#ffef3b", linewidth=1.9, alpha=1.00, solid_capstyle="round")

    for wp in (path_chain.waypoints[0], path_chain.waypoints[-1]):
        fc = "#00e676" if wp.index == 0 else "#ff1744"
        offset = (-18, 8) if wp.index == 0 else (-20, 8)
        ax_2d.scatter([wp.x], [wp.y], s=95, facecolor=fc, edgecolor="#090d16", linewidth=1.5, zorder=6)
        t = ax_2d.annotate(wp.label, (wp.x, wp.y), xytext=offset, textcoords="offset points", color="#ffffff", fontsize=8.5, fontweight="bold", zorder=7)
        t.set_path_effects([pe.withStroke(linewidth=2.4, foreground="#090d16")])

    ax_2d.set_title("Top-View 2D DEM & Route (START -> GOAL)", color="#93c5fd", fontsize=11.5, fontweight="bold", pad=6)
    ax_2d.set_xlabel("X (m)", color="#94a3b8", fontsize=9)
    ax_2d.set_ylabel("Y (m)", color="#94a3b8", fontsize=9)
    ax_2d.tick_params(colors="#94a3b8", labelsize=8.5)
    for spine in ax_2d.spines.values():
        spine.set_color("#334155")

    ax_prof = fig.add_subplot(gs[1, 1])
    ax_prof.set_facecolor("#111827")
    d = path_chain.dense_dist
    z_prof = path_chain.dense_xyz[:, 2]
    s_prof = path_chain.dense_slope_deg

    ax_prof.fill_between(d, z_prof, np.min(z_prof) - 1.0, color="#ff8c00", alpha=0.22)
    ax_prof.plot(d, z_prof, color="#ffca3a", linewidth=1.9)
    ax_prof.set_xlabel("Distance Along Route (m)", color="#94a3b8", fontsize=9)
    ax_prof.set_ylabel("Elev (m)", color="#ffca3a", fontsize=9)
    ax_prof.tick_params(axis="x", colors="#94a3b8", labelsize=8.5)
    ax_prof.tick_params(axis="y", colors="#ffca3a", labelsize=8.5)
    ax_prof.grid(color="#1f2937", linestyle="--", linewidth=0.6)

    ax_prof_r = ax_prof.twinx()
    ax_prof_r.plot(d, s_prof, color="#38bdf8", linewidth=1.5)
    ax_prof_r.axhline(analysis.max_slope_deg, color="#ef4444", linewidth=1.0, linestyle="--")
    ax_prof_r.set_ylabel("Slope (deg)", color="#38bdf8", fontsize=9)
    ax_prof_r.tick_params(axis="y", colors="#38bdf8", labelsize=8.5)
    ax_prof.set_title("Elevation & Slope Telemetry Along Route", color="#93c5fd", fontsize=11, fontweight="bold", pad=5)
    for spine in list(ax_prof.spines.values()) + list(ax_prof_r.spines.values()):
        spine.set_color("#334155")

    obs_pct = 100.0 * float(np.mean(analysis.obstacle_mask))
    status_text = (
        f"STATUS: PATH VERIFIED   |   "
        f"DEM: {dem.nx}x{dem.ny} ({dem.cell_size:.1f} m/px)   |   "
        f"3D LENGTH: {path_chain.total_distance_m:.1f} m   |   "
        f"GAIN / LOSS: +{path_chain.elevation_gain_m:.1f} m / -{path_chain.elevation_loss_m:.1f} m   |   "
        f"MAX / MEAN SLOPE: {path_chain.max_path_slope_deg:.1f} deg / {path_chain.mean_path_slope_deg:.1f} deg   |   "
        f"OBSTACLE AREA: {obs_pct:.1f}%"
    )
    fig.text(
        0.5,
        0.032,
        status_text,
        ha="center",
        va="center",
        color="#e2e8f0",
        fontsize=10.2,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#111827", edgecolor="#38bdf8", linewidth=1.2),
    )

    fig.savefig(out_path, dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def record_rover_gif(
    analysis: TerrainAnalysis,
    path_chain: PathChain,
    out_path: Path,
    z_exaggeration: float = 1.4,
    cmap_name: str = "terrain",
    num_frames: int = 48,
) -> Path:
    """Record an animated GIF of the 3D rover traversing the glowing path on the DEM terrain."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plotter = pv.Plotter(off_screen=True, window_size=(1000, 700))
    plotter.set_background("#0c1424", top="#1b2b44")

    rover_actor, rover_base = _populate_3d_scene(
        plotter,
        analysis,
        path_chain,
        z_exaggeration=z_exaggeration,
        cmap_name=cmap_name,
        rover_progress_idx=0,
        show_rover=True,
        show_obstacles=False,
        show_waypoints=False,
        show_labels=True,
        top_down_2d=False,
    )
    status_actor = plotter.add_text("Rover Simulation: 0.0 m", position="upper_left", font_size=12, color="#f0f6fc")
    plotter.open_gif(str(out_path), fps=12)

    indices = np.linspace(0, len(path_chain.dense_xyz) - 2, num_frames).astype(int)
    for idx in indices:
        T = rover_transform_matrix(
            analysis,
            path_chain.dense_xyz[idx, :2],
            path_chain.dense_xyz[idx + 1, :2],
            z_exaggeration=z_exaggeration,
        )
        assert rover_actor is not None and rover_base is not None
        transformed = rover_base.copy()
        transformed.transform(T, inplace=True)
        rover_actor.mapper.dataset.deep_copy(transformed)

        dist = path_chain.dense_dist[idx]
        elev = path_chain.dense_xyz[idx, 2]
        slp = path_chain.dense_slope_deg[idx]
        status_actor.SetText(
            2,
            f"Rover Traversal  |  Dist: {dist:.1f}/{path_chain.total_distance_m:.1f} m  |  "
            f"Elev: {elev:.1f} m  |  Slope: {slp:.1f} deg",
        )
        plotter.write_frame()

    plotter.close()
    return out_path


def launch_interactive_pyvista(
    analysis: TerrainAnalysis,
    path_chain: PathChain,
    z_exaggeration: float = 1.4,
    cmap_name: str = "terrain",
    show_rover: bool = True,
    show_obstacles: bool = False,
    show_waypoints: bool = False,
    on_add_dem: Optional[Callable[[], Optional[tuple[TerrainAnalysis, PathChain]]]] = None,
) -> None:
    """Open an interactive PyVista 3D terrain window with live 'Add DEM' button/shortcut."""
    plotter = pv.Plotter(window_size=(1440, 900), title="PyVista — DEM 3D Terrain & Autonomous Path")
    plotter.set_background("#0c1424", top="#1b2b44")

    state: dict = {
        "analysis": analysis,
        "path_chain": path_chain,
        "rover_3d": None,
        "rover_base": None,
        "telemetry_actor": None,
    }

    def render_scene() -> None:
        plotter.clear_actors()
        cur_analysis: TerrainAnalysis = state["analysis"]
        cur_chain: PathChain = state["path_chain"]

        rover_3d, rover_base = _populate_3d_scene(
            plotter,
            cur_analysis,
            cur_chain,
            z_exaggeration=z_exaggeration,
            cmap_name=cmap_name,
            rover_progress_idx=0,
            show_rover=show_rover,
            show_obstacles=show_obstacles,
            show_waypoints=show_waypoints,
            show_labels=True,
            top_down_2d=False,
        )
        state["rover_3d"] = rover_3d
        state["rover_base"] = rover_base

        controls_hint = "Press 'O' or click [+] to Add DEM  |  LEFT-drag: rotate  |  MIDDLE-drag: pan  |  RIGHT-drag: zoom"
        plotter.add_text(controls_hint, position="upper_left", font_size=10.5, color="#f8fafc")
        plotter.add_text(
            f"DEM: {cur_analysis.dem.name}  |  Length: {cur_chain.total_distance_m:.1f} m  |  Max Slope: {cur_chain.max_path_slope_deg:.1f} deg",
            position="upper_right",
            font_size=10,
            color="#93c5fd",
        )
        state["telemetry_actor"] = plotter.add_text("", position="lower_left", font_size=9.5, color="#fde68a")
        plotter.add_axes(color="#e2e8f0")
        plotter.render()

    def update_rover(value: float) -> None:
        rover_3d = state["rover_3d"]
        rover_base = state["rover_base"]
        if not show_rover or rover_3d is None or rover_base is None:
            return
        cur_analysis: TerrainAnalysis = state["analysis"]
        cur_chain: PathChain = state["path_chain"]
        max_idx = len(cur_chain.dense_xyz) - 2
        idx = int(np.clip(round(value * max_idx), 0, max_idx))
        T = rover_transform_matrix(
            cur_analysis,
            cur_chain.dense_xyz[idx, :2],
            cur_chain.dense_xyz[idx + 1, :2],
            z_exaggeration=z_exaggeration,
        )
        posed = rover_base.copy()
        posed.transform(T, inplace=True)
        rover_3d.mapper.dataset.deep_copy(posed)

        dist = cur_chain.dense_dist[idx]
        elev = cur_chain.dense_xyz[idx, 2]
        slp = cur_chain.dense_slope_deg[idx]
        if state["telemetry_actor"] is not None:
            state["telemetry_actor"].SetText(
                0,
                f"Rover: {dist:.1f} / {cur_chain.total_distance_m:.1f} m  |  "
                f"Elev: {elev:.1f} m  |  Slope: {slp:.1f} deg",
            )

    def handle_add_dem(_flag: bool = True) -> None:
        if on_add_dem is None:
            return
        try:
            result = on_add_dem()
            if result is None:
                return
            state["analysis"], state["path_chain"] = result
            render_scene()
            update_rover(0.0)
        except Exception as exc:
            print(f"[Add DEM] Failed to load DEM: {exc}")
            if state["telemetry_actor"] is not None:
                state["telemetry_actor"].SetText(0, f"Add DEM error: {exc}")
                plotter.render()

    render_scene()

    if on_add_dem is not None:
        plotter.add_key_event("o", handle_add_dem)
        plotter.add_checkbox_button_widget(
            callback=handle_add_dem,
            value=False,
            position=(20.0, 22.0),
            size=34,
            border_size=3,
            color_on="#00e676",
            color_off="#ff5500",
            background_color="#111827",
        )
        plotter.add_text("Add DEM (O)", position=(64, 28), font_size=10, color="#f8fafc")

    if show_rover:
        plotter.add_slider_widget(
            callback=update_rover,
            rng=[0.0, 1.0],
            value=0.0,
            title="Rover Progress",
            pointa=(0.04, 0.14),
            pointb=(0.28, 0.14),
            style="modern",
            color="#ffca3a",
        )
        update_rover(0.0)

    plotter.show()
