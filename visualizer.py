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
) -> list[pv.Actor]:
    """Render a smooth fiery red-orange bordered + bright yellow core terrain-hugging path."""
    base_pts = path_chain.dense_xyz.copy()
    base_pts[:, 2] = base_pts[:, 2] * z_exaggeration + max(0.55, cell_size * 0.55)

    n_spline = max(360, len(base_pts))
    r_outer = max(0.88, cell_size * 0.90)
    r_core = r_outer * 0.50

    actors: list[pv.Actor] = []
    outer_spline = pv.Spline(base_pts, n_points=n_spline)

    # 1. Soft red outer glow halo
    halo = outer_spline.tube(radius=r_outer * 1.32, n_sides=18)
    actors.append(plotter.add_mesh(halo, color="#d91600", lighting=False, opacity=0.32))

    # 2. Vivid opaque red-orange body ribbon
    body = outer_spline.tube(radius=r_outer, n_sides=20)
    actors.append(plotter.add_mesh(body, color="#ff2a00", lighting=False, opacity=1.0))

    # 3. Bright glowing yellow core riding cleanly along the top crest of the red-orange tube
    core_pts = base_pts.copy()
    core_pts[:, 2] += r_outer * 0.58
    core_spline = pv.Spline(core_pts, n_points=n_spline)
    core = core_spline.tube(radius=r_core, n_sides=20)
    actors.append(plotter.add_mesh(core, color="#fff23b", lighting=False, opacity=1.0))
    return actors


def _add_pin_marker(
    plotter: pv.Plotter,
    x: float,
    y: float,
    z_ground: float,
    label: str,
    color: str,
    radius: float = 1.65,
    top_down_2d: bool = False,
) -> list[pv.Actor]:
    """Place a single 3D pin + sphere + label on the terrain surface."""
    actors: list[pv.Actor] = []
    z_pin_top = z_ground + (2.4 if not top_down_2d else 1.4)
    if not top_down_2d:
        pin = pv.Line((x, y, z_ground), (x, y, z_pin_top))
        actors.append(plotter.add_mesh(pin, color=color, line_width=2.5))
    sphere = pv.Sphere(radius=radius, center=(x, y, z_pin_top))
    actors.append(plotter.add_mesh(sphere, color=color, smooth_shading=True, specular=0.5))
    lbl_actor = plotter.add_point_labels(
        np.asarray([[x, y, z_pin_top + 1.8]]),
        [label],
        font_size=12 if not top_down_2d else 11,
        text_color="#ffffff",
        fill_shape=True,
        shape_color="#111827",
        shape_opacity=0.84,
        point_size=0,
        always_visible=True,
    )
    actors.append(lbl_actor)
    return actors


def _populate_3d_scene(
    plotter: pv.Plotter,
    analysis: TerrainAnalysis,
    path_chain: Optional[PathChain],
    z_exaggeration: float = 1.4,
    cmap_name: str = "terrain",
    rover_progress_idx: Optional[int] = None,
    show_rover: bool = False,
    show_obstacles: bool = False,
    show_waypoints: bool = False,
    show_labels: bool = True,
    top_down_2d: bool = False,
) -> dict:
    """Add terrain mesh, smooth glowing path, START/GOAL markers, and optional rover.

    Returns a dict of key actors (`terrain_actor`, `path_actors`, `rover_actor`, `rover_base`)
    so interactive modes can pick directly on `terrain_actor` and update routes without rebuilding the mesh.
    """
    grid = build_terrain_mesh(analysis, z_exaggeration=z_exaggeration)
    surf = grid.extract_surface().compute_normals(cell_normals=False, point_normals=True)
    cmap = _get_colormap(cmap_name)

    terrain_actor = plotter.add_mesh(
        surf,
        scalars="Elevation (m)",
        cmap=cmap,
        smooth_shading=True,
        specular=0.14,
        specular_power=18,
        pickable=True,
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
            plotter.add_mesh(hazards, color="#ff2a2a", opacity=0.28, show_scalar_bar=False, pickable=False)

    path_actors: list[pv.Actor] = []
    if path_chain is not None:
        path_actors.extend(
            _add_glowing_path(plotter, path_chain, analysis.dem.cell_size, z_exaggeration=z_exaggeration)
        )
        markers = path_chain.waypoints if show_waypoints else [path_chain.waypoints[0], path_chain.waypoints[-1]]
        for wp in markers:
            z_ground = wp.z * z_exaggeration
            if wp.index == 0:
                color, radius = "#00e676", 1.65
            elif wp.index == len(path_chain.waypoints) - 1:
                color, radius = "#ff1744", 1.65
            else:
                color, radius = "#ffd54f", 1.05

            if show_labels:
                path_actors.extend(
                    _add_pin_marker(
                        plotter, wp.x, wp.y, z_ground, wp.label, color=color, radius=radius, top_down_2d=top_down_2d
                    )
                )
            else:
                z_pin_top = z_ground + (2.4 if not top_down_2d else 1.4)
                sphere = pv.Sphere(radius=radius, center=(wp.x, wp.y, z_pin_top))
                path_actors.append(plotter.add_mesh(sphere, color=color, smooth_shading=True, specular=0.5))

    rover_actor: Optional[pv.Actor] = None
    rover_base: Optional[pv.PolyData] = None
    if show_rover and path_chain is not None:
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
        rover_actor = plotter.add_mesh(rover_posed, color="#e8eef5", metallic=0.35, roughness=0.35, pickable=False)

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

    return {
        "terrain_actor": terrain_actor,
        "path_actors": path_actors,
        "rover_actor": rover_actor,
        "rover_base": rover_base,
    }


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

    scene = _populate_3d_scene(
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
    rover_actor = scene["rover_actor"]
    rover_base = scene["rover_base"]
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
    initial_mode: str = "pin",
    on_add_dem: Optional[Callable[[], Optional[tuple[TerrainAnalysis, PathChain]]]] = None,
    on_plan_pins: Optional[Callable[[TerrainAnalysis, tuple[int, int], tuple[int, int]], PathChain]] = None,
    on_finish_draw: Optional[Callable[[TerrainAnalysis, np.ndarray], PathChain]] = None,
    on_save_outputs: Optional[Callable[[TerrainAnalysis, PathChain], None]] = None,
) -> None:
    """Open an interactive PyVista 3D terrain window with:
      - Pin Mode (P): Left-click START then GOAL on terrain -> auto-generates A* glowing path (drag still orbits)
      - Drag-Draw Mode (D): Left-drag across terrain to draw your own route live (Middle: pan, Right: zoom, Shift+Left: orbit)
      - Hover-Draw Mode (H): Click once to start, move/hover cursor across terrain to trace, click again to finish
      - Add DEM (O): Pick and load any custom DEM file live
      - Save (S) / Clear (C): Export current route to PNG/JSON/CSV or clear pins & path
    """
    from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
    from vtkmodules.vtkRenderingCore import vtkCellPicker

    plotter = pv.Plotter(window_size=(1440, 900), title="PyVista — Interactive DEM 3D Terrain & Route Studio")
    plotter.set_background("#0c1424", top="#1b2b44")

    picker = vtkCellPicker()
    picker.SetTolerance(0.004)
    picker.PickFromListOn()

    state: dict = {
        "analysis": analysis,
        "path_chain": path_chain,
        "mode": initial_mode if initial_mode in {"pin", "drag", "hover"} else "pin",
        "terrain_actor": None,
        "path_actors": [],
        "pin_actors": [],
        "preview_actor": None,
        "rover_3d": None,
        "rover_base": None,
        "mode_actor": None,
        "info_actor": None,
        "status_actor": None,
        "pending_start_rc": None,
        "press_pos": None,
        "is_dragging": False,
        "is_hovering": False,
        "stroke_xy": [],
    }

    def _mode_banner() -> str:
        m = state["mode"]
        if m == "pin":
            return (
                "MODE [P]: DROP PINS (Left-click START -> GOAL to auto-plan  |  Left-drag: orbit)  |  "
                "D: Drag-Draw  H: Hover-Draw  O: Add DEM  S: Save  C: Clear"
            )
        if m == "drag":
            return (
                "MODE [D]: DRAG-DRAW (LEFT-drag: draw route  |  MIDDLE-drag: pan  |  RIGHT-drag: zoom  |  Shift+Left: orbit)  |  "
                "P: Pins  H: Hover  O: Add DEM  S: Save"
            )
        return (
            "MODE [H]: HOVER-DRAW (Click to start -> Hover mouse to trace -> Click to finish)  |  "
            "P: Pins  D: Drag-Draw  O: Add DEM  S: Save  C: Clear"
        )

    def _set_status(msg: str) -> None:
        if state["status_actor"] is not None:
            state["status_actor"].SetText(0, msg)

    def _refresh_hud() -> None:
        if state["mode_actor"] is not None:
            state["mode_actor"].SetText(2, _mode_banner())
        cur_analysis: TerrainAnalysis = state["analysis"]
        cur_chain: Optional[PathChain] = state["path_chain"]
        if state["info_actor"] is not None:
            if cur_chain is not None:
                warn = "  [STEEP!]" if cur_chain.max_path_slope_deg > cur_analysis.max_slope_deg else ""
                state["info_actor"].SetText(
                    3,
                    f"DEM: {cur_analysis.dem.name}  |  Length: {cur_chain.total_distance_m:.1f} m  |  "
                    f"Max Slope: {cur_chain.max_path_slope_deg:.1f} deg{warn}",
                )
            else:
                state["info_actor"].SetText(3, f"DEM: {cur_analysis.dem.name}  |  No active route")

    def _remove_actors(key: str) -> None:
        for act in state[key]:
            try:
                plotter.remove_actor(act, render=False)
            except Exception:
                pass
        state[key] = []

    def _clear_preview() -> None:
        if state["preview_actor"] is not None:
            try:
                plotter.remove_actor(state["preview_actor"], render=False)
            except Exception:
                pass
            state["preview_actor"] = None

    def _draw_active_route(new_chain: Optional[PathChain]) -> None:
        _remove_actors("path_actors")
        _remove_actors("pin_actors")
        _clear_preview()
        state["path_chain"] = new_chain
        cur_analysis: TerrainAnalysis = state["analysis"]

        if new_chain is not None:
            cs = cur_analysis.dem.cell_size
            state["path_actors"].extend(
                _add_glowing_path(plotter, new_chain, cs, z_exaggeration=z_exaggeration)
            )
            markers = new_chain.waypoints if show_waypoints else [new_chain.waypoints[0], new_chain.waypoints[-1]]
            for wp in markers:
                color = "#00e676" if wp.index == 0 else ("#ff1744" if wp.index == len(new_chain.waypoints) - 1 else "#ffd54f")
                radius = 1.65 if wp.index in (0, len(new_chain.waypoints) - 1) else 1.05
                state["path_actors"].extend(
                    _add_pin_marker(plotter, wp.x, wp.y, wp.z * z_exaggeration, wp.label, color=color, radius=radius)
                )

        _refresh_hud()
        update_rover(0.0)
        plotter.render()

    def _update_preview_stroke() -> None:
        pts_xy = state["stroke_xy"]
        if len(pts_xy) < 2:
            return
        cur_analysis: TerrainAnalysis = state["analysis"]
        arr = np.asarray(pts_xy, dtype=np.float64)
        zs = sample_elevation(cur_analysis.dem, arr[:, 0], arr[:, 1]) * z_exaggeration + max(0.75, cur_analysis.dem.cell_size * 0.75)
        pts3d = np.column_stack([arr[:, 0], arr[:, 1], zs])
        poly = pv.lines_from_points(pts3d)
        if state["preview_actor"] is None:
            state["preview_actor"] = plotter.add_mesh(
                poly,
                color="#ffef3b",
                line_width=6.0,
                render_lines_as_tubes=True,
                lighting=False,
                pickable=False,
                reset_camera=False,
            )
        else:
            state["preview_actor"].mapper.dataset.deep_copy(poly)
        plotter.render()

    def _pick_terrain_xy(screen_x: int, screen_y: int) -> Optional[tuple[float, float, float]]:
        if state["terrain_actor"] is None:
            return None
        hit = picker.Pick(screen_x, screen_y, 0.0, plotter.renderer)
        if not hit:
            return None
        px, py, pz = picker.GetPickPosition()
        dem = state["analysis"].dem
        max_x = (dem.nx - 1) * dem.cell_size
        max_y = (dem.ny - 1) * dem.cell_size
        if px < -1e-3 or py < -1e-3 or px > max_x + 1e-3 or py > max_y + 1e-3:
            return None
        return float(np.clip(px, 0.0, max_x)), float(np.clip(py, 0.0, max_y)), float(pz)

    def _handle_pin_click(screen_x: int, screen_y: int) -> None:
        picked = _pick_terrain_xy(screen_x, screen_y)
        if picked is None:
            return
        px, py, _ = picked
        cur_analysis: TerrainAnalysis = state["analysis"]
        cs = cur_analysis.dem.cell_size
        col = int(np.clip(round(px / cs), 0, cur_analysis.dem.nx - 1))
        row = int(np.clip(round(py / cs), 0, cur_analysis.dem.ny - 1))
        z_ground = float(cur_analysis.dem.elevation[row, col]) * z_exaggeration

        if state["pending_start_rc"] is None:
            _remove_actors("pin_actors")
            state["pending_start_rc"] = (row, col)
            state["pin_actors"].extend(
                _add_pin_marker(plotter, col * cs, row * cs, z_ground, "START", color="#00e676", radius=1.75)
            )
            _set_status(f"START pin placed at ({col * cs:.1f}m, {row * cs:.1f}m) — now click GOAL on terrain")
            plotter.render()
        else:
            start_rc = state["pending_start_rc"]
            goal_rc = (row, col)
            state["pending_start_rc"] = None
            _set_status("Computing autonomous A* path between START and GOAL ...")
            plotter.render()
            try:
                if on_plan_pins is not None:
                    new_chain = on_plan_pins(cur_analysis, start_rc, goal_rc)
                else:
                    from path_planner import astar_plan, build_path_chain

                    gp = astar_plan(cur_analysis, start_rc=start_rc, goal_rc=goal_rc)
                    new_chain = build_path_chain(cur_analysis, gp)
                _draw_active_route(new_chain)
                _set_status(
                    f"Auto-planned route: {new_chain.total_distance_m:.1f} m  |  "
                    f"Max slope: {new_chain.max_path_slope_deg:.1f} deg  |  Press 'S' to export"
                )
                plotter.render()
            except Exception as exc:
                _remove_actors("pin_actors")
                _set_status(f"No traversable path found: {exc}")
                plotter.render()

    def _finalize_stroke() -> None:
        pts_xy = state["stroke_xy"]
        state["stroke_xy"] = []
        state["is_dragging"] = False
        state["is_hovering"] = False
        _clear_preview()
        if len(pts_xy) < 2:
            _set_status("Stroke too short — drag or hover further across the terrain.")
            plotter.render()
            return
        cur_analysis: TerrainAnalysis = state["analysis"]
        arr = np.asarray(pts_xy, dtype=np.float64)
        try:
            if on_finish_draw is not None:
                new_chain = on_finish_draw(cur_analysis, arr)
            else:
                from path_planner import build_custom_drawn_path

                new_chain = build_custom_drawn_path(cur_analysis, arr)
            _draw_active_route(new_chain)
            warn = (
                f"  (Exceeds {cur_analysis.max_slope_deg:.0f} deg limit!)"
                if new_chain.max_path_slope_deg > cur_analysis.max_slope_deg
                else "  (Traversable)"
            )
            _set_status(
                f"Custom drawn route: {new_chain.total_distance_m:.1f} m  |  "
                f"Max slope: {new_chain.max_path_slope_deg:.1f} deg{warn}  |  Press 'S' to export"
            )
            plotter.render()
        except Exception as exc:
            _set_status(f"Could not build drawn route: {exc}")
            plotter.render()

    def _append_stroke_point(screen_x: int, screen_y: int) -> None:
        picked = _pick_terrain_xy(screen_x, screen_y)
        if picked is None:
            return
        px, py, _ = picked
        cs = state["analysis"].dem.cell_size
        min_step = max(1.0, cs * 1.2)
        if not state["stroke_xy"]:
            state["stroke_xy"].append((px, py))
            z_g = float(sample_elevation(state["analysis"].dem, np.array([px]), np.array([py]))[0]) * z_exaggeration
            _remove_actors("pin_actors")
            state["pin_actors"].extend(_add_pin_marker(plotter, px, py, z_g, "START", color="#00e676", radius=1.55))
            plotter.render()
        else:
            lx, ly = state["stroke_xy"][-1]
            if float(np.hypot(px - lx, py - ly)) >= min_step:
                state["stroke_xy"].append((px, py))
                _update_preview_stroke()

    def render_scene() -> None:
        plotter.clear_actors()
        state["path_actors"] = []
        state["pin_actors"] = []
        state["preview_actor"] = None
        state["pending_start_rc"] = None
        state["is_dragging"] = False
        state["is_hovering"] = False
        state["stroke_xy"] = []

        cur_analysis: TerrainAnalysis = state["analysis"]
        cur_chain: Optional[PathChain] = state["path_chain"]

        scene = _populate_3d_scene(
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
        state["terrain_actor"] = scene["terrain_actor"]
        state["path_actors"] = scene["path_actors"]
        state["rover_3d"] = scene["rover_actor"]
        state["rover_base"] = scene["rover_base"]

        picker.InitializePickList()
        picker.AddPickList(state["terrain_actor"])

        state["mode_actor"] = plotter.add_text(_mode_banner(), position="upper_left", font_size=9.5, color="#f8fafc")
        state["info_actor"] = plotter.add_text("", position="upper_right", font_size=9.5, color="#93c5fd")
        state["status_actor"] = plotter.add_text(
            "Ready — click START then GOAL (Pin mode) or press D / H to draw your own route.",
            position="lower_left",
            font_size=9.5,
            color="#fde68a",
        )
        plotter.add_axes(color="#e2e8f0")
        _refresh_hud()
        plotter.render()

    def update_rover(value: float) -> None:
        rover_3d = state["rover_3d"]
        rover_base = state["rover_base"]
        cur_chain: Optional[PathChain] = state["path_chain"]
        if not show_rover or rover_3d is None or rover_base is None or cur_chain is None:
            return
        cur_analysis: TerrainAnalysis = state["analysis"]
        max_idx = len(cur_chain.dense_xyz) - 2
        if max_idx < 0:
            return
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
        _set_status(
            f"Rover: {dist:.1f} / {cur_chain.total_distance_m:.1f} m  |  Elev: {elev:.1f} m  |  Slope: {slp:.1f} deg"
        )

    def set_mode(new_mode: str) -> None:
        state["mode"] = new_mode
        state["pending_start_rc"] = None
        state["is_dragging"] = False
        state["is_hovering"] = False
        state["stroke_xy"] = []
        _clear_preview()
        _remove_actors("pin_actors")
        _refresh_hud()
        if new_mode == "pin":
            _set_status("Pin Mode: Left-click START then GOAL on terrain (Left-drag still orbits).")
        elif new_mode == "drag":
            _set_status("Drag-Draw Mode: Hold Left-drag on terrain to draw your own path (Shift+Left orbits).")
        else:
            _set_status("Hover-Draw Mode: Click once on terrain, move/hover to trace, click again to finish.")
        plotter.render()

    def handle_clear() -> None:
        state["pending_start_rc"] = None
        state["is_dragging"] = False
        state["is_hovering"] = False
        state["stroke_xy"] = []
        _draw_active_route(None)
        _set_status("Cleared route & pins.")
        plotter.render()

    def handle_save() -> None:
        cur_chain: Optional[PathChain] = state["path_chain"]
        if cur_chain is None:
            _set_status("No route to save yet — drop pins or draw a route first.")
            plotter.render()
            return
        if on_save_outputs is not None:
            try:
                on_save_outputs(state["analysis"], cur_chain)
                _set_status("Saved current route to outputs/ (PNGs + path_chain.json + path_chain.csv).")
            except Exception as exc:
                _set_status(f"Save error: {exc}")
        plotter.render()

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
            _set_status(f"Add DEM error: {exc}")
            plotter.render()

    render_scene()

    # Custom TrackballCamera style intercepting left-mouse events for Pin / Drag-Draw / Hover-Draw
    style = vtkInteractorStyleTrackballCamera()
    iren = plotter.iren.interactor
    iren.SetInteractorStyle(style)

    def on_left_press(obj, _event) -> None:
        x, y = iren.GetEventPosition()
        shift = bool(iren.GetShiftKey())
        mode = state["mode"]

        if mode == "drag" and not shift:
            picked = _pick_terrain_xy(x, y)
            if picked is not None:
                state["is_dragging"] = True
                state["stroke_xy"] = []
                _append_stroke_point(x, y)
                _set_status("Drawing custom route ... release mouse button to finish.")
                return
        elif mode == "hover" and not shift:
            state["press_pos"] = (x, y)
            if state["is_hovering"]:
                _finalize_stroke()
                state["press_pos"] = None
                return
            obj.OnLeftButtonDown()
            return
        else:
            state["press_pos"] = (x, y)

        obj.OnLeftButtonDown()

    def on_mouse_move(obj, _event) -> None:
        x, y = iren.GetEventPosition()
        if state["is_dragging"] or state["is_hovering"]:
            _append_stroke_point(x, y)
            return
        obj.OnMouseMove()

    def on_left_release(obj, _event) -> None:
        x, y = iren.GetEventPosition()
        mode = state["mode"]

        if state["is_dragging"]:
            _append_stroke_point(x, y)
            _finalize_stroke()
            return

        obj.OnLeftButtonUp()
        press = state["press_pos"]
        state["press_pos"] = None
        if press is None:
            return
        if float(np.hypot(x - press[0], y - press[1])) >= 6.0:
            return  # User orbited the camera rather than clicking

        if mode == "pin":
            _handle_pin_click(x, y)
        elif mode == "hover" and not state["is_hovering"]:
            picked = _pick_terrain_xy(x, y)
            if picked is not None:
                state["is_hovering"] = True
                state["stroke_xy"] = []
                _append_stroke_point(x, y)
                _set_status("Hover-drawing active — move mouse over terrain to trace, click again to finish.")
                plotter.render()

    style.AddObserver("LeftButtonPressEvent", on_left_press)
    style.AddObserver("MouseMoveEvent", on_mouse_move)
    style.AddObserver("LeftButtonReleaseEvent", on_left_release)

    # Keyboard shortcuts
    plotter.add_key_event("p", lambda: set_mode("pin"))
    plotter.add_key_event("d", lambda: set_mode("drag"))
    plotter.add_key_event("h", lambda: set_mode("hover"))
    plotter.add_key_event("c", handle_clear)
    plotter.add_key_event("s", handle_save)
    if on_add_dem is not None:
        plotter.add_key_event("o", handle_add_dem)

    # Compact on-screen clickable buttons along the left edge
    btn_specs = [
        ("Pin (P)", (16.0, 142.0), "#00e676", lambda _v: set_mode("pin")),
        ("Drag (D)", (16.0, 102.0), "#ff5500", lambda _v: set_mode("drag")),
        ("Hover (H)", (16.0, 62.0), "#ffca3a", lambda _v: set_mode("hover")),
    ]
    if on_add_dem is not None:
        btn_specs.append(("Add DEM (O)", (16.0, 22.0), "#38bdf8", handle_add_dem))

    for label, pos, col, cb in btn_specs:
        plotter.add_checkbox_button_widget(
            callback=cb,
            value=False,
            position=pos,
            size=28,
            border_size=2,
            color_on=col,
            color_off=col,
            background_color="#111827",
        )
        plotter.add_text(label, position=(int(pos[0]) + 36, int(pos[1]) + 5), font_size=9, color="#f8fafc")

    if show_rover:
        plotter.add_slider_widget(
            callback=update_rover,
            rng=[0.0, 1.0],
            value=0.0,
            title="Rover Progress",
            pointa=(0.04, 0.24),
            pointb=(0.24, 0.24),
            style="modern",
            color="#ffca3a",
        )
        update_rover(0.0)

    plotter.show()
