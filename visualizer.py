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


def _z_ref_of(analysis: TerrainAnalysis) -> float:
    """Reference median elevation for centered vertical exaggeration."""
    return float(np.nanmedian(analysis.dem.elevation))


def _display_z(z: np.ndarray | float, z_ref: float, z_exaggeration: float) -> np.ndarray | float:
    """Apply visual vertical exaggeration centered around z_ref."""
    return z_ref + (z - z_ref) * z_exaggeration


def _dem_span(analysis: TerrainAnalysis) -> float:
    """Horizontal extent (meters) of the DEM."""
    return float(max(analysis.dem.nx - 1, analysis.dem.ny - 1) * analysis.dem.cell_size)


def compute_auto_z_exag(analysis: TerrainAnalysis) -> float:
    """Choose a visually clear vertical exaggeration proportional to horizontal span vs relief."""
    span = _dem_span(analysis)
    valid = analysis.dem.elevation[np.isfinite(analysis.dem.elevation)]
    if len(valid) < 2:
        return 1.4
    p2, p98 = np.percentile(valid, [2, 98])
    relief = max(float(p98 - p2), 1.0)
    return float(np.clip(0.115 * span / relief, 1.3, 6.0))


def build_terrain_mesh(analysis: TerrainAnalysis, z_exaggeration: float = 1.0) -> pv.StructuredGrid:
    """Build a PyVista StructuredGrid with centered Z exaggeration and NoData cell masking."""
    dem = analysis.dem
    X, Y = dem.meshgrid_xy()
    Z_raw = dem.elevation
    valid = np.isfinite(Z_raw)
    z_ref = float(np.nanmedian(Z_raw)) if np.any(valid) else 0.0
    safe_Z = np.where(valid, Z_raw, z_ref)
    Z_plot = _display_z(safe_Z, z_ref, z_exaggeration)

    grid = pv.StructuredGrid(X, Y, Z_plot)

    # PyVista StructuredGrid flattens 2D arrays in Fortran order ('F').
    grid["Elevation (m)"] = safe_Z.ravel(order="F")
    grid["Slope (deg)"] = np.where(np.isfinite(analysis.slope_deg), analysis.slope_deg, 0.0).ravel(order="F")
    grid["Obstacle"] = analysis.obstacle_mask.astype(np.float32).ravel(order="F")

    cell_valid = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    grid.cell_data["valid_cell"] = cell_valid.ravel(order="F").astype(np.uint8)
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
    z_ref = _z_ref_of(analysis)
    z_raw = float(sample_elevation(analysis.dem, np.array([x]), np.array([y]))[0])
    z = float(_display_z(z_raw, z_ref, z_exaggeration))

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
    T[:3, 3] = [x, y, z + max(0.12, _dem_span(analysis) * 0.001)]
    return T


def _add_glowing_path(
    plotter: pv.Plotter,
    analysis: TerrainAnalysis,
    path_chain: PathChain,
    z_exaggeration: float = 1.0,
) -> list[pv.Actor]:
    """Render a sleek zoom-invariant fiery red-orange + bright yellow core terrain-hugging path.

    Uses screen-space rounded tubes (`render_lines_as_tubes=True`) so the route stays thin,
    sharp, and proportional whether zoomed out to 10 km or zoomed closely into a valley.
    """
    z_ref = _z_ref_of(analysis)
    span = _dem_span(analysis)
    lift = max(0.35, span * 0.0014)

    base_pts = path_chain.dense_xyz.copy()
    base_pts[:, 2] = _display_z(base_pts[:, 2], z_ref, z_exaggeration) + lift

    n_spline = max(420, len(base_pts))
    outer_spline = pv.Spline(base_pts, n_points=n_spline)

    actors: list[pv.Actor] = []
    # 1. Soft red outer glow halo (screen-space pixels -> never bloats on zoom)
    a_halo = plotter.add_mesh(
        outer_spline,
        color="#d91600",
        line_width=9.5,
        render_lines_as_tubes=True,
        lighting=False,
        opacity=0.34,
        pickable=False,
        reset_camera=False,
    )
    actors.append(a_halo)

    # 2. Vivid sleek red-orange border
    a_body = plotter.add_mesh(
        outer_spline,
        color="#ff2e00",
        line_width=5.8,
        render_lines_as_tubes=True,
        lighting=False,
        opacity=1.0,
        pickable=False,
        reset_camera=False,
    )
    a_body.mapper.SetResolveCoincidentTopologyToPolygonOffset()
    a_body.mapper.SetRelativeCoincidentTopologyLineOffsetParameters(-1.0, -4.0)
    actors.append(a_body)

    # 3. Thin bright glowing yellow center core on the exact same centerline (zero parallax gap at any zoom!)
    a_core = plotter.add_mesh(
        outer_spline,
        color="#fff23b",
        line_width=2.4,
        render_lines_as_tubes=False,
        lighting=False,
        opacity=1.0,
        pickable=False,
        reset_camera=False,
    )
    a_core.mapper.SetResolveCoincidentTopologyToPolygonOffset()
    a_core.mapper.SetRelativeCoincidentTopologyLineOffsetParameters(-8.0, -80.0)
    actors.append(a_core)
    return actors


def _make_map_pin_actors(
    plotter: pv.Plotter,
    x: float,
    y: float,
    z: float,
    label: str = "GOAL",
    scale: float = 1.15,
    fill_rgb: tuple[float, float, float] = (0.94, 0.14, 0.22),
) -> list:
    """Create a crisp Google-Maps-style teardrop drop-pin (📍) anchored to 3D world (x, y, z).

    The pointed tip touches the exact terrain point, always faces the camera, and stays
    zoom-invariant in screen pixels at every zoom level.
    """
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
    from vtkmodules.vtkRenderingCore import vtkActor2D, vtkCoordinate, vtkPolyDataMapper2D, vtkTextActor

    s = float(scale)
    cy, r = 23.0 * s, 10.5 * s
    angles = np.linspace(-np.radians(28), np.radians(208), 32)
    outline: list[tuple[float, float]] = [(0.0, 0.0)]

    p_end_r = (r * np.cos(angles[0]), cy + r * np.sin(angles[0]))
    for t in np.linspace(0.15, 0.85, 6):
        bx = (1 - t) ** 2 * 0.0 + 2 * (1 - t) * t * (r * 0.45) + t**2 * p_end_r[0]
        by = (1 - t) ** 2 * 0.0 + 2 * (1 - t) * t * (cy * 0.35) + t**2 * p_end_r[1]
        outline.append((bx, by))
    for a in angles:
        outline.append((r * np.cos(a), cy + r * np.sin(a)))
    p_start_l = (r * np.cos(angles[-1]), cy + r * np.sin(angles[-1]))
    for t in np.linspace(0.15, 0.85, 6):
        bx = (1 - t) ** 2 * p_start_l[0] + 2 * (1 - t) * t * (-r * 0.45) + t**2 * 0.0
        by = (1 - t) ** 2 * p_start_l[1] + 2 * (1 - t) * t * (cy * 0.35) + t**2 * 0.0
        outline.append((bx, by))

    def _poly_actor(pts_2d: list[tuple[float, float]], rgb: tuple[float, float, float], is_line: bool = False, lw: float = 1.6, opacity: float = 1.0, center_pt: tuple[float, float] = (0.0, cy)) -> vtkActor2D:
        pts = vtkPoints()
        for px, py in pts_2d:
            pts.InsertNextPoint(px, py, 0.0)
        cells = vtkCellArray()
        if is_line:
            cells.InsertNextCell(len(pts_2d) + 1)
            for i in range(len(pts_2d)):
                cells.InsertCellPoint(i)
            cells.InsertCellPoint(0)
        else:
            c_idx = pts.InsertNextPoint(center_pt[0], center_pt[1], 0.0)
            n = len(pts_2d)
            for i in range(n):
                cells.InsertNextCell(3)
                cells.InsertCellPoint(c_idx)
                cells.InsertCellPoint(i)
                cells.InsertCellPoint((i + 1) % n)
        pd = vtkPolyData()
        pd.SetPoints(pts)
        if is_line:
            pd.SetLines(cells)
        else:
            pd.SetPolys(cells)
        mapper = vtkPolyDataMapper2D()
        mapper.SetInputData(pd)
        act = vtkActor2D()
        act.SetMapper(mapper)
        act.GetPositionCoordinate().SetCoordinateSystemToWorld()
        act.GetPositionCoordinate().SetValue(x, y, z)
        act.GetProperty().SetColor(*rgb)
        act.GetProperty().SetOpacity(opacity)
        if is_line:
            act.GetProperty().SetLineWidth(lw)
        return act

    sh_ang = np.linspace(0.0, 2.0 * np.pi, 20, endpoint=False)
    sh_pts = [(5.5 * s * np.cos(a), 2.2 * s * np.sin(a)) for a in sh_ang]
    hole_ang = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    hole_pts = [(4.2 * s * np.cos(a), cy + 4.2 * s * np.sin(a)) for a in hole_ang]

    ren = plotter.renderer
    actors: list = [
        _poly_actor(sh_pts, (0.04, 0.06, 0.10), opacity=0.45, center_pt=(0.0, 0.0)),
        _poly_actor(outline, fill_rgb, opacity=1.0),
        _poly_actor(outline, (0.55, 0.04, 0.10), is_line=True, lw=1.6),
        _poly_actor(hole_pts, (1.0, 1.0, 1.0), opacity=1.0),
    ]

    if label:
        world_ref = vtkCoordinate()
        world_ref.SetCoordinateSystemToWorld()
        world_ref.SetValue(x, y, z)
        ta = vtkTextActor()
        ta.SetInput(f" {label} ")
        ta.GetPositionCoordinate().SetReferenceCoordinate(world_ref)
        ta.GetPositionCoordinate().SetCoordinateSystemToDisplay()
        ta.GetPositionCoordinate().SetValue(0.0, (cy + r + 8.0 * s))
        tp = ta.GetTextProperty()
        tp.SetFontFamilyToArial()
        tp.SetFontSize(11)
        tp.SetBold(1)
        tp.SetColor(1.0, 1.0, 1.0)
        tp.SetBackgroundColor(0.07, 0.09, 0.15)
        tp.SetBackgroundOpacity(0.84)
        tp.SetJustificationToCentered()
        tp.SetVerticalJustificationToBottom()
        actors.append(ta)

    for act in actors:
        ren.AddViewProp(act)
    return actors


def _add_pin_marker(
    plotter: pv.Plotter,
    analysis: TerrainAnalysis,
    x: float,
    y: float,
    z_raw: float,
    z_exaggeration: float,
    label: str,
    color: str,
    scale_mult: float = 1.0,
    top_down_2d: bool = False,
) -> list:
    """Place a sleek map drop-pin icon for GOAL, or a small glossy sphere + label for START/WPs."""
    z_ref = _z_ref_of(analysis)
    span = _dem_span(analysis)
    z_ground = float(_display_z(z_raw, z_ref, z_exaggeration))
    z_pos = z_ground + max(0.45, span * 0.0018)

    if label.upper() == "GOAL":
        return _make_map_pin_actors(
            plotter,
            x,
            y,
            z_pos,
            label=label,
            scale=1.12 * scale_mult,
            fill_rgb=(0.94, 0.14, 0.22),
        )

    lbl_lift = max(0.75, span * 0.0045)
    pt_cloud = pv.PolyData(np.asarray([[x, y, z_pos]], dtype=np.float64))
    pt_size = float(np.clip(round(14.0 * scale_mult), 10, 18))

    actors: list = []
    a_dot = plotter.add_mesh(
        pt_cloud,
        color=color,
        render_points_as_spheres=True,
        point_size=pt_size,
        specular=0.45,
        pickable=False,
        reset_camera=False,
    )
    a_dot.mapper.SetResolveCoincidentTopologyToPolygonOffset()
    a_dot.mapper.SetRelativeCoincidentTopologyPointOffsetParameter(-20.0)
    actors.append(a_dot)

    lbl_actor = plotter.add_point_labels(
        np.asarray([[x, y, z_pos + lbl_lift]]),
        [label],
        font_size=11 if not top_down_2d else 10,
        text_color="#ffffff",
        fill_shape=True,
        shape_color="#111827",
        shape_opacity=0.84,
        show_points=False,
        always_visible=True,
        reset_camera=False,
    )
    actors.append(lbl_actor)
    return actors


def _populate_3d_scene(
    plotter: pv.Plotter,
    analysis: TerrainAnalysis,
    path_chain: Optional[PathChain],
    z_exaggeration: float = 1.0,
    cmap_name: str = "terrain",
    rover_progress_idx: Optional[int] = None,
    show_rover: bool = False,
    show_obstacles: bool = False,
    show_waypoints: bool = False,
    show_labels: bool = True,
    top_down_2d: bool = False,
    camera_position: Optional[list] = None,
) -> dict:
    """Add terrain mesh, smooth glowing path, START/GOAL markers, and optional rover.

    Returns a dict of key actors (`terrain_actor`, `path_actors`, `rover_actor`, `rover_base`)
    so interactive modes can pick directly on `terrain_actor` and update routes without rebuilding the mesh.
    """
    grid = build_terrain_mesh(analysis, z_exaggeration=z_exaggeration)
    if np.any(grid.cell_data["valid_cell"] == 0):
        surf = grid.threshold(value=(1, 1), scalars="valid_cell", preference="cell").extract_surface()
    else:
        surf = grid.extract_surface()
    surf = surf.compute_normals(cell_normals=False, point_normals=True)
    cmap = _get_colormap(cmap_name)

    valid_vals = analysis.dem.elevation[np.isfinite(analysis.dem.elevation)]
    vmin = float(np.percentile(valid_vals, 2))
    vmax = float(np.percentile(valid_vals, 98))

    terrain_actor = plotter.add_mesh(
        surf,
        scalars="Elevation (m)",
        cmap=cmap,
        clim=(vmin, vmax),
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
        path_actors.extend(_add_glowing_path(plotter, analysis, path_chain, z_exaggeration=z_exaggeration))
        markers = path_chain.waypoints if show_waypoints else [path_chain.waypoints[0], path_chain.waypoints[-1]]
        for wp in markers:
            if wp.index == 0:
                color, scale_mult = "#00e676", 1.0
            elif wp.index == len(path_chain.waypoints) - 1:
                color, scale_mult = "#ff1744", 1.0
            else:
                color, scale_mult = "#ffd54f", 0.65

            if show_labels:
                path_actors.extend(
                    _add_pin_marker(
                        plotter, analysis, wp.x, wp.y, wp.z, z_exaggeration, wp.label, color=color, scale_mult=scale_mult, top_down_2d=top_down_2d
                    )
                )
            else:
                z_ref = _z_ref_of(analysis)
                span = _dem_span(analysis)
                z_pin_top = float(_display_z(wp.z, z_ref, z_exaggeration)) + max(2.4, span * 0.018)
                sphere = pv.Sphere(radius=max(1.65, span * 0.0105) * scale_mult, center=(wp.x, wp.y, z_pin_top))
                path_actors.append(plotter.add_mesh(sphere, color=color, smooth_shading=True, specular=0.5, pickable=False))

    rover_actor: Optional[pv.Actor] = None
    rover_base: Optional[pv.PolyData] = None
    if show_rover and path_chain is not None:
        idx = int(len(path_chain.dense_xyz) * 0.30) if rover_progress_idx is None else rover_progress_idx
        idx = int(np.clip(idx, 0, len(path_chain.dense_xyz) - 2))
        rover_base = build_rover_mesh(scale=max(1.0, _dem_span(analysis) * 0.007))
        T = rover_transform_matrix(
            analysis,
            path_chain.dense_xyz[idx, :2],
            path_chain.dense_xyz[idx + 1, :2],
            z_exaggeration=z_exaggeration,
        )
        rover_posed = rover_base.copy()
        rover_posed.transform(T, inplace=True)
        rover_actor = plotter.add_mesh(rover_posed, color="#e8eef5", metallic=0.35, roughness=0.35, pickable=False)

    # Camera framing centered on the actual valid terrain bounds
    b = surf.bounds
    cx = 0.5 * (b[0] + b[1])
    cy = 0.5 * (b[2] + b[3])
    cz = 0.5 * (b[4] + b[5])
    span = float(max(b[1] - b[0], b[3] - b[2]))

    if camera_position is not None and not top_down_2d:
        plotter.camera_position = camera_position
    elif top_down_2d:
        plotter.camera_position = [
            (cx, cy, cz + span * 1.85),
            (cx, cy, cz),
            (0.0, 1.0, 0.0),
        ]
        plotter.enable_parallel_projection()
    else:
        plotter.camera_position = [
            (cx - span * 0.96, cy - span * 1.18, cz + span * 0.78),
            (cx, cy - span * 0.07, cz),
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
    z_exaggeration: float = 1.0,
    cmap_name: str = "terrain",
    show_rover: bool = False,
    show_obstacles: bool = False,
    show_waypoints: bool = False,
    camera_position: Optional[list] = None,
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
        camera_position=camera_position,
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


def _matplotlib_map_pin_path() -> matplotlib.path.Path:
    """Build a Matplotlib marker Path shaped like a classic map drop-pin with tip at (0, 0)."""
    from matplotlib.path import Path as MplPath

    cy, r = 1.65, 0.78
    angles = np.linspace(-np.radians(28), np.radians(208), 28)
    pts = [(0.0, 0.0)]
    p_r = (r * np.cos(angles[0]), cy + r * np.sin(angles[0]))
    for t in np.linspace(0.2, 0.8, 5):
        pts.append((2 * (1 - t) * t * (r * 0.42) + t**2 * p_r[0], 2 * (1 - t) * t * (cy * 0.35) + t**2 * p_r[1]))
    for a in angles:
        pts.append((r * np.cos(a), cy + r * np.sin(a)))
    p_l = (r * np.cos(angles[-1]), cy + r * np.sin(angles[-1]))
    for t in np.linspace(0.2, 0.8, 5):
        pts.append(((1 - t) ** 2 * p_l[0] + 2 * (1 - t) * t * (-r * 0.42), (1 - t) ** 2 * p_l[1] + 2 * (1 - t) * t * (cy * 0.35)))
    pts.append((0.0, 0.0))
    return MplPath(np.asarray(pts, dtype=np.float64))


def _draw_2d_goal_pin(ax: plt.Axes, x: float, y: float, size: float = 280.0, label: str = "GOAL", fontsize: float = 9.5) -> None:
    """Draw a Google-Maps-style red teardrop drop-pin with white inner dot on a 2D Matplotlib axes."""
    pin_marker = _matplotlib_map_pin_path()
    # Shift teardrop upward so the pointed tip touches (x, y) cleanly without clipping near top edge
    tip_shift_pt = 6.5 if size >= 240 else 5.2
    head_shift_pt = 8.8 if size >= 240 else 7.0
    pin_trans = ax.transData + matplotlib.transforms.ScaledTranslation(0, tip_shift_pt / 72.0, ax.figure.dpi_scale_trans)
    dot_trans = ax.transData + matplotlib.transforms.ScaledTranslation(0, head_shift_pt / 72.0, ax.figure.dpi_scale_trans)

    ax.scatter([x], [y], s=size, marker=pin_marker, facecolor="#f02438", edgecolor="#6e0a14", linewidth=1.3, zorder=7, clip_on=False, transform=pin_trans)
    ax.scatter([x], [y], s=size * 0.085, marker="o", facecolor="#ffffff", edgecolor="none", zorder=8, clip_on=False, transform=dot_trans)

    ymin, ymax = ax.get_ylim()
    near_top = (ymax > ymin) and ((y - ymin) / (ymax - ymin) > 0.86)
    lbl_offset = (10, -4) if near_top else (0, 20 if size >= 240 else 17)
    lbl_ha = "left" if near_top else "center"
    txt = ax.annotate(
        label,
        (x, y),
        xytext=lbl_offset,
        textcoords="offset points",
        ha=lbl_ha,
        color="#ffffff",
        fontsize=fontsize,
        fontweight="bold",
        zorder=9,
    )
    txt.set_path_effects([pe.withStroke(linewidth=2.6, foreground="#0d1117")])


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
    valid = np.isfinite(dem.elevation)
    valid_vals = dem.elevation[valid]
    vmin, vmax = float(np.percentile(valid_vals, 2)), float(np.percentile(valid_vals, 98))
    filled = np.where(valid, dem.elevation, vmin)
    rgb = ls.shade(filled, cmap=cmap, vmin=vmin, vmax=vmax, vert_exag=2.0, blend_mode="soft")
    rgb[~valid, :3] = [0.05, 0.07, 0.11]
    ax.imshow(rgb, origin="lower", extent=extent, aspect="equal")

    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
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
        if wp.index == len(path_chain.waypoints) - 1:
            _draw_2d_goal_pin(ax, wp.x, wp.y, size=320.0, label=wp.label, fontsize=9.5)
            continue
        if wp.index == 0:
            fc, ec, size, offset = "#00e676", "#052e16", 130, (-18, 10)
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
    valid = np.isfinite(dem.elevation)
    valid_vals = dem.elevation[valid]
    vmin, vmax = float(np.percentile(valid_vals, 2)), float(np.percentile(valid_vals, 98))
    filled = np.where(valid, dem.elevation, vmin)
    rgb = ls.shade(filled, cmap=cmap, vmin=vmin, vmax=vmax, vert_exag=2.0, blend_mode="soft")
    rgb[~valid, :3] = [0.05, 0.07, 0.11]
    ax_2d.imshow(rgb, origin="lower", extent=extent, aspect="equal")

    px, py = path_chain.dense_xyz[:, 0], path_chain.dense_xyz[:, 1]
    ax_2d.plot(px, py, color="#c81400", linewidth=7.0, alpha=0.40, solid_capstyle="round")
    ax_2d.plot(px, py, color="#ff3b00", linewidth=4.6, alpha=0.90, solid_capstyle="round")
    ax_2d.plot(px, py, color="#ffef3b", linewidth=1.9, alpha=1.00, solid_capstyle="round")

    for wp in (path_chain.waypoints[0], path_chain.waypoints[-1]):
        if wp.index == len(path_chain.waypoints) - 1:
            _draw_2d_goal_pin(ax_2d, wp.x, wp.y, size=240.0, label=wp.label, fontsize=8.5)
            continue
        ax_2d.scatter([wp.x], [wp.y], s=95, facecolor="#00e676", edgecolor="#090d16", linewidth=1.5, zorder=6)
        t = ax_2d.annotate(wp.label, (wp.x, wp.y), xytext=(-18, 8), textcoords="offset points", color="#ffffff", fontsize=8.5, fontweight="bold", zorder=7)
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
    z_exaggeration: float = 1.0,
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


def _make_2d_rect_actor(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    fill_rgb: tuple[float, float, float],
    opacity: float = 0.88,
    border_rgb: Optional[tuple[float, float, float]] = None,
) -> list:
    """Create crisp normalized-viewport [0..1] 2D panel (+ optional border) actors."""
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
    from vtkmodules.vtkRenderingCore import vtkActor2D, vtkCoordinate, vtkPolyDataMapper2D

    coord = vtkCoordinate()
    coord.SetCoordinateSystemToNormalizedViewport()

    pts = vtkPoints()
    pts.InsertNextPoint(x0, y0, 0.0)
    pts.InsertNextPoint(x1, y0, 0.0)
    pts.InsertNextPoint(x1, y1, 0.0)
    pts.InsertNextPoint(x0, y1, 0.0)

    quad = vtkCellArray()
    quad.InsertNextCell(4)
    for i in range(4):
        quad.InsertCellPoint(i)

    pd = vtkPolyData()
    pd.SetPoints(pts)
    pd.SetPolys(quad)

    mapper = vtkPolyDataMapper2D()
    mapper.SetInputData(pd)
    mapper.SetTransformCoordinate(coord)

    fill_actor = vtkActor2D()
    fill_actor.SetMapper(mapper)
    fill_actor.GetProperty().SetColor(*fill_rgb)
    fill_actor.GetProperty().SetOpacity(opacity)
    actors = [fill_actor]

    if border_rgb is not None:
        lines = vtkCellArray()
        lines.InsertNextCell(5)
        for i in (0, 1, 2, 3, 0):
            lines.InsertCellPoint(i)
        bpd = vtkPolyData()
        bpd.SetPoints(pts)
        bpd.SetLines(lines)
        bmapper = vtkPolyDataMapper2D()
        bmapper.SetInputData(bpd)
        bmapper.SetTransformCoordinate(coord)
        bactor = vtkActor2D()
        bactor.SetMapper(bmapper)
        bactor.GetProperty().SetColor(*border_rgb)
        bactor.GetProperty().SetLineWidth(1.5)
        actors.append(bactor)

    return actors


def _make_2d_dot_actor(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    rgb: tuple[float, float, float],
    segments: int = 18,
) -> object:
    """Create a small crisp filled circle in normalized viewport [0..1] coordinates."""
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
    from vtkmodules.vtkRenderingCore import vtkActor2D, vtkCoordinate, vtkPolyDataMapper2D

    coord = vtkCoordinate()
    coord.SetCoordinateSystemToNormalizedViewport()

    pts = vtkPoints()
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    for a in angles:
        pts.InsertNextPoint(cx + rx * np.cos(a), cy + ry * np.sin(a), 0.0)

    poly = vtkCellArray()
    poly.InsertNextCell(segments)
    for i in range(segments):
        poly.InsertCellPoint(i)

    pd = vtkPolyData()
    pd.SetPoints(pts)
    pd.SetPolys(poly)

    mapper = vtkPolyDataMapper2D()
    mapper.SetInputData(pd)
    mapper.SetTransformCoordinate(coord)

    actor = vtkActor2D()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*rgb)
    actor.GetProperty().SetOpacity(1.0)
    return actor


def _make_2d_text_actor(
    text: str,
    x: float,
    y: float,
    font_size: int = 13,
    rgb: tuple[float, float, float] = (0.95, 0.97, 0.99),
    bold: bool = False,
) -> object:
    """Create a 2D text actor anchored at normalized viewport (x, y)."""
    from vtkmodules.vtkRenderingCore import vtkTextActor

    ta = vtkTextActor()
    ta.SetInput(text)
    ta.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
    ta.GetPositionCoordinate().SetValue(x, y)
    tp = ta.GetTextProperty()
    tp.SetFontFamilyToArial()
    tp.SetFontSize(font_size)
    tp.SetBold(1 if bold else 0)
    tp.SetColor(*rgb)
    tp.SetVerticalJustificationToCentered()
    return ta


def _build_corner_menu_actors(
    plotter: pv.Plotter,
    expanded: bool,
    active_mode: str,
    has_add_dem: bool = True,
) -> tuple[list, tuple[float, float, float, float], list[tuple[str, tuple[float, float, float, float]]]]:
    """Build the top-right 3-dot corner menu (collapsed by default, expands on click).

    Returns (actors, toggle_box, menu_item_boxes) in normalized viewport [0..1] coordinates.
    """
    ren = plotter.renderer
    actors: list = []

    # 3-dot button in top-right corner
    bx0, by0, bx1, by1 = 0.946, 0.932, 0.988, 0.984
    btn_fill = (0.12, 0.20, 0.34) if expanded else (0.07, 0.11, 0.18)
    btn_border = (0.22, 0.74, 0.97) if expanded else (0.35, 0.45, 0.58)
    for a in _make_2d_rect_actor(bx0, by0, bx1, by1, fill_rgb=btn_fill, opacity=0.92, border_rgb=btn_border):
        ren.AddViewProp(a)
        actors.append(a)

    # 3 crisp horizontal dots centered inside the corner button
    cx_mid = 0.5 * (bx0 + bx1)
    cy_mid = 0.5 * (by0 + by1)
    for dx in (-0.010, 0.0, 0.010):
        dot = _make_2d_dot_actor(cx_mid + dx, cy_mid, rx=0.0028, ry=0.0046, rgb=(0.95, 0.97, 1.0))
        ren.AddViewProp(dot)
        actors.append(dot)

    item_boxes: list[tuple[str, tuple[float, float, float, float]]] = []
    if expanded:
        items: list[tuple[str, str, tuple[float, float, float], bool]] = [
            ("pin", "Drop Pins: 1st Start -> 2nd End (P)", (0.00, 0.90, 0.46), active_mode == "pin"),
            ("drag", "Freehand Drag-Draw (D)", (1.00, 0.35, 0.05), active_mode == "drag"),
            ("hover", "Hover-Draw Route (H)", (1.00, 0.80, 0.22), active_mode == "hover"),
            ("orbit", "Orbit / Rotate View (V)", (0.65, 0.55, 0.98), active_mode == "orbit"),
        ]
        if has_add_dem:
            items.append(("add_dem", "+ Add Your Own DEM (O)", (0.22, 0.74, 0.97), False))
        items.append(("save", "Save Route Outputs (S)", (0.78, 0.84, 0.92), False))
        items.append(("clear", "Clear Route & Pins (C)", (0.97, 0.35, 0.38), False))

        mx0, mx1 = 0.745, 0.988
        row_h = 0.048
        pad = 0.008
        top_y = by0 - 0.010
        bot_y = top_y - len(items) * row_h - 2 * pad

        # Dropdown panel background
        for a in _make_2d_rect_actor(mx0, bot_y, mx1, top_y, fill_rgb=(0.06, 0.09, 0.16), opacity=0.94, border_rgb=(0.24, 0.34, 0.48)):
            ren.AddViewProp(a)
            actors.append(a)

        for i, (action_id, label, dot_rgb, is_active) in enumerate(items):
            ry1 = top_y - pad - i * row_h
            ry0 = ry1 - row_h
            item_boxes.append((action_id, (mx0, ry0, mx1, ry1)))

            if is_active:
                for a in _make_2d_rect_actor(mx0 + 0.005, ry0 + 0.004, mx1 - 0.005, ry1 - 0.004, fill_rgb=(0.14, 0.24, 0.38), opacity=0.92, border_rgb=dot_rgb):
                    ren.AddViewProp(a)
                    actors.append(a)

            cy = 0.5 * (ry0 + ry1)
            dot = _make_2d_dot_actor(mx0 + 0.016, cy, rx=0.0038, ry=0.0062, rgb=dot_rgb)
            ren.AddViewProp(dot)
            actors.append(dot)

            txt_rgb = (1.0, 1.0, 1.0) if is_active else (0.88, 0.92, 0.97)
            ta = _make_2d_text_actor(label, x=mx0 + 0.028, y=cy, font_size=13, rgb=txt_rgb, bold=is_active)
            ren.AddViewProp(ta)
            actors.append(ta)

    return actors, (bx0, by0, bx1, by1), item_boxes


def launch_interactive_pyvista(
    analysis: TerrainAnalysis,
    path_chain: PathChain,
    z_exaggeration: float = 1.0,
    cmap_name: str = "terrain",
    show_rover: bool = True,
    show_obstacles: bool = False,
    show_waypoints: bool = False,
    initial_mode: str = "pin",
    camera_position: Optional[list] = None,
    on_add_dem: Optional[Callable[[], Optional[tuple[TerrainAnalysis, PathChain]]]] = None,
    on_plan_pins: Optional[Callable[[TerrainAnalysis, tuple[int, int], tuple[int, int]], PathChain]] = None,
    on_finish_draw: Optional[Callable[[TerrainAnalysis, np.ndarray], PathChain]] = None,
    on_save_outputs: Optional[Callable[[TerrainAnalysis, PathChain], None]] = None,
    _show: bool = True,
) -> Optional[dict]:
    """Open an interactive PyVista 3D terrain window with a collapsible top-right 3-dot menu.

    Uses `vtkInteractorStyleUser` so touchpad clicks and drags NEVER conflict with VTK's
    built-in TrackballCamera grab:
      - Drop Pins (P): 1st click = START pin, 2nd click = GOAL pin -> auto-generates smooth A* path
      - Drag-Draw (D): Hold & drag across terrain to trace, release anywhere to stop & build route
      - Hover-Draw (H): 1st click = start tracing, move/hover to draw, 2nd click = stop & build route
      - Orbit/View (V): Left-drag rotates freely (Right-drag or Shift+Left-drag rotates in ALL modes!)
      - Middle-drag / Ctrl+Left-drag: Pan  |  Scroll wheel: Zoom
    """
    from vtkmodules.vtkInteractionStyle import vtkInteractorStyleUser
    from vtkmodules.vtkRenderingCore import vtkCellPicker

    plotter = pv.Plotter(
        off_screen=not _show,
        window_size=(1440, 900),
        title="PyVista — DEM 3D Terrain & Route Studio",
    )
    plotter.set_background("#0c1424", top="#1b2b44")

    picker = vtkCellPicker()
    picker.SetTolerance(0.008)
    picker.PickFromListOn()

    state: dict = {
        "analysis": analysis,
        "path_chain": path_chain,
        "mode": initial_mode if initial_mode in {"pin", "drag", "hover", "orbit"} else "pin",
        "menu_open": False,
        "menu_actors": [],
        "menu_toggle_box": (0.946, 0.932, 0.988, 0.984),
        "menu_item_boxes": [],
        "terrain_actor": None,
        "path_actors": [],
        "pin_actors": [],
        "preview_actor": None,
        "rover_3d": None,
        "rover_base": None,
        "hud_title": None,
        "hud_sub": None,
        "pending_start_rc": None,
        "is_dragging": False,
        "is_hovering": False,
        "cam_rotating": False,
        "cam_panning": False,
        "last_mouse_xy": None,
        "stroke_xy": [],
    }

    def _mode_title() -> str:
        m = state["mode"]
        if m == "pin":
            return "Drop Pins Mode (P)  |  1st Click: START  ->  2nd Click: END (Auto Path)  |  Right/Shift-drag: Rotate"
        if m == "drag":
            return "Drag-Draw Mode (D)  |  Left-Drag: Draw Route (Release to Stop)  |  Right/Shift-drag: Rotate  |  Scroll: Zoom"
        if m == "hover":
            return "Hover-Draw Mode (H)  |  1st Click: Start  ->  Move Cursor to Draw  ->  2nd Click: Stop"
        return "Orbit View Mode (V)  |  Left-Drag: Rotate  |  Ctrl/Middle-Drag: Pan  |  Scroll: Zoom"

    def _default_sub() -> str:
        cur_analysis: TerrainAnalysis = state["analysis"]
        cur_chain: Optional[PathChain] = state["path_chain"]
        if cur_chain is None:
            return f"DEM: {cur_analysis.dem.name}  |  No active route"
        warn = "  [STEEP!]" if cur_chain.max_path_slope_deg > cur_analysis.max_slope_deg else ""
        return (
            f"DEM: {cur_analysis.dem.name}  |  Length: {cur_chain.total_distance_m:.1f} m  |  "
            f"Max Slope: {cur_chain.max_path_slope_deg:.1f} deg{warn}"
        )

    def _set_status(msg: str) -> None:
        if state["hud_sub"] is not None:
            state["hud_sub"].SetInput(msg)

    def _refresh_hud() -> None:
        if state["hud_title"] is not None:
            state["hud_title"].SetInput(_mode_title())
        if state["hud_sub"] is not None:
            state["hud_sub"].SetInput(_default_sub())

    def _rebuild_menu() -> None:
        for a in state["menu_actors"]:
            try:
                plotter.renderer.RemoveViewProp(a)
            except Exception:
                pass
        actors, toggle_box, item_boxes = _build_corner_menu_actors(
            plotter,
            expanded=state["menu_open"],
            active_mode=state["mode"],
            has_add_dem=on_add_dem is not None,
        )
        state["menu_actors"] = actors
        state["menu_toggle_box"] = toggle_box
        state["menu_item_boxes"] = item_boxes

    def _remove_actors(key: str) -> None:
        for act in state[key]:
            try:
                plotter.remove_actor(act, render=False)
            except Exception:
                pass
            try:
                plotter.renderer.RemoveViewProp(act)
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
            state["path_actors"].extend(
                _add_glowing_path(plotter, cur_analysis, new_chain, z_exaggeration=z_exaggeration)
            )
            markers = new_chain.waypoints if show_waypoints else [new_chain.waypoints[0], new_chain.waypoints[-1]]
            for wp in markers:
                color = "#00e676" if wp.index == 0 else ("#ff1744" if wp.index == len(new_chain.waypoints) - 1 else "#ffd54f")
                scale_mult = 1.0 if wp.index in (0, len(new_chain.waypoints) - 1) else 0.65
                state["path_actors"].extend(
                    _add_pin_marker(plotter, cur_analysis, wp.x, wp.y, wp.z, z_exaggeration, wp.label, color=color, scale_mult=scale_mult)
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
        z_ref = _z_ref_of(cur_analysis)
        lift = max(0.75, _dem_span(cur_analysis) * 0.005)
        zs = _display_z(sample_elevation(cur_analysis.dem, arr[:, 0], arr[:, 1]), z_ref, z_exaggeration) + lift
        pts3d = np.column_stack([arr[:, 0], arr[:, 1], zs])
        poly = pv.lines_from_points(pts3d)
        if state["preview_actor"] is None:
            state["preview_actor"] = plotter.add_mesh(
                poly,
                color="#ffef3b",
                line_width=4.0,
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
            _set_status("Click directly on the colored 3D terrain surface to drop a pin.")
            plotter.render()
            return
        px, py, _ = picked
        cur_analysis: TerrainAnalysis = state["analysis"]
        cs = cur_analysis.dem.cell_size
        col = int(np.clip(round(px / cs), 0, cur_analysis.dem.nx - 1))
        row = int(np.clip(round(py / cs), 0, cur_analysis.dem.ny - 1))
        z_raw = float(cur_analysis.dem.elevation[row, col])
        if not np.isfinite(z_raw):
            _set_status("Clicked a NoData area — click on the colored terrain surface.")
            plotter.render()
            return

        if state["pending_start_rc"] is None:
            # 1st click: clear old route & drop green START pin
            _remove_actors("path_actors")
            _remove_actors("pin_actors")
            _clear_preview()
            state["path_chain"] = None
            state["pending_start_rc"] = (row, col)
            state["pin_actors"].extend(
                _add_pin_marker(plotter, cur_analysis, col * cs, row * cs, z_raw, z_exaggeration, "START", color="#00e676", scale_mult=1.05)
            )
            _set_status(f"START pin dropped at ({col * cs:.0f}m, {row * cs:.0f}m) — now click 2nd point (GOAL) on terrain!")
            plotter.render()
        else:
            # 2nd click: drop red GOAL pin and immediately auto-generate A* route!
            start_rc = state["pending_start_rc"]
            goal_rc = (row, col)
            if abs(goal_rc[0] - start_rc[0]) + abs(goal_rc[1] - start_rc[1]) < 2:
                _set_status("GOAL is too close to START — click a farther point on the terrain.")
                plotter.render()
                return
            state["pending_start_rc"] = None
            state["pin_actors"].extend(
                _add_pin_marker(plotter, cur_analysis, col * cs, row * cs, z_raw, z_exaggeration, "GOAL", color="#ff1744", scale_mult=1.05)
            )
            _set_status("Planning smooth A* route from START to GOAL ...")
            plotter.render()
            try:
                if on_plan_pins is not None:
                    new_chain = on_plan_pins(cur_analysis, start_rc, goal_rc)
                else:
                    from path_planner import astar_plan, build_path_chain

                    gp = astar_plan(cur_analysis, start_rc=start_rc, goal_rc=goal_rc)
                    new_chain = build_path_chain(cur_analysis, gp)
                _draw_active_route(new_chain)
                warn = (
                    f"  [Steep terrain: {new_chain.max_path_slope_deg:.1f} deg]"
                    if new_chain.max_path_slope_deg > cur_analysis.max_slope_deg
                    else ""
                )
                _set_status(
                    f"Route generated: {new_chain.total_distance_m:.1f} m  |  "
                    f"Max slope: {new_chain.max_path_slope_deg:.1f} deg{warn}  |  Click again for new START  |  'S' to save"
                )
                plotter.render()
            except Exception as exc:
                _remove_actors("pin_actors")
                _set_status(f"Could not generate route: {exc}")
                plotter.render()

    def _finalize_stroke() -> None:
        pts_xy = list(state["stroke_xy"])
        state["stroke_xy"] = []
        state["is_dragging"] = False
        state["is_hovering"] = False
        _clear_preview()
        if len(pts_xy) < 2:
            _remove_actors("pin_actors")
            _set_status("Stroke too short — drag/move farther across the terrain.")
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
            _remove_actors("pin_actors")
            _set_status(f"Could not build drawn route: {exc}")
            plotter.render()

    def _append_stroke_point(screen_x: int, screen_y: int) -> None:
        picked = _pick_terrain_xy(screen_x, screen_y)
        if picked is None:
            return
        px, py, _ = picked
        cs = state["analysis"].dem.cell_size
        min_step = max(1.0, cs * 0.9)
        if not state["stroke_xy"]:
            z_raw = float(sample_elevation(state["analysis"].dem, np.array([px]), np.array([py]))[0])
            if not np.isfinite(z_raw):
                return
            _remove_actors("path_actors")
            _remove_actors("pin_actors")
            state["path_chain"] = None
            state["stroke_xy"].append((px, py))
            state["pin_actors"].extend(
                _add_pin_marker(plotter, state["analysis"], px, py, z_raw, z_exaggeration, "START", color="#00e676", scale_mult=0.95)
            )
            plotter.render()
        else:
            lx, ly = state["stroke_xy"][-1]
            if float(np.hypot(px - lx, py - ly)) >= min_step:
                z_raw = float(sample_elevation(state["analysis"].dem, np.array([px]), np.array([py]))[0])
                if np.isfinite(z_raw):
                    state["stroke_xy"].append((px, py))
                    _update_preview_stroke()

    def render_scene() -> None:
        plotter.clear_actors()
        state["path_actors"] = []
        state["pin_actors"] = []
        state["menu_actors"] = []
        state["preview_actor"] = None
        state["pending_start_rc"] = None
        state["is_dragging"] = False
        state["is_hovering"] = False
        state["cam_rotating"] = False
        state["cam_panning"] = False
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
            camera_position=camera_position if cur_analysis is analysis else None,
        )
        state["terrain_actor"] = scene["terrain_actor"]
        state["path_actors"] = scene["path_actors"]
        state["rover_3d"] = scene["rover_actor"]
        state["rover_base"] = scene["rover_base"]

        picker.InitializePickList()
        picker.AddPickList(state["terrain_actor"])

        hud_t = _make_2d_text_actor(_mode_title(), x=0.015, y=0.968, font_size=15, rgb=(0.97, 0.98, 1.0), bold=True)
        hud_s = _make_2d_text_actor(_default_sub(), x=0.015, y=0.936, font_size=13, rgb=(0.58, 0.78, 0.99), bold=False)
        plotter.renderer.AddViewProp(hud_t)
        plotter.renderer.AddViewProp(hud_s)
        state["hud_title"] = hud_t
        state["hud_sub"] = hud_s

        plotter.add_axes(color="#e2e8f0")
        _rebuild_menu()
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
        state["menu_open"] = False
        state["pending_start_rc"] = None
        state["is_dragging"] = False
        state["is_hovering"] = False
        state["cam_rotating"] = False
        state["cam_panning"] = False
        state["stroke_xy"] = []
        _clear_preview()
        _remove_actors("pin_actors")
        _rebuild_menu()
        _refresh_hud()
        plotter.render()

    def handle_clear() -> None:
        state["menu_open"] = False
        state["pending_start_rc"] = None
        state["is_dragging"] = False
        state["is_hovering"] = False
        state["stroke_xy"] = []
        _rebuild_menu()
        _draw_active_route(None)
        _set_status("Cleared route & pins.")
        plotter.render()

    def handle_save() -> None:
        state["menu_open"] = False
        _rebuild_menu()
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

    def handle_add_dem() -> None:
        state["menu_open"] = False
        _rebuild_menu()
        plotter.render()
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

    def _hit_box(nx: float, ny: float, box: tuple[float, float, float, float]) -> bool:
        return box[0] <= nx <= box[2] and box[1] <= ny <= box[3]

    def _handle_menu_click(screen_x: int, screen_y: int) -> bool:
        w, h = plotter.renderer.GetSize()
        if w <= 0 or h <= 0:
            return False
        nx = screen_x / float(w)
        ny = screen_y / float(h)

        if _hit_box(nx, ny, state["menu_toggle_box"]):
            state["menu_open"] = not state["menu_open"]
            _rebuild_menu()
            plotter.render()
            return True

        if state["menu_open"]:
            for action_id, box in state["menu_item_boxes"]:
                if _hit_box(nx, ny, box):
                    if action_id in {"pin", "drag", "hover", "orbit"}:
                        set_mode(action_id)
                    elif action_id == "add_dem":
                        handle_add_dem()
                    elif action_id == "save":
                        handle_save()
                    elif action_id == "clear":
                        handle_clear()
                    return True
            state["menu_open"] = False
            _rebuild_menu()
            plotter.render()
            return True

        return False

    def _rotate_camera(dx: float, dy: float) -> None:
        cam = plotter.camera
        cam.Azimuth(-dx * 0.35)
        cam.Elevation(dy * 0.35)
        cam.OrthogonalizeViewUp()
        plotter.renderer.ResetCameraClippingRange()
        plotter.render()

    def _pan_camera(dx: float, dy: float) -> None:
        cam = plotter.camera
        _, height = plotter.renderer.GetSize()
        distance = cam.GetDistance()
        view_h = 2.0 * distance * np.tan(np.radians(cam.GetViewAngle() / 2.0))
        scale = view_h / max(height, 1)
        direction = np.asarray(cam.GetDirectionOfProjection(), dtype=np.float64)
        up = np.asarray(cam.GetViewUp(), dtype=np.float64)
        right = np.cross(direction, up)
        right /= max(float(np.linalg.norm(right)), 1e-12)
        shift = (-dx * right + dy * up) * scale
        cam.SetPosition(np.asarray(cam.GetPosition()) + shift)
        cam.SetFocalPoint(np.asarray(cam.GetFocalPoint()) + shift)
        plotter.renderer.ResetCameraClippingRange()
        plotter.render()

    render_scene()

    # Pure user interactor style: zero built-in left-drag conflicts, 100% deterministic press/move/release!
    style = vtkInteractorStyleUser()
    style.SetDefaultRenderer(plotter.renderer)
    iren = plotter.iren.interactor
    iren.SetInteractorStyle(style)

    def on_left_down(_caller, _event) -> None:
        x, y = iren.GetEventPosition()
        shift = bool(iren.GetShiftKey())
        ctrl = bool(iren.GetControlKey())
        state["last_mouse_xy"] = (x, y)

        # 1. Top-right 3-dot corner menu always takes priority
        if _handle_menu_click(x, y):
            return

        # 2. Modifier camera controls (work in every mode on MacBook trackpads)
        if ctrl:
            state["cam_panning"] = True
            return
        if shift or state["mode"] == "orbit":
            state["cam_rotating"] = True
            return

        mode = state["mode"]
        if mode == "pin":
            # Immediate 1st-click START, 2nd-click GOAL -> auto-generates path (touchpad friendly!)
            _handle_pin_click(x, y)
        elif mode == "drag":
            # If a drag was somehow still open, finalize it cleanly first; otherwise start fresh stroke
            if state["is_dragging"]:
                _finalize_stroke()
                return
            picked = _pick_terrain_xy(x, y)
            if picked is not None:
                state["is_dragging"] = True
                state["stroke_xy"] = []
                _append_stroke_point(x, y)
                _set_status("Drawing route ... drag across terrain and release to stop.")
            else:
                _set_status("Press directly on the colored terrain to start drawing.")
                plotter.render()
        elif mode == "hover":
            if state["is_hovering"]:
                # 2nd click stops hover-drawing and builds final glowing route
                _finalize_stroke()
            else:
                picked = _pick_terrain_xy(x, y)
                if picked is not None:
                    state["is_hovering"] = True
                    state["stroke_xy"] = []
                    _append_stroke_point(x, y)
                    _set_status("Hover-drawing active — move cursor over terrain, click again to stop.")
                    plotter.render()
                else:
                    _set_status("Click directly on the colored terrain to start hover-drawing.")
                    plotter.render()

    def on_mouse_move(_caller, _event) -> None:
        x, y = iren.GetEventPosition()
        last = state["last_mouse_xy"]

        if state["is_dragging"] or state["is_hovering"]:
            _append_stroke_point(x, y)
        elif state["cam_rotating"] and last is not None:
            _rotate_camera(x - last[0], y - last[1])
        elif state["cam_panning"] and last is not None:
            _pan_camera(x - last[0], y - last[1])

        state["last_mouse_xy"] = (x, y)

    def on_left_up(_caller, _event) -> None:
        x, y = iren.GetEventPosition()
        state["cam_rotating"] = False
        state["cam_panning"] = False
        state["last_mouse_xy"] = None

        # ALWAYS stop drag-draw on mouse release — even if cursor moved off terrain!
        if state["is_dragging"]:
            _append_stroke_point(x, y)
            _finalize_stroke()

    def on_right_down(_caller, _event) -> None:
        state["cam_rotating"] = True
        state["last_mouse_xy"] = iren.GetEventPosition()

    def on_right_up(_caller, _event) -> None:
        state["cam_rotating"] = False
        state["last_mouse_xy"] = None

    def on_middle_down(_caller, _event) -> None:
        state["cam_panning"] = True
        state["last_mouse_xy"] = iren.GetEventPosition()

    def on_middle_up(_caller, _event) -> None:
        state["cam_panning"] = False
        state["last_mouse_xy"] = None

    def on_wheel_forward(_caller, _event) -> None:
        plotter.camera.Zoom(1.15)
        plotter.renderer.ResetCameraClippingRange()
        plotter.render()

    def on_wheel_backward(_caller, _event) -> None:
        plotter.camera.Zoom(1.0 / 1.15)
        plotter.renderer.ResetCameraClippingRange()
        plotter.render()

    iren.AddObserver("LeftButtonPressEvent", on_left_down, 1.0)
    iren.AddObserver("LeftButtonReleaseEvent", on_left_up, 1.0)
    iren.AddObserver("MouseMoveEvent", on_mouse_move, 1.0)
    iren.AddObserver("RightButtonPressEvent", on_right_down, 1.0)
    iren.AddObserver("RightButtonReleaseEvent", on_right_up, 1.0)
    iren.AddObserver("MiddleButtonPressEvent", on_middle_down, 1.0)
    iren.AddObserver("MiddleButtonReleaseEvent", on_middle_up, 1.0)
    iren.AddObserver("MouseWheelForwardEvent", on_wheel_forward, 1.0)
    iren.AddObserver("MouseWheelBackwardEvent", on_wheel_backward, 1.0)

    # Keyboard shortcuts
    plotter.add_key_event("p", lambda: set_mode("pin"))
    plotter.add_key_event("d", lambda: set_mode("drag"))
    plotter.add_key_event("h", lambda: set_mode("hover"))
    plotter.add_key_event("v", lambda: set_mode("orbit"))
    plotter.add_key_event("c", handle_clear)
    plotter.add_key_event("s", handle_save)
    plotter.add_key_event("Escape", lambda: _finalize_stroke() if (state["is_dragging"] or state["is_hovering"]) else set_mode(state["mode"]))
    if on_add_dem is not None:
        plotter.add_key_event("o", handle_add_dem)

    if show_rover:
        plotter.add_slider_widget(
            callback=update_rover,
            rng=[0.0, 1.0],
            value=0.0,
            title="Rover Progress",
            pointa=(0.04, 0.16),
            pointb=(0.24, 0.16),
            style="modern",
            color="#ffca3a",
        )
        update_rover(0.0)

    if not _show:
        return {
            "plotter": plotter,
            "iren": iren,
            "state": state,
            "set_mode": set_mode,
            "on_left_down": on_left_down,
            "on_mouse_move": on_mouse_move,
            "on_left_up": on_left_up,
        }

    plotter.show()
    return None
