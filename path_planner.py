"""A* traversability path planner and ordered Path Chain waypoint generator."""

from __future__ import annotations

import csv
import heapq
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from terrain_analysis import TerrainAnalysis, sample_elevation


@dataclass
class Waypoint:
    """Single node in the ordered Path Chain (WP 0 -> WP 1 -> ... -> GOAL)."""

    index: int
    label: str
    row: int
    col: int
    x: float
    y: float
    z: float
    slope_deg: float
    cumulative_dist_m: float
    segment_dist_m: float
    heading_deg: float


@dataclass
class PathChain:
    """Complete planned route, ordered waypoints, and terrain-draped 3D curve."""

    grid_cells: np.ndarray        # (M, 2) int array of (row, col)
    waypoints: list[Waypoint]     # ordered Path Chain nodes
    dense_xyz: np.ndarray         # (N, 3) float64 terrain-draped polyline (x, y, z)
    dense_dist: np.ndarray        # (N,) cumulative 3D distance in meters
    dense_slope_deg: np.ndarray   # (N,) terrain slope along dense path
    total_distance_m: float
    elevation_gain_m: float
    elevation_loss_m: float
    max_path_slope_deg: float
    mean_path_slope_deg: float


def _nearest_traversable(mask: np.ndarray, rc: tuple[int, int]) -> tuple[int, int]:
    """If rc is blocked (mask[r, c] == True), snap to the nearest traversable cell."""
    ny, nx = mask.shape
    r0 = int(np.clip(rc[0], 0, ny - 1))
    c0 = int(np.clip(rc[1], 0, nx - 1))
    if not mask[r0, c0]:
        return (r0, c0)

    free_r, free_c = np.where(~mask)
    if len(free_r) == 0:
        raise RuntimeError("No traversable terrain cells found! Increase max_slope_deg.")
    d2 = (free_r - r0) ** 2 + (free_c - c0) ** 2
    idx = int(np.argmin(d2))
    return (int(free_r[idx]), int(free_c[idx]))


def pick_default_start_goal(analysis: TerrainAnalysis) -> tuple[tuple[int, int], tuple[int, int]]:
    """Select well-separated START and GOAL inside the largest connected traversable component.

    Guarantees default path generation succeeds even on real DEM mosaics with NoData corners
    or isolated mountain/canyon islands.
    """
    free = np.isfinite(analysis.cost_map)
    ny, nx = free.shape
    vis = np.zeros_like(free)
    best_comp: list[tuple[int, int]] = []

    for r in range(ny):
        for c in range(nx):
            if free[r, c] and not vis[r, c]:
                stack = [(r, c)]
                vis[r, c] = True
                comp: list[tuple[int, int]] = []
                while stack:
                    cr, cc = stack.pop()
                    comp.append((cr, cc))
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < ny and 0 <= nc < nx and free[nr, nc] and not vis[nr, nc]:
                            vis[nr, nc] = True
                            stack.append((nr, nc))
                if len(comp) > len(best_comp):
                    best_comp = comp

    if len(best_comp) < 2:
        raise RuntimeError("No traversable terrain region found! Try increasing --max-slope.")

    pts = np.asarray(best_comp, dtype=np.int32)
    target_start = np.array([int(ny * 0.14), int(nx * 0.12)])
    target_goal = np.array([int(ny * 0.84), int(nx * 0.88)])

    si = int(np.argmin(np.sum((pts - target_start) ** 2, axis=1)))
    gi = int(np.argmin(np.sum((pts - target_goal) ** 2, axis=1)))
    return (int(pts[si, 0]), int(pts[si, 1])), (int(pts[gi, 0]), int(pts[gi, 1]))


def _run_astar_grid(
    z: np.ndarray,
    cost_map: np.ndarray,
    cs: float,
    start: tuple[int, int],
    goal: tuple[int, int],
) -> Optional[np.ndarray]:
    """Core 8-connected A* search over finite cells of `cost_map`."""
    ny, nx = cost_map.shape
    neighbors = [
        (-1, 0, cs),
        (1, 0, cs),
        (0, -1, cs),
        (0, 1, cs),
        (-1, -1, cs * np.sqrt(2.0)),
        (-1, 1, cs * np.sqrt(2.0)),
        (1, -1, cs * np.sqrt(2.0)),
        (1, 1, cs * np.sqrt(2.0)),
    ]

    g_score = np.full((ny, nx), np.inf, dtype=np.float64)
    came_from_r = np.full((ny, nx), -1, dtype=np.int32)
    came_from_c = np.full((ny, nx), -1, dtype=np.int32)
    closed = np.zeros((ny, nx), dtype=bool)

    g_score[start] = 0.0
    h0 = float(np.hypot(goal[0] - start[0], goal[1] - start[1])) * cs
    open_heap: list[tuple[float, float, int, int]] = [(h0, 0.0, start[0], start[1])]

    gr, gc = goal
    found = False

    while open_heap:
        _, curr_g, r, c = heapq.heappop(open_heap)
        if closed[r, c]:
            continue
        closed[r, c] = True

        if r == gr and c == gc:
            found = True
            break

        z_curr = z[r, c]
        for dr, dc, step_xy in neighbors:
            nr, nc = r + dr, c + dc
            if nr < 0 or nr >= ny or nc < 0 or nc >= nx or closed[nr, nc]:
                continue
            cell_cost = cost_map[nr, nc]
            if not np.isfinite(cell_cost):
                continue

            dz = z[nr, nc] - z_curr
            step_3d = float(np.hypot(step_xy, dz))
            avg_cost = 0.5 * (cost_map[r, c] + cell_cost)
            tentative_g = curr_g + step_3d * avg_cost

            if tentative_g < g_score[nr, nc]:
                g_score[nr, nc] = tentative_g
                came_from_r[nr, nc] = r
                came_from_c[nr, nc] = c
                h = float(np.hypot(gr - nr, gc - nc)) * cs
                heapq.heappush(open_heap, (tentative_g + h, tentative_g, nr, nc))

    if not found:
        return None

    path: list[tuple[int, int]] = []
    r, c = goal
    while r != -1 and c != -1:
        path.append((r, c))
        if (r, c) == start:
            break
        pr, pc = int(came_from_r[r, c]), int(came_from_c[r, c])
        r, c = pr, pc

    path.reverse()
    return np.asarray(path, dtype=np.int32)


def astar_plan(
    analysis: TerrainAnalysis,
    start_rc: tuple[int, int],
    goal_rc: tuple[int, int],
    allow_soft_fallback: bool = True,
) -> np.ndarray:
    """8-connected A* planner on the DEM traversability cost map.

    First plans strictly within traversable (`slope <= max_slope`) cells.
    If start/goal are separated by a steep cliff/mesa wall and `allow_soft_fallback`
    is True, retries with a heavy steep-slope penalty over all valid DEM pixels so
    interactive pin-drops always find the safest possible descent/route.
    """
    cost_map = analysis.cost_map
    z = analysis.dem.elevation
    cs = analysis.dem.cell_size

    blocked = ~np.isfinite(cost_map)
    start = _nearest_traversable(blocked, start_rc)
    goal = _nearest_traversable(blocked, goal_rc)

    result = _run_astar_grid(z, cost_map, cs, start, goal)
    if result is not None:
        return result

    if allow_soft_fallback:
        valid = np.isfinite(z) & np.isfinite(analysis.slope_deg)
        slope_ratio = np.clip(analysis.slope_deg / max(analysis.max_slope_deg, 1e-6), 0.0, 5.0)
        soft_cost = 1.0 + 4.5 * (slope_ratio**2) + 80.0 * np.maximum(0.0, slope_ratio - 1.0) ** 3
        soft_cost[~valid] = np.inf
        s2 = _nearest_traversable(~valid, start_rc)
        g2 = _nearest_traversable(~valid, goal_rc)
        fallback = _run_astar_grid(z, soft_cost, cs, s2, g2)
        if fallback is not None:
            return fallback

    raise RuntimeError(
        f"No traversable path found from {start} to {goal}. "
        "Try increasing --max-slope or adjusting start/goal."
    )


def astar_chain(
    analysis: TerrainAnalysis,
    waypoint_rcs: list[tuple[int, int]],
    allow_soft_fallback: bool = True,
) -> np.ndarray:
    """Plan a continuous A* grid path sequentially through an ordered list of (row, col) waypoints."""
    if len(waypoint_rcs) < 2:
        raise ValueError("astar_chain requires at least 2 (row, col) waypoints.")
    segments: list[np.ndarray] = []
    for i in range(len(waypoint_rcs) - 1):
        seg = astar_plan(
            analysis,
            start_rc=waypoint_rcs[i],
            goal_rc=waypoint_rcs[i + 1],
            allow_soft_fallback=allow_soft_fallback,
        )
        if i > 0:
            seg = seg[1:]
        segments.append(seg)
    return np.vstack(segments)


def _segment_clear(blocked: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> bool:
    """Verify straight line between two (row, col) cells stays obstacle-free."""
    steps = int(max(abs(p1[0] - p0[0]), abs(p1[1] - p0[1])) * 2) + 1
    rs = np.round(np.linspace(p0[0], p1[0], steps)).astype(int)
    cs = np.round(np.linspace(p0[1], p1[1], steps)).astype(int)
    return not bool(np.any(blocked[rs, cs]))


def _simplify_path_chain(
    grid_cells: np.ndarray,
    blocked: np.ndarray,
    epsilon_cells: float = 3.5,
    max_segment_cells: float = 28.0,
) -> list[int]:
    """Obstacle-aware Ramer-Douglas-Peucker simplification returning kept indices."""

    def rdp(i0: int, i1: int) -> list[int]:
        if i1 <= i0 + 1:
            return [i0, i1]

        p0 = grid_cells[i0].astype(np.float64)
        p1 = grid_cells[i1].astype(np.float64)
        seg = p1 - p0
        seg_len = float(np.hypot(seg[0], seg[1]))

        # Compute perpendicular distance of intermediate points
        pts = grid_cells[i0 + 1 : i1].astype(np.float64)
        if seg_len < 1e-6:
            dists = np.hypot(pts[:, 0] - p0[0], pts[:, 1] - p0[1])
        else:
            cross = np.abs(seg[0] * (pts[:, 1] - p0[1]) - seg[1] * (pts[:, 0] - p0[0]))
            dists = cross / seg_len

        rel_idx = int(np.argmax(dists))
        max_dist = float(dists[rel_idx])
        split_idx = i0 + 1 + rel_idx

        need_split = (
            max_dist > epsilon_cells
            or seg_len > max_segment_cells
            or not _segment_clear(blocked, p0, p1)
        )
        if need_split:
            left = rdp(i0, split_idx)
            right = rdp(split_idx, i1)
            return left[:-1] + right
        return [i0, i1]

    return rdp(0, len(grid_cells) - 1)


def _smooth_grid_path(
    raw_xy: np.ndarray,
    blocked: np.ndarray,
    cell_size: float,
    iterations: int = 35,
    weight_data: float = 0.08,
    weight_smooth: float = 0.42,
) -> np.ndarray:
    """Obstacle-safe Laplacian/gradient smoothing of the raw A* polyline.

    Produces a smooth, flowing curve that hugs valleys and bends organically
    around ridges/obstacles while pinning exact START and GOAL endpoints.
    """
    pts = raw_xy.astype(np.float64).copy()
    if len(pts) < 4:
        return pts

    ny, nx = blocked.shape
    orig = raw_xy.astype(np.float64)

    for _ in range(iterations):
        updated = pts.copy()
        for i in range(1, len(pts) - 1):
            candidate = (
                pts[i]
                + weight_data * (orig[i] - pts[i])
                + weight_smooth * (pts[i - 1] + pts[i + 1] - 2.0 * pts[i])
            )
            c = int(np.clip(round(candidate[0] / cell_size), 0, nx - 1))
            r = int(np.clip(round(candidate[1] / cell_size), 0, ny - 1))
            if not blocked[r, c]:
                updated[i] = candidate
        pts = updated

    return pts


def _resample_catmull_rom(xy: np.ndarray, spacing_m: float = 0.35, ctrl_spacing_m: float = 4.0) -> np.ndarray:
    """Resample a 2D polyline uniformly along arc length using centripetal Catmull-Rom splines."""
    if len(xy) < 2:
        return xy.copy()

    # Subsample slightly first if points are ultra-dense so Catmull-Rom stays ultra-smooth
    seg_lens = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum[-1])
    if total_len < 1e-6:
        return xy.copy()

    n_ctrl = max(8, min(140, int(round(total_len / max(ctrl_spacing_m, 1.0)))))
    ctrl_s = np.linspace(0.0, total_len, n_ctrl)
    ctrl_x = np.interp(ctrl_s, cum, xy[:, 0])
    ctrl_y = np.interp(ctrl_s, cum, xy[:, 1])
    ctrl = np.column_stack([ctrl_x, ctrl_y])
    ctrl[0] = xy[0]
    ctrl[-1] = xy[-1]

    # Pad endpoints for Catmull-Rom tangents
    padded = np.vstack([2.0 * ctrl[0] - ctrl[1], ctrl, 2.0 * ctrl[-1] - ctrl[-2]])
    out_pts: list[np.ndarray] = []

    for i in range(len(ctrl) - 1):
        p0, p1, p2, p3 = padded[i], padded[i + 1], padded[i + 2], padded[i + 3]
        seg_d = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
        n_steps = max(3, int(np.ceil(seg_d / spacing_m)))
        t = np.linspace(0.0, 1.0, n_steps, endpoint=(i == len(ctrl) - 2))[:, None]
        t2 = t * t
        t3 = t2 * t
        seg = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
        out_pts.append(seg)

    dense = np.vstack(out_pts)
    dense[0] = xy[0]
    dense[-1] = xy[-1]
    return dense


def build_path_chain(
    analysis: TerrainAnalysis,
    grid_cells: np.ndarray,
    epsilon_cells: float = 3.5,
    max_segment_cells: float = 26.0,
    resample_spacing_m: float = 0.35,
) -> PathChain:
    """Convert raw A* grid cells into an ordered Path Chain + smooth 3D terrain-draped curve."""
    dem = analysis.dem
    cs = dem.cell_size
    blocked = analysis.inflated_mask

    # 1. Simplify into ordered key waypoints (for JSON/CSV robotics export)
    wp_indices = _simplify_path_chain(
        grid_cells,
        blocked=blocked,
        epsilon_cells=epsilon_cells,
        max_segment_cells=max_segment_cells,
    )

    wp_rc = grid_cells[wp_indices]
    wp_xy = np.column_stack([wp_rc[:, 1] * cs, wp_rc[:, 0] * cs]).astype(np.float64)

    # 2. Smooth the full A* path organically around obstacles and resample via Catmull-Rom
    raw_xy = np.column_stack([grid_cells[:, 1] * cs, grid_cells[:, 0] * cs]).astype(np.float64)
    smoothed_xy = _smooth_grid_path(raw_xy, blocked=blocked, cell_size=cs)
    eff_spacing = max(resample_spacing_m, cs * 0.35)
    dense_xy = _resample_catmull_rom(smoothed_xy, spacing_m=eff_spacing, ctrl_spacing_m=max(4.0, cs * 3.5))

    # Clamp to DEM bounds and bilinearly sample exact surface elevation
    dense_xy[:, 0] = np.clip(dense_xy[:, 0], 0.0, (dem.nx - 1) * cs)
    dense_xy[:, 1] = np.clip(dense_xy[:, 1], 0.0, (dem.ny - 1) * cs)
    dense_z = sample_elevation(dem, dense_xy[:, 0], dense_xy[:, 1])
    dense_xyz = np.column_stack([dense_xy[:, 0], dense_xy[:, 1], dense_z])

    # Cumulative 3D distance and terrain slope along dense curve
    diffs = np.diff(dense_xyz, axis=0)
    step_3d = np.linalg.norm(diffs, axis=1)
    dense_dist = np.concatenate([[0.0], np.cumsum(step_3d)])

    # Sample local terrain slope at dense path points
    cols = np.clip(np.round(dense_xy[:, 0] / cs).astype(int), 0, dem.nx - 1)
    rows = np.clip(np.round(dense_xy[:, 1] / cs).astype(int), 0, dem.ny - 1)
    dense_slope_deg = analysis.slope_deg[rows, cols]

    # Compute waypoint telemetry
    waypoints: list[Waypoint] = []
    cum_dist = 0.0
    n_wp = len(wp_rc)
    for idx in range(n_wp):
        r, c = int(wp_rc[idx, 0]), int(wp_rc[idx, 1])
        x, y = float(wp_xy[idx, 0]), float(wp_xy[idx, 1])
        z_val = float(dem.elevation[r, c])
        slope_val = float(analysis.slope_deg[r, c])

        if idx == 0:
            seg_dist = 0.0
        else:
            prev = waypoints[-1]
            seg_dist = float(np.sqrt((x - prev.x) ** 2 + (y - prev.y) ** 2 + (z_val - prev.z) ** 2))
            cum_dist += seg_dist

        if idx < n_wp - 1:
            dx = float(wp_xy[idx + 1, 0] - x)
            dy = float(wp_xy[idx + 1, 1] - y)
            heading = float(np.degrees(np.arctan2(dy, dx)) % 360.0)
        elif idx > 0:
            heading = waypoints[-1].heading_deg
        else:
            heading = 0.0

        if idx == 0:
            label = "START"
        elif idx == n_wp - 1:
            label = "GOAL"
        else:
            label = f"WP {idx}"

        waypoints.append(
            Waypoint(
                index=idx,
                label=label,
                row=r,
                col=c,
                x=round(x, 3),
                y=round(y, 3),
                z=round(z_val, 3),
                slope_deg=round(slope_val, 2),
                cumulative_dist_m=round(cum_dist, 2),
                segment_dist_m=round(seg_dist, 2),
                heading_deg=round(heading, 1),
            )
        )

    dz_steps = np.diff(dense_z)
    elev_gain = float(np.sum(dz_steps[dz_steps > 0]))
    elev_loss = float(-np.sum(dz_steps[dz_steps < 0]))

    return PathChain(
        grid_cells=grid_cells,
        waypoints=waypoints,
        dense_xyz=dense_xyz,
        dense_dist=dense_dist,
        dense_slope_deg=dense_slope_deg,
        total_distance_m=float(dense_dist[-1]),
        elevation_gain_m=elev_gain,
        elevation_loss_m=elev_loss,
        max_path_slope_deg=float(np.nanmax(dense_slope_deg)),
        mean_path_slope_deg=float(np.nanmean(dense_slope_deg)),
    )


def build_custom_drawn_path(
    analysis: TerrainAnalysis,
    drawn_xy: np.ndarray,
    resample_spacing_m: float = 0.35,
) -> PathChain:
    """Build a smooth terrain-draped PathChain from a user's hand-drawn (drag/hover) 2D stroke."""
    dem = analysis.dem
    cs = dem.cell_size
    pts = np.asarray(drawn_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
        raise ValueError("Need at least 2 points to build a drawn path.")

    # Clamp to DEM bounds and remove near-duplicate points
    pts[:, 0] = np.clip(pts[:, 0], 0.0, (dem.nx - 1) * cs)
    pts[:, 1] = np.clip(pts[:, 1], 0.0, (dem.ny - 1) * cs)

    filtered = [pts[0]]
    min_step = max(0.4, cs * 0.5)
    for p in pts[1:]:
        if float(np.hypot(p[0] - filtered[-1][0], p[1] - filtered[-1][1])) >= min_step:
            filtered.append(p)
    if float(np.hypot(pts[-1][0] - filtered[-1][0], pts[-1][1] - filtered[-1][1])) > 1e-4:
        filtered.append(pts[-1])
    clean_xy = np.asarray(filtered, dtype=np.float64)
    if len(clean_xy) < 2:
        raise ValueError("Drawn path is too short.")

    # Gentle moving-average smoothing while pinning exact start & goal
    smoothed = clean_xy.copy()
    for _ in range(4):
        if len(smoothed) < 3:
            break
        nxt = smoothed.copy()
        nxt[1:-1] = 0.25 * smoothed[:-2] + 0.50 * smoothed[1:-1] + 0.25 * smoothed[2:]
        smoothed = nxt

    eff_spacing = max(resample_spacing_m, cs * 0.35)
    dense_xy = _resample_catmull_rom(smoothed, spacing_m=eff_spacing, ctrl_spacing_m=max(4.0, cs * 3.5))
    dense_xy[:, 0] = np.clip(dense_xy[:, 0], 0.0, (dem.nx - 1) * cs)
    dense_xy[:, 1] = np.clip(dense_xy[:, 1], 0.0, (dem.ny - 1) * cs)
    dense_z = sample_elevation(dem, dense_xy[:, 0], dense_xy[:, 1])
    dense_xyz = np.column_stack([dense_xy[:, 0], dense_xy[:, 1], dense_z])

    diffs = np.diff(dense_xyz, axis=0)
    step_3d = np.linalg.norm(diffs, axis=1)
    dense_dist = np.concatenate([[0.0], np.cumsum(step_3d)])

    cols = np.clip(np.round(dense_xy[:, 0] / cs).astype(int), 0, dem.nx - 1)
    rows = np.clip(np.round(dense_xy[:, 1] / cs).astype(int), 0, dem.ny - 1)
    dense_slope_deg = analysis.slope_deg[rows, cols]
    grid_cells = np.column_stack([rows, cols]).astype(np.int32)

    # Extract evenly-spaced ordered waypoints along the drawn curve (START, WP 1..N, GOAL)
    total_len = float(dense_dist[-1])
    n_wps = max(2, min(14, int(round(total_len / max(15.0, cs * 15.0))) + 1))
    wp_sample_idxs = np.unique(np.round(np.linspace(0, len(dense_xyz) - 1, n_wps)).astype(int))

    waypoints: list[Waypoint] = []
    for idx, si in enumerate(wp_sample_idxs):
        x, y, z_val = float(dense_xyz[si, 0]), float(dense_xyz[si, 1]), float(dense_xyz[si, 2])
        r, c = int(rows[si]), int(cols[si])
        slope_val = float(dense_slope_deg[si])
        cum_d = float(dense_dist[si])
        seg_d = 0.0 if idx == 0 else cum_d - waypoints[-1].cumulative_dist_m

        if idx < len(wp_sample_idxs) - 1:
            ni = wp_sample_idxs[idx + 1]
            heading = float(np.degrees(np.arctan2(dense_xyz[ni, 1] - y, dense_xyz[ni, 0] - x)) % 360.0)
        elif idx > 0:
            heading = waypoints[-1].heading_deg
        else:
            heading = 0.0

        label = "START" if idx == 0 else ("GOAL" if idx == len(wp_sample_idxs) - 1 else f"WP {idx}")
        waypoints.append(
            Waypoint(
                index=idx,
                label=label,
                row=r,
                col=c,
                x=round(x, 3),
                y=round(y, 3),
                z=round(z_val, 3),
                slope_deg=round(slope_val, 2),
                cumulative_dist_m=round(cum_d, 2),
                segment_dist_m=round(seg_d, 2),
                heading_deg=round(heading, 1),
            )
        )

    dz_steps = np.diff(dense_z)
    elev_gain = float(np.sum(dz_steps[dz_steps > 0]))
    elev_loss = float(-np.sum(dz_steps[dz_steps < 0]))

    return PathChain(
        grid_cells=grid_cells,
        waypoints=waypoints,
        dense_xyz=dense_xyz,
        dense_dist=dense_dist,
        dense_slope_deg=dense_slope_deg,
        total_distance_m=total_len,
        elevation_gain_m=elev_gain,
        elevation_loss_m=elev_loss,
        max_path_slope_deg=float(np.nanmax(dense_slope_deg)),
        mean_path_slope_deg=float(np.nanmean(dense_slope_deg)),
    )


def export_path_chain(path_chain: PathChain, out_dir: Path) -> tuple[Path, Path]:
    """Export ordered Path Chain waypoints to JSON and CSV for robotics consumption."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "path_chain.json"
    csv_path = out_dir / "path_chain.csv"

    payload = {
        "summary": {
            "num_waypoints": len(path_chain.waypoints),
            "total_distance_m": round(path_chain.total_distance_m, 2),
            "elevation_gain_m": round(path_chain.elevation_gain_m, 2),
            "elevation_loss_m": round(path_chain.elevation_loss_m, 2),
            "max_path_slope_deg": round(path_chain.max_path_slope_deg, 2),
            "mean_path_slope_deg": round(path_chain.mean_path_slope_deg, 2),
        },
        "waypoints": [asdict(wp) for wp in path_chain.waypoints],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    fieldnames = list(asdict(path_chain.waypoints[0]).keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for wp in path_chain.waypoints:
            writer.writerow(asdict(wp))

    return json_path, csv_path
