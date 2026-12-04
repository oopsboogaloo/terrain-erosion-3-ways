"""Terrain attribute maps: slope, aspect and curvature (DESIGN §9.4).

All are computed on the cube sphere, where cells have nearly equal size, and
only then resampled to the equirect output, so nothing changes with latitude.

- **Gradient**: a least-squares plane through each cell's 8 neighbours in the
  local tangent plane, kept as a 3D vector (metres per metre). A 3D vector
  has no singularity at the poles, unlike east/north components.
- **Slope** = atan(|gradient|). **Aspect** = compass bearing the slope faces
  (downhill direction), degrees clockwise from north.
- **Curvature** at scale L = height minus its Gaussian mean of width L, in
  metres: negative in valleys (concave), positive on ridges (convex). For a
  smooth surface this is -(L^2 / 2) x the Laplacian of height.

The Gaussian mean is a direct weighted sum over nearby cells with true
great-circle distances and cell areas (D38). The diffusion smoother of
``smooth.py`` is not used here: its 4-neighbour stencil is 15-35 % off in
places where grid lines are far from square (around cube corners), which is
fine for shaping the painted map but not for a measurement.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from globerode.erode.restore import block_average
from globerode.grid import (
    EDGE_TABLE,
    FACE_FRAMES,
    NEIGHBOUR_OFFSETS,
    Grid,
    cell_fij,
    cell_xyz,
    neighbour,
    tangent_xyz,
)
from globerode.resample import (
    _bilinear_padded,
    _face_coords,
    _pad_faces,
    cube_to_cube,
    cube_to_equirect,
)


@njit(cache=True, parallel=True)
def _gradient(surface: np.ndarray, n: int, radius_m: float) -> np.ndarray:
    out = np.empty((6 * n * n, 3), dtype=np.float32)
    for c in prange(6 * n * n):
        f, i, j = cell_fij(c, n)
        px, py, pz = cell_xyz(f, i, j, n, FACE_FRAMES)
        # Any orthonormal tangent basis (e1, e2): start from the axis least aligned with p.
        if abs(px) <= abs(py) and abs(px) <= abs(pz):
            ax, ay, az = 1.0, 0.0, 0.0
        elif abs(py) <= abs(pz):
            ax, ay, az = 0.0, 1.0, 0.0
        else:
            ax, ay, az = 0.0, 0.0, 1.0
        e1x, e1y, e1z = ay * pz - az * py, az * px - ax * pz, ax * py - ay * px
        norm = math.sqrt(e1x * e1x + e1y * e1y + e1z * e1z)
        e1x, e1y, e1z = e1x / norm, e1y / norm, e1z / norm
        e2x, e2y, e2z = py * e1z - pz * e1y, pz * e1x - px * e1z, px * e1y - py * e1x
        sxx = sxy = syy = sxh = syh = 0.0
        hc = surface[c]
        for k in range(8):
            b = neighbour(f, i, j, NEIGHBOUR_OFFSETS[k, 0], NEIGHBOUR_OFFSETS[k, 1], n, EDGE_TABLE)
            if b < 0:
                continue
            fb, ib, jb = cell_fij(b, n)
            qx, qy, qz = cell_xyz(fb, ib, jb, n, FACE_FRAMES)
            # Tangent-plane offset with the great-circle distance as its length.
            dot = px * qx + py * qy + pz * qz
            tx, ty, tz = qx - dot * px, qy - dot * py, qz - dot * pz
            sin_a = math.sqrt(tx * tx + ty * ty + tz * tz)
            scale = radius_m * math.atan2(sin_a, dot) / sin_a
            x = (tx * e1x + ty * e1y + tz * e1z) * scale
            y = (tx * e2x + ty * e2y + tz * e2z) * scale
            dh = surface[b] - hc
            sxx += x * x
            sxy += x * y
            syy += y * y
            sxh += x * dh
            syh += y * dh
        det = sxx * syy - sxy * sxy
        g1 = (sxh * syy - syh * sxy) / det
        g2 = (syh * sxx - sxh * sxy) / det
        out[c, 0] = g1 * e1x + g2 * e2x
        out[c, 1] = g1 * e1y + g2 * e2y
        out[c, 2] = g1 * e1z + g2 * e2z
    return out


def surface_gradient(grid: Grid, surface_m: np.ndarray) -> np.ndarray:
    """Gradient of a height field: (ncells, 3) float32, metres per metre, tangent to the sphere."""
    if surface_m.shape != (grid.ncells,):
        raise ValueError("surface must have one value per cell")
    if grid.n < 2:
        raise ValueError("gradient needs N >= 2")
    out: np.ndarray = _gradient(np.ascontiguousarray(surface_m, np.float64), grid.n, grid.radius_m)
    return out


def slope_deg(gradient: np.ndarray) -> np.ndarray:
    """Slope angle in degrees from gradient vectors (last axis = xyz)."""
    out: np.ndarray = np.degrees(np.arctan(np.linalg.norm(gradient, axis=-1)))
    return out


def aspect_deg(gradient: np.ndarray, lon_rad: np.ndarray, lat_rad: np.ndarray) -> np.ndarray:
    """Compass bearing (0 = north, 90 = east) that each slope faces, 0..360.

    ``gradient`` has shape (..., 3); ``lon_rad`` / ``lat_rad`` broadcast to
    its leading shape. Flat cells give 0.
    """
    g_east = -np.sin(lon_rad) * gradient[..., 0] + np.cos(lon_rad) * gradient[..., 1]
    g_north = (
        -np.sin(lat_rad) * (np.cos(lon_rad) * gradient[..., 0] + np.sin(lon_rad) * gradient[..., 1])
        + np.cos(lat_rad) * gradient[..., 2]
    )
    out: np.ndarray = np.degrees(np.arctan2(-g_east, -g_north)) % 360.0
    return out


def slope_aspect_equirect(
    grid: Grid, gradient: np.ndarray, width: int
) -> tuple[np.ndarray, np.ndarray]:
    """Slope and aspect (degrees, float32) as width x width/2 equirect images.

    The three gradient components are resampled, not the angles: angles can't
    be interpolated across north, and vectors stay smooth over the poles.
    """
    h = width // 2
    g = np.stack([cube_to_equirect(grid, gradient[:, k], width) for k in range(3)], axis=-1)
    lon = np.radians((np.arange(width) + 0.5) / width * 360.0 - 180.0)[None, :]
    lat = np.radians(90.0 - (np.arange(h) + 0.5) / h * 180.0)[:, None]
    return slope_deg(g).astype(np.float32), aspect_deg(g, lon, lat).astype(np.float32)


CELLS_PER_SIGMA = 1.5  # coarsest sampling of the Gaussian window
WINDOW_SIGMAS = 3.0  # window radius; the lost tail is compensated (see _window_sigma)
MAX_SCALE_FRACTION = 0.1  # largest scale, as a fraction of a cube face's width


@njit(cache=True, parallel=True)
def _gaussian_mean(
    field: np.ndarray, padded: np.ndarray, n: int, sigma: float, radius: float, halo: int
) -> np.ndarray:
    """Area-weighted Gaussian mean; ``sigma`` and ``radius`` (cut-off) are angles in radians."""
    tans = np.empty(n + 2 * halo, dtype=np.float64)
    for k in range(n + 2 * halo):
        tans[k] = math.tan(-0.25 * math.pi + (k - halo + 0.5) * 0.5 * math.pi / n)
    out = np.empty(6 * n * n, dtype=np.float64)
    inv = 1.0 / (2.0 * sigma * sigma)
    r2max = radius * radius
    for c in prange(6 * n * n):
        f, i, j = cell_fij(c, n)
        px, py, pz = tangent_xyz(f, tans[j + halo], tans[i + halo], FACE_FRAMES)
        acc = 0.0
        wsum = 0.0
        for di in range(-halo, halo + 1):
            ii = i + di
            tv = tans[ii + halo]
            for dj in range(-halo, halo + 1):
                jj = j + dj
                tu = tans[jj + halo]
                qx, qy, qz = tangent_xyz(f, tu, tv, FACE_FRAMES)
                chord2 = (qx - px) ** 2 + (qy - py) ** 2 + (qz - pz) ** 2
                d2 = chord2 * (1.0 + chord2 / 12.0)  # arc^2, to 4th order
                if d2 > r2max:
                    continue
                # Solid angle of the (possibly extended) cell, up to a constant factor.
                w = (1.0 + tu * tu) * (1.0 + tv * tv) / (1.0 + tu * tu + tv * tv) ** 1.5
                w *= math.exp(-d2 * inv)
                if 0 <= ii < n and 0 <= jj < n:
                    v = field[f * n * n + ii * n + jj]
                else:
                    g, row, col = _face_coords(qx, qy, qz, n)
                    v = _bilinear_padded(padded, g, row, col, n)
                acc += w * v
                wsum += w
        out[c] = acc / wsum
    return out


def _window_sigma(sigma: float) -> float:
    """Gaussian parameter whose variance, cut off at WINDOW_SIGMAS * sigma, equals sigma^2."""
    s = sigma
    for _ in range(8):
        c2 = (WINDOW_SIGMAS * sigma / s) ** 2 / 2.0
        s = sigma / math.sqrt((1.0 - (1.0 + c2) * math.exp(-c2)) / (1.0 - math.exp(-c2)))
    return s


def gaussian_mean(grid: Grid, values: np.ndarray, sigma_m: float) -> np.ndarray:
    """Gaussian-weighted mean of ``values`` around every cell, width ``sigma_m`` (float64).

    Wide blurs run on a block-averaged grid with at least CELLS_PER_SIGMA
    cells per sigma and are upsampled bicubically, so the window stays small.
    ``sigma_m`` must be at least CELLS_PER_SIGMA cells.
    """
    if values.shape != (grid.ncells,):
        raise ValueError("values must have one value per cell")
    cell_m = grid.radius_m * (math.pi / 2) / grid.n
    if sigma_m < CELLS_PER_SIGMA * cell_m * (1 - 1e-9):
        raise ValueError(f"sigma must be at least {CELLS_PER_SIGMA} cells")
    if sigma_m > MAX_SCALE_FRACTION * cell_m * grid.n:
        raise ValueError(
            f"scale {sigma_m / 1000:g} km is too wide: the limit is "
            f"{MAX_SCALE_FRACTION * cell_m * grid.n / 1000:g} km on this planet"
        )
    k = max(1, int(sigma_m / (CELLS_PER_SIGMA * cell_m)))
    while grid.n % k:
        k -= 1
    coarse = Grid(grid.n // k, radius_m=grid.radius_m)
    field = np.ascontiguousarray(values, dtype=np.float64)
    if k > 1:
        field = block_average(grid, field, grid.cell_area_m2.astype(np.float64), k)
    # A k-cell block average already blurs by (k^2 - 1) / 12 cells^2 per axis.
    sigma = math.sqrt(sigma_m**2 - (k * k - 1) / 12.0 * cell_m**2)
    halo = math.ceil(WINDOW_SIGMAS * sigma / (k * cell_m))
    blurred: np.ndarray = _gaussian_mean(
        field,
        _pad_faces(field, coarse.n),
        coarse.n,
        _window_sigma(sigma) / grid.radius_m,
        WINDOW_SIGMAS * sigma / grid.radius_m,
        halo,
    )
    return cube_to_cube(coarse, blurred, grid) if k > 1 else blurred


def curvature(grid: Grid, surface_m: np.ndarray, scales_m: list[float]) -> list[np.ndarray]:
    """Height minus its Gaussian mean at each scale (metres, float32), one array per scale.

    A scale below CELLS_PER_SIGMA cells can't be resolved: it is measured at
    CELLS_PER_SIGMA cells and multiplied by (scale / measured scale)^2, which
    is how the value shrinks with scale on a smooth surface. On a grid too
    coarse for even that (N < 15) the result is zero.
    """
    if surface_m.shape != (grid.ncells,):
        raise ValueError("surface must have one value per cell")
    cell_m = grid.radius_m * (math.pi / 2) / grid.n
    floor_m = CELLS_PER_SIGMA * cell_m
    if floor_m > MAX_SCALE_FRACTION * cell_m * grid.n:
        # Fewer than 15 cells per face: too coarse to measure any curvature.
        return [np.zeros(grid.ncells, dtype=np.float32) for _ in scales_m]
    surface = np.asarray(surface_m, dtype=np.float64)
    out = []
    for s in scales_m:
        if s <= 0:
            raise ValueError("scales must be positive")
        used = max(s, floor_m)
        diff = (surface - gaussian_mean(grid, surface, used)) * (s / used) ** 2
        out.append(diff.astype(np.float32))
    return out
