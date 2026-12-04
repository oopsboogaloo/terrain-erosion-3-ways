"""Attribute maps against known answers (SPEC §12.2): cone slope, tilt aspect, bowl curvature."""

import math

import numpy as np
import pytest

from globerode.grid import Grid
from globerode.texture.attributes import (
    aspect_deg,
    curvature,
    gaussian_mean,
    slope_aspect_equirect,
    slope_deg,
    surface_gradient,
)


def _unit(lon_deg: float, lat_deg: float) -> np.ndarray:
    lo, la = math.radians(lon_deg), math.radians(lat_deg)
    return np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])


def _angle(grid: Grid, lon_deg: float, lat_deg: float) -> np.ndarray:
    out: np.ndarray = np.arccos(np.clip(grid.xyz() @ _unit(lon_deg, lat_deg), -1.0, 1.0))
    return out


# Apex at a face centre, on a face edge, at a cube corner and at a pole.
@pytest.mark.parametrize("apex", [(0.0, 0.0), (45.0, 0.0), (45.0, 35.264), (10.0, 90.0)])
def test_cone_has_the_same_slope_everywhere(apex: tuple[float, float]) -> None:
    grid = Grid(48)
    ang = _angle(grid, *apex)
    drop = 0.05  # metres of fall per metre from the apex
    g = surface_gradient(grid, 8000.0 - drop * grid.radius_m * ang)
    ring = (ang > math.radians(15)) & (ang < math.radians(165))  # away from the two tips
    slope = slope_deg(g)[ring]
    assert slope == pytest.approx(math.degrees(math.atan(drop)), rel=0.02)
    # Gradients lie in the tangent plane.
    assert np.abs((g * grid.xyz()).sum(axis=1)).max() < 1e-6


def test_tilt_toward_the_south_faces_south_at_every_longitude() -> None:
    grid = Grid(32)
    lat = np.arcsin(np.clip(grid.xyz()[:, 2], -1, 1))
    rise = 0.02  # height rises northward
    slope, aspect = slope_aspect_equirect(
        grid, surface_gradient(grid, rise * grid.radius_m * lat), 128
    )
    mid = slice(8, 56)  # rows within about 67 degrees of the equator
    assert slope[mid] == pytest.approx(math.degrees(math.atan(rise)), rel=0.02)
    assert aspect[mid] == pytest.approx(180.0, abs=1.0)


def test_aspect_points_away_from_a_peak() -> None:
    grid = Grid(48)
    g = surface_gradient(grid, -1000.0 * _angle(grid, 0.0, 0.0))  # peak at lon 0, lat 0
    for lon, lat, bearing in [(0, 25, 0.0), (25, 0, 90.0), (0, -25, 180.0), (-25, 0, 270.0)]:
        c = int(grid.index_of(_unit(lon, lat)[None])[0])
        lo, la = grid.lonlat_deg()
        a = float(aspect_deg(g[c], np.radians(lo[c]), np.radians(la[c])))
        assert min(abs(a - bearing), 360 - abs(a - bearing)) < 3.0, (lon, lat, a)


# Bowl centred on a face centre, a face edge, a cube corner, mid-face and a pole.
@pytest.mark.parametrize(
    "centre", [(0.0, 0.0), (45.0, 0.0), (45.0, 35.264), (25.0, 20.0), (0.0, 90.0)]
)
def test_curvature_of_a_bowl_matches_the_gaussian_answer(centre: tuple[float, float]) -> None:
    # h = a d^2 around a point: h minus its Gaussian mean of width s is -2 a s^2.
    grid = Grid(96)  # cells of about 104 km
    d = grid.radius_m * _angle(grid, *centre)
    a = 1e-9
    scales = [50_000.0, 160_000.0, 600_000.0]  # below a cell, 1.5 cells, on a coarser grid
    near = d < 500_000.0
    for s, c in zip(scales, curvature(grid, a * d**2, scales), strict=True):
        assert c[near] == pytest.approx(-2 * a * s**2, rel=0.05), s


def test_curvature_sign_and_flat_surface() -> None:
    grid = Grid(48)
    d = grid.radius_m * _angle(grid, 10.0, 10.0)
    near = d < 500_000.0
    assert curvature(grid, -1e-9 * d**2, [400_000.0])[0][near].min() > 0  # a dome is convex
    assert np.abs(curvature(grid, np.full(grid.ncells, 7.0), [400_000.0])[0]).max() < 1e-6


def test_curvature_of_a_trough_does_not_depend_on_its_direction() -> None:
    # A valley along a great circle through a point where grid lines are far from square.
    grid = Grid(96)
    c0 = _unit(25.0, 20.0)
    east = np.cross([0.0, 0.0, 1.0], c0)
    east /= np.linalg.norm(east)
    north = np.cross(c0, east)
    near = grid.radius_m * _angle(grid, 25.0, 20.0) < 300_000.0
    a, s = 1e-9, 300_000.0
    for az in (0.0, 45.0, 90.0, 135.0):
        normal = math.cos(math.radians(az)) * east + math.sin(math.radians(az)) * north
        across = grid.radius_m * np.arcsin(np.clip(grid.xyz() @ normal, -1, 1))
        got = curvature(grid, a * across**2, [s])[0][near]
        assert got == pytest.approx(-a * s**2, rel=0.03), az


def test_grids_too_coarse_for_curvature_give_zero() -> None:
    grid = Grid(8)  # 1.5 cells is wider than the largest window allowed
    out = curvature(grid, np.arange(grid.ncells, dtype=float), [10_000.0, 40_000.0])
    assert len(out) == 2 and not out[0].any() and not out[1].any()


def test_gaussian_mean_limits() -> None:
    grid = Grid(16)
    v = np.zeros(grid.ncells)
    with pytest.raises(ValueError, match="at least"):
        gaussian_mean(grid, v, 100_000.0)  # cells are about 625 km
    with pytest.raises(ValueError, match="too wide"):
        gaussian_mean(grid, v, 2_000_000.0)
    with pytest.raises(ValueError, match="positive"):
        curvature(grid, v, [0.0])
