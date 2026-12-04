"""Rule-based colour map, material masks and roughness (SPEC §12.2, DESIGN §9.4).

Rules run in order on the equirect output grid. Each has a colour (flat, or
a gradient looked up from a map) and a weight: ``strength`` times the product
of its ``where`` ramps. The rule is blended over what is already there::

    colour = colour * (1 - w) + rule_colour * w        (in linear light)

The same weights give the other maps: a rule with a ``roughness`` blends it
in the same way, and a rule with a ``material`` takes ``w`` of the coverage
from every material and gives it to its own. Coverages therefore sum to 1
wherever some material rule has applied at full weight (the default rules
start with a sea and a ground rule that do), and to less where none has.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from globerode.config import RuleTerm, TextureConfig, TextureRule, parse_hex_colour

CHUNK_ROWS = 256  # rows per block, to keep temporary arrays small at 8K and 16K


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    out: np.ndarray = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return out


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    out: np.ndarray = np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
    return out


def _linear_rgb(hex_colour: str) -> np.ndarray:
    return srgb_to_linear(np.array(parse_hex_colour(hex_colour), dtype=np.float32) / 255.0)


def term_weight(term: RuleTerm, values: np.ndarray, abs_lat_deg: np.ndarray) -> np.ndarray:
    """Smoothstep from 0 at ``ramp[0]`` to 1 at ``ramp[1]`` (either order)."""
    a, b = term.ramp
    x = values - term.lat_shift * abs_lat_deg if term.lat_shift else values
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    out: np.ndarray = t * t * (3.0 - 2.0 * t)
    return out


@dataclass
class TextureResult:
    colour: np.ndarray  # (h, w, 3) uint8, sRGB
    roughness: np.ndarray  # (h, w) uint8
    materials: list[str]
    coverage: np.ndarray  # (h, w, len(materials)) uint8, sums to ~255
    skipped: list[str] = field(default_factory=list)  # rules whose maps were missing


def usable_rules(cfg: TextureConfig, available: set[str]) -> tuple[list[TextureRule], list[str]]:
    """Rules whose maps all exist, and the names of the rest."""
    use = [r for r in cfg.rules if r.maps() <= available]
    return use, [r.name for r in cfg.rules if r not in use]


def apply_rules(
    cfg: TextureConfig, maps: Mapping[str, np.ndarray], land: np.ndarray
) -> TextureResult:
    """Run the colour rules. ``maps`` are equirect float arrays, ``land`` the bool land mask.

    Rules that read a map that isn't in ``maps`` are skipped and reported
    (e.g. flow-based rules when erosion is disabled).
    """
    h, w = land.shape
    rules, skipped = usable_rules(cfg, set(maps))
    materials = cfg.materials()
    colour = np.empty((h, w, 3), dtype=np.uint8)
    rough = np.empty((h, w), dtype=np.uint8)
    cover = np.zeros((h, w, len(materials)), dtype=np.uint8)
    lat_rows = np.abs(90.0 - (np.arange(h) + 0.5) / h * 180.0).astype(np.float32)
    prepared = [
        (
            r,
            _linear_rgb(r.colour) if r.colour is not None else None,
            (
                np.array([s[0] for s in r.gradient.stops], dtype=np.float64),
                np.stack([_linear_rgb(s[1]) for s in r.gradient.stops]),
            )
            if r.gradient is not None
            else None,
        )
        for r in rules
    ]

    for y0 in range(0, h, CHUNK_ROWS):
        rows = slice(y0, min(y0 + CHUNK_ROWS, h))
        nrows = rows.stop - rows.start
        land_c = land[rows]
        abs_lat = np.broadcast_to(lat_rows[rows, None], (nrows, w))
        col = np.zeros((nrows, w, 3), dtype=np.float32)
        rgh = np.full((nrows, w), cfg.roughness, dtype=np.float32)
        cov = np.zeros((nrows, w, len(materials)), dtype=np.float32)
        for rule, flat, grad in prepared:
            wgt = np.full((nrows, w), rule.strength, dtype=np.float32)
            if rule.on == "land":
                wgt *= land_c
            elif rule.on == "sea":
                wgt *= ~land_c
            for term in rule.where:
                wgt *= term_weight(term, maps[term.map][rows], abs_lat)
            if grad is not None and rule.gradient is not None:
                v = maps[rule.gradient.by][rows]
                rgb = np.stack([np.interp(v, grad[0], grad[1][:, k]) for k in range(3)], axis=-1)
            else:
                assert flat is not None
                rgb = flat
            w3 = wgt[..., None]
            col = col * (1.0 - w3) + rgb * w3
            if rule.roughness is not None:
                rgh = rgh * (1.0 - wgt) + rule.roughness * wgt
            if rule.material is not None:
                cov *= 1.0 - w3
                cov[..., materials.index(rule.material)] += wgt
        colour[rows] = np.round(linear_to_srgb(col) * 255.0)
        rough[rows] = np.round(np.clip(rgh, 0.0, 1.0) * 255.0)
        cover[rows] = np.round(np.clip(cov, 0.0, 1.0) * 255.0)
    return TextureResult(colour, rough, materials, cover, skipped)
