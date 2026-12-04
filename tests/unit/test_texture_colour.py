"""Colour rules on tiny synthetic maps: known places get known colours (SPEC §12.2)."""

from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from globerode.config import RuleTerm, TextureConfig
from globerode.texture.colour import apply_rules, linear_to_srgb, srgb_to_linear, term_weight


def _cfg(rules: list[dict[str, Any]], **kw: Any) -> TextureConfig:
    return TextureConfig.model_validate({"rules": rules, **kw})


def _maps(h: int = 4, w: int = 8) -> tuple[dict[str, np.ndarray], np.ndarray]:
    land = np.zeros((h, w), bool)
    land[:, 2:] = True  # two sea columns, then land
    height = np.where(land, 100.0, -1000.0).astype(np.float32)
    curv = np.zeros((h, w), np.float32)
    curv[1, 4] = -300.0  # one valley-floor pixel
    slope = np.zeros((h, w), np.float32)
    slope[2, 6] = 30.0  # one cliff pixel
    return {"height": height, "curvature_10km": curv, "slope": slope}, land


BASE: list[dict[str, Any]] = [
    {
        "name": "sea",
        "on": "sea",
        "colour": "#102040",
        "material": "water",
        "roughness": 0.2,
    },
    {
        "name": "ground",
        "gradient": {"by": "height", "stops": [[0, "#406020"], [200, "#c0c0a0"]]},
        "material": "vegetation",
    },
]


def test_srgb_round_trip() -> None:
    x = np.linspace(0, 1, 11)
    assert linear_to_srgb(srgb_to_linear(x)) == pytest.approx(x, abs=1e-6)


def test_term_weight_rising_falling_and_latitude_shift() -> None:
    v = np.array([0.0, 5.0, 10.0])
    zero = np.zeros(3)
    assert term_weight(RuleTerm(map="x", ramp=(0, 10)), v, zero) == pytest.approx([0, 0.5, 1])
    assert term_weight(RuleTerm(map="x", ramp=(10, 0)), v, zero) == pytest.approx([1, 0.5, 0])
    # A snow line at 4000..5000 m that drops 50 m per degree of latitude.
    snow = RuleTerm(map="height", ramp=(4000, 5000), lat_shift=-50)
    h = np.array([3000.0, 3000.0])
    assert term_weight(snow, h, np.array([0.0, 40.0])) == pytest.approx([0.0, 1.0])


def test_known_places_get_their_rule_colours() -> None:
    maps, land = _maps()
    rules = [
        *BASE,
        {
            "name": "valley",
            "colour": "#203010",
            "where": [{"map": "curvature_10km", "ramp": [-50, -200]}],
        },
        {
            "name": "rock",
            "colour": "#808080",
            "where": [{"map": "slope", "ramp": [10, 20]}],
            "material": "rock",
            "roughness": 0.6,
        },
    ]
    res = apply_rules(_cfg(rules, roughness=0.9), maps, land)
    assert not res.skipped
    assert tuple(res.colour[0, 0]) == (0x10, 0x20, 0x40)  # sea
    assert tuple(res.colour[1, 4]) == (0x20, 0x30, 0x10)  # the valley floor
    assert tuple(res.colour[2, 6]) == (0x80, 0x80, 0x80)  # the cliff
    # Ordinary land: halfway along the height gradient, mixed in linear light.
    lin = (
        srgb_to_linear(np.array([0x40, 0x60, 0x20]) / 255)
        + srgb_to_linear(np.array([0xC0] * 2 + [0xA0]) / 255)
    ) / 2
    assert res.colour[0, 3] == pytest.approx(linear_to_srgb(lin) * 255, abs=1)

    assert res.materials == ["water", "vegetation", "rock"]
    assert tuple(res.coverage[0, 0]) == (255, 0, 0)
    assert tuple(res.coverage[0, 3]) == (0, 255, 0)
    assert tuple(res.coverage[2, 6]) == (0, 0, 255)  # rock replaced vegetation
    assert res.roughness[0, 0] == 51 and res.roughness[0, 3] == 230 and res.roughness[2, 6] == 153


def test_strength_blends_and_coverage_sums_to_one() -> None:
    maps, land = _maps()
    half_rock = {"name": "rock", "colour": "#ffffff", "strength": 0.5, "material": "rock"}
    res = apply_rules(_cfg([*BASE, half_rock]), maps, land)
    assert tuple(res.coverage[0, 3]) == (0, 128, 128) or tuple(res.coverage[0, 3]) == (0, 127, 128)
    assert np.abs(res.coverage.astype(int).sum(axis=-1) - 255).max() <= 1
    assert tuple(res.coverage[0, 0]) == (255, 0, 0)  # land rules leave the sea alone


def test_rules_with_missing_maps_are_skipped_not_fatal() -> None:
    maps, land = _maps()
    rules = [
        *BASE,
        {"name": "wet", "colour": "#00ff00", "where": [{"map": "flow", "ramp": [0, 1]}]},
    ]
    res = apply_rules(_cfg(rules), maps, land)
    assert res.skipped == ["wet"]
    assert tuple(res.colour[0, 0]) == (0x10, 0x20, 0x40)


@pytest.mark.parametrize(
    ("rule", "message"),
    [
        (
            {"name": "a", "colour": "#000000", "where": [{"map": "nope", "ramp": [0, 1]}]},
            "unknown map",
        ),
        ({"name": "a"}, "exactly one"),
        (
            {
                "name": "a",
                "colour": "#000000",
                "gradient": {"stops": [[0, "#000000"], [1, "#ffffff"]]},
            },
            "exactly one",
        ),
        ({"name": "a", "colour": "red"}, "#rrggbb"),
        ({"name": "a", "gradient": {"stops": [[1, "#000000"], [0, "#ffffff"]]}}, "increasing"),
        (
            {"name": "a", "colour": "#000000", "where": [{"map": "slope", "ramp": [3, 3]}]},
            "different",
        ),
        (
            {"name": "a", "colour": "#000000", "where": [{"map": "curvature_7km", "ramp": [0, 1]}]},
            "unknown map",
        ),
    ],
)
def test_bad_rules_are_rejected(rule: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _cfg([rule])


def test_curvature_maps_follow_the_configured_scales() -> None:
    rule = {"name": "a", "colour": "#000000", "where": [{"map": "curvature_7km", "ramp": [0, 1]}]}
    cfg = _cfg([rule], curvature_km=[7, 25.5])
    assert cfg.map_names()[-2:] == ["curvature_7km", "curvature_25.5km"]
    with pytest.raises(ValidationError, match="names must be unique"):
        _cfg([BASE[0], BASE[0]])


def test_default_rules_are_valid_and_name_their_materials() -> None:
    cfg = TextureConfig()
    assert cfg.materials() == ["water", "vegetation", "sand", "rock", "snow"]
