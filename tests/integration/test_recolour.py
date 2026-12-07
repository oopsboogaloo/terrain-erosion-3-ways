"""`globerode recolour`: new colour rules on a finished run, without rerunning erosion."""

import json
import tomllib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from globerode.cli import main
from globerode.testworlds import write_world

RED_LAND = """
[[texture.rules]]
name = "sea"
on = "sea"
colour = "#000080"
material = "water"

[[texture.rules]]
name = "land"
colour = "#ff0000"
material = "soil"

[[texture.rules]]
name = "cliffs"
colour = "#ffffff"
where = [{ map = "slope", ramp = [0.1, 0.3] }]
material = "rock"
"""


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    tmp = tmp_path_factory.mktemp("recolour")
    cfg = write_world("mini_earth", tmp / "w", width=256)
    assert main(["run", str(cfg), "--runs-dir", str(tmp / "runs"), "--quiet"]) in (0, 1)
    return cfg, sorted((tmp / "runs").iterdir())[-1]


def _colour(run: Path) -> np.ndarray:
    return np.array(Image.open(run / "outputs/colour.png")).astype(int)


def test_same_rules_give_the_same_picture_then_new_rules_apply(
    world: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    cfg, run = world
    before = _colour(run)
    height = (run / "outputs/height_m.exr").read_bytes()

    stamp = (run / "outputs/colour.png").stat().st_mtime_ns
    assert main(["recolour", str(run)]) == 0
    assert (run / "outputs/colour.png").stat().st_mtime_ns > stamp  # really rewritten
    # Attribute maps are read back from 16-bit files, so allow a rounding step or two.
    diff = np.abs(_colour(run) - before)
    assert diff.max() <= 3 and (diff > 1).mean() < 0.01

    new_cfg = cfg.with_name("red.toml")
    new_cfg.write_text(cfg.read_text() + RED_LAND)
    capsys.readouterr()
    assert main(["recolour", str(run), "--config", str(new_cfg)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert list(out["materials"]) == ["water", "soil", "rock"] and out["skipped_rules"] == []

    colour = _colour(run)
    land = np.array(Image.open(run / "outputs/mask_land.png")) > 0
    slope = np.array(Image.open(run / "outputs/slope.png")) / 65535 * 90
    assert (colour[~land] == (0, 0, 128)).all()
    assert (colour[land & (slope < 0.09)] == (255, 0, 0)).all()
    assert (colour[land & (slope > 0.31)] == (255, 255, 255)).all()
    assert (land & (slope > 0.31)).any() and (land & (slope < 0.09)).any()

    # The run directory stays consistent: config, metadata and splat files follow.
    resolved = tomllib.loads((run / "config.resolved.toml").read_text())
    assert [r["name"] for r in resolved["texture"]["rules"]] == ["sea", "land", "cliffs"]
    meta = json.loads((run / "metadata.json").read_text())
    assert meta["texture"]["materials"]["rock"] == {"file": "splat_1.png", "channel": "B"}
    assert not (run / "outputs/splat_2.png").exists()
    outputs = json.loads((run / "summary.json").read_text())["outputs"]
    assert "outputs/splat_1.png" in outputs and "outputs/splat_2.png" not in outputs
    # The Blender script mixes the new materials.
    from globerode.blender import read_globe_settings

    assert read_globe_settings(run)["materials"] == {
        "water": {"file": "outputs/splat_1.png", "channel": "R"},
        "soil": {"file": "outputs/splat_1.png", "channel": "G"},
        "rock": {"file": "outputs/splat_1.png", "channel": "B"},
    }
    assert (run / "outputs/height_m.exr").read_bytes() == height  # terrain untouched
    assert (run / "previews/colour_equirect.png").is_file()


def test_set_overrides_and_errors(
    world: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    _, run = world
    # A rule list with no roughness of its own, so the base value shows everywhere.
    plain = '[{name="all", on="all", colour="#808080"}]'
    assert main(["recolour", str(run), "--set", f"texture.rules={plain}"]) == 0
    assert (np.array(Image.open(run / "outputs/roughness.png")) == 217).all()  # default 0.85
    assert main(["recolour", str(run), "--set", "texture.roughness=0.5"]) == 0
    assert (np.array(Image.open(run / "outputs/roughness.png")) == 128).all()
    resolved = tomllib.loads((run / "config.resolved.toml").read_text())
    assert resolved["texture"]["roughness"] == 0.5
    # Only texture settings may change: the terrain's config must stay as it was run.
    capsys.readouterr()
    assert main(["recolour", str(run), "--set", "planet.radius_km=1000"]) == 2
    assert "texture" in json.loads(capsys.readouterr().out)["error"]
    again = tomllib.loads((run / "config.resolved.toml").read_text())
    assert again["planet"]["radius_km"] == 6371.0
    capsys.readouterr()
    # Curvature maps come from the run; other scales need a new run.
    assert main(["recolour", str(run), "--set", "texture.curvature_km=[5, 20]"]) == 2
    assert "curvature_km" in json.loads(capsys.readouterr().out)["error"]
    assert main(["recolour", str(run), "--set", "texture.roughness=7"]) == 2
    assert "roughness" in json.loads(capsys.readouterr().out)["error"]
    assert main(["recolour", str(run.parent / "nope")]) == 2
    # Coast distance is only measured as far as the run needed.
    far = '[{name="a", colour="#000000", where=[{map="coast_distance", ramp=[2000, 3000]}]}]'
    capsys.readouterr()
    assert main(["recolour", str(run), "--set", f"texture.rules={far}"]) == 2
    assert "coast_distance" in json.loads(capsys.readouterr().out)["error"]
