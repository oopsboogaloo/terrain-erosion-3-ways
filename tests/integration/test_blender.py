"""Blender globe script: generation (fast) and headless render (slow, needs bpy)."""

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from globerode.blender import SCRIPT_NAME
from globerode.cli import main
from globerode.testworlds import write_world


def _run(tmp_path: Path, world: str = "mini_earth", *extra: str) -> Path:
    cfg = write_world(world, tmp_path / world, width=256)
    runs = tmp_path / "runs"
    assert main(["run", str(cfg), "--runs-dir", str(runs), "--quiet", *extra]) in (0, 1)
    return sorted(runs.iterdir())[-1]


def _settings(run: Path) -> dict[str, object]:
    tree = ast.parse((run / SCRIPT_NAME).read_text())
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "SETTINGS"
    )
    assert node.value is not None
    out = ast.literal_eval(node.value)  # fails on non-literals such as `null`
    assert isinstance(out, dict)
    return out


def test_script_is_written_with_settings(tmp_path: Path) -> None:
    run = _run(tmp_path)
    s = _settings(run)
    assert s["height_exr"] == "outputs/height_m.exr"
    assert s["rivers_png"] == "outputs/mask_rivers.png"
    assert s["colour_png"] == "outputs/colour.png" and s["roughness_png"] == "outputs/roughness.png"
    assert (run / str(s["colour_png"])).exists()
    assert s["exaggeration"] == 20.0 and s["radius_m"] == 6_371_000.0
    assert (run / str(s["height_exr"])).exists()
    # One entry per material of the colour rules, pointing at its splat channel.
    meta = json.loads((run / "metadata.json").read_text())["texture"]["materials"]
    mats = s["materials"]
    assert isinstance(mats, dict) and set(mats) == set(meta) and "rock" in mats
    for name, where in mats.items():
        assert where == {"file": f"outputs/{meta[name]['file']}", "channel": meta[name]["channel"]}
        assert (run / where["file"]).exists()


def test_materials_setting_can_be_turned_off(tmp_path: Path) -> None:
    run = _run(tmp_path, "ring", "--set", "blender.materials=false")
    assert _settings(run)["materials"] is None
    run = _run(tmp_path, "ring", "--set", "texture.enabled=false")
    assert _settings(run)["materials"] is None


# Two-material world for the mixing test: sea is "water", land is "rock". Two
# unused materials in between push "rock" into the second splat file.
_TWO_MATERIALS = """
[[texture.rules]]
name = "sea"
on = "sea"
colour = "#808080"
material = "water"

[[texture.rules]]
name = "unused_a"
colour = "#808080"
material = "a"
where = [{ map = "height", ramp = [1e6, 2e6] }]

[[texture.rules]]
name = "unused_b"
colour = "#808080"
material = "b"
where = [{ map = "height", ramp = [1e6, 2e6] }]

[[texture.rules]]
name = "land"
on = "land"
colour = "#808080"
material = "rock"
"""

# Runs inside bpy: build the run's scene, make the "water" group plain blue and
# the "rock" group plain red, render.
_DRIVER = """
import runpy, sys
import bpy
ns = runpy.run_path(sys.argv[1], run_name="globe")
cam, sun = ns["build_scene"](dict(ns["SETTINGS"]))
for name, rgba in (("water", (0, 0, 1, 1)), ("rock", (1, 0, 0, 1))):
    group = bpy.data.node_groups["globerode_" + name]
    out = next(n for n in group.nodes if n.type == "GROUP_OUTPUT")
    for link in list(out.inputs["Color"].links):
        group.links.remove(link)
    out.inputs["Color"].default_value = rgba
ns["aim"](cam, sun, 20.0, 20.0)
ns["render"](sys.argv[2], 160, 4)
"""


@pytest.mark.slow
def test_materials_are_mixed_by_the_splat_maps(tmp_path: Path) -> None:
    """Grey baked colour everywhere; only the material groups can add red or blue."""
    pytest.importorskip("bpy")
    run = _run(tmp_path, "mini_earth")
    rules = tmp_path / "rules.toml"
    world = write_world("mini_earth", tmp_path / "rules_world", width=256)
    rules.write_text(world.read_text() + _TWO_MATERIALS)
    assert main(["recolour", str(run), "--config", str(rules)]) == 0
    mats = _settings(run)["materials"]
    assert isinstance(mats, dict)
    assert mats["water"] == {"file": "outputs/splat_1.png", "channel": "R"}
    assert mats["rock"] == {"file": "outputs/splat_2.png", "channel": "R"}

    driver = tmp_path / "driver.py"
    driver.write_text(_DRIVER)
    out = tmp_path / "mixed.png"
    proc = subprocess.run(
        [sys.executable, str(driver), str(run / SCRIPT_NAME), str(out)],
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    img = np.asarray(Image.open(out).convert("RGB")).astype(float)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    lit = img.sum(axis=2) > 30
    red = lit & (r > 3 * np.maximum(g, b))
    blue = lit & (b > 3 * np.maximum(r, g))
    # Every lit pixel is one material or a coast pixel between the two: no grey left.
    assert red.mean() > 0.02 and blue.mean() > 0.05
    assert (red | blue).sum() > 0.93 * lit.sum()

    # Same view without mixing: the grey baked colour, neither red nor blue.
    plain = tmp_path / "plain.png"
    assert (
        main(
            [
                "render",
                str(run),
                "--out",
                str(plain),
                "--size",
                "160",
                "--samples",
                "4",
                "--no-materials",
            ]
        )
        == 0
    )
    img = np.asarray(Image.open(plain).convert("RGB")).astype(float)
    spread = img.max(axis=2) - img.min(axis=2)
    assert spread[img.sum(axis=2) > 30].max() < 25


def test_script_without_erosion_has_no_rivers_and_is_valid(tmp_path: Path) -> None:
    run = _run(tmp_path, "ring", "--set", "erode.enabled=false")
    assert _settings(run)["rivers_png"] is None
    assert _settings(run)["colour_png"] == "outputs/colour.png"
    code = (run / SCRIPT_NAME).read_text().split("HERE =")[0]
    namespace: dict[str, object] = {}
    exec(compile(code.replace("import bpy", ""), "settings", "exec"), namespace)
    assert namespace["SETTINGS"]["rivers_png"] is None  # type: ignore[index]


def test_no_script_without_exr(tmp_path: Path) -> None:
    run = _run(tmp_path, "ring", "--set", "output.formats=['png16']")
    assert not (run / SCRIPT_NAME).exists()


@pytest.mark.slow
def test_headless_render_shows_a_globe_with_land_and_sea(tmp_path: Path) -> None:
    pytest.importorskip("bpy")
    run = _run(tmp_path, "mini_earth")
    out = tmp_path / "globe.png"
    size = 160
    assert (
        main(
            [
                "render",
                str(run),
                "--out",
                str(out),
                "--size",
                str(size),
                "--samples",
                "4",
                "--lon",
                "20",
                "--lat",
                "20",
            ]
        )
        == 0
    )
    img = np.asarray(Image.open(out).convert("RGB")).astype(float)
    lit = img.sum(axis=2) > 15
    assert lit.mean() > 0.2, "image is (nearly) blank"
    rows = np.nonzero(lit.any(axis=1))[0]
    diameter = rows[-1] - rows[0] + 1
    assert diameter == pytest.approx(0.8 * size, abs=6)  # ortho_scale 2.5 -> 80 % of frame
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    sea = lit & (b > r + 20) & (b > g)
    land = lit & (r + g > 2 * b)
    assert sea.mean() > 0.05 and land.mean() > 0.02


@pytest.mark.slow
def test_script_runs_standalone_and_saves_a_blend(tmp_path: Path) -> None:
    pytest.importorskip("bpy")
    run = _run(tmp_path, "ring")
    blend = tmp_path / "globe.blend"
    proc = subprocess.run(
        [sys.executable, str(run / SCRIPT_NAME), "--save", str(blend)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-1000:]
    assert blend.stat().st_size > 10_000
    assert json.loads(proc.stdout.strip().splitlines()[-1])["ok"] is True


def test_script_accepts_exaggeration_override(tmp_path: Path) -> None:
    run = _run(tmp_path)
    code = (run / "blender_globe.py").read_text()
    namespace: dict[str, object] = {"__name__": "globe", "__file__": str(run / "blender_globe.py")}
    exec(compile(code.replace("import bpy", ""), "settings", "exec"), namespace)
    args = namespace["_args"]
    old = sys.argv
    try:
        sys.argv = ["blender", "--", "--exaggeration", "40", "--lon", "15", "--zoom", "3"]
        opts = args()  # type: ignore[operator]
    finally:
        sys.argv = old
    assert opts["exaggeration"] == 40.0 and opts["lon"] == 15.0
    assert opts["zoom"] == 3.0 and opts["materials"] == 1


def test_render_refreshes_old_scripts_keeping_settings(tmp_path: Path) -> None:
    from globerode.blender import read_globe_settings, refreshed_settings, write_globe_script

    run = _run(tmp_path)
    before = read_globe_settings(run)
    script = run / SCRIPT_NAME
    # An older run's script: same settings, an outdated body without --exaggeration.
    old = script.read_text().replace('"exaggeration": 0.0,  # 0 = keep SETTINGS', "")
    script.write_text(old)
    assert "keep SETTINGS" not in script.read_text()
    write_globe_script(run, refreshed_settings(run))  # what render() does first
    assert read_globe_settings(run) == before
    assert "keep SETTINGS" in script.read_text()


def test_render_gives_older_runs_their_materials(tmp_path: Path) -> None:
    from globerode.blender import read_globe_settings, refreshed_settings, write_globe_script

    run = _run(tmp_path)
    full = read_globe_settings(run)
    assert full["materials"]
    # A script from before material mixing: no "materials" entry at all.
    write_globe_script(run, {k: v for k, v in full.items() if k != "materials"})
    assert "materials" not in read_globe_settings(run)
    assert refreshed_settings(run) == full
    # A run that turned mixing off keeps it off.
    write_globe_script(run, full | {"materials": None})
    assert refreshed_settings(run)["materials"] is None
