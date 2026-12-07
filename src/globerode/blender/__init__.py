"""Blender integration (DESIGN §12.3): per-run globe script and headless renders."""

from __future__ import annotations

import ast
import json
import pprint
import subprocess
import sys
from importlib.resources import files
from pathlib import Path
from typing import Any

from globerode.config import ConfigError

SCRIPT_NAME = "blender_globe.py"
_PLACEHOLDER = "SETTINGS: dict = {}  # globerode replaces this line with the run's settings"


def write_globe_script(run_dir: Path, settings: dict[str, Any]) -> Path:
    """Write ``blender_globe.py`` into the run directory with settings baked in."""
    template = files("globerode.blender").joinpath("globe_script.py").read_text()
    if _PLACEHOLDER not in template:
        raise RuntimeError("globe script template is missing its SETTINGS line")
    # Python literal (not JSON): None must stay None, not become `null`.
    line = f"SETTINGS: dict = {pprint.pformat(settings, indent=4, sort_dicts=True)}"
    path = run_dir / SCRIPT_NAME
    path.write_text(template.replace(_PLACEHOLDER, line))
    return path


def material_settings(materials: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
    """The script's ``materials`` setting from the ``texture.materials`` metadata entry."""
    return {
        name: {"file": f"outputs/{m['file']}", "channel": m["channel"]}
        for name, m in materials.items()
    }


def read_globe_settings(run_dir: Path) -> dict[str, Any]:
    """The SETTINGS dict baked into a run's ``blender_globe.py``."""
    tree = ast.parse((run_dir / SCRIPT_NAME).read_text())
    for node in tree.body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "SETTINGS"
            and node.value is not None
        ):
            value = ast.literal_eval(node.value)
            if isinstance(value, dict):
                return value
    raise ConfigError(f"{run_dir / SCRIPT_NAME} has no SETTINGS")


def refreshed_settings(run_dir: Path) -> dict[str, Any]:
    """The run's script settings, completed for scripts written by older versions.

    A script from before material mixing has no ``materials`` entry: take the
    list from the run's metadata. An entry that is there (a list, or None when
    the run turned mixing off) is kept.
    """
    settings = read_globe_settings(run_dir)
    meta_path = run_dir / "metadata.json"
    if "materials" not in settings and meta_path.exists():
        materials = json.loads(meta_path.read_text()).get("texture", {}).get("materials")
        has_maps = settings.get("colour_png") and settings.get("roughness_png")
        settings["materials"] = material_settings(materials) if materials and has_maps else None
    return settings


def render(
    run_dir: Path,
    out: Path | None = None,
    size: int = 1024,
    samples: int = 32,
    lon: float = 0.0,
    lat: float = 20.0,
    timeout_s: float = 3600.0,
    exaggeration: float = 0.0,
    zoom: float = 1.0,
    materials: bool = True,
) -> dict[str, Any]:
    """Render the run's globe headless with the ``bpy`` module (optional extra).

    ``materials=False`` turns material mixing off for this render; True keeps
    the run's own setting (it cannot turn mixing on for a run made without it).
    """
    script = run_dir / SCRIPT_NAME
    if not script.exists():
        raise ConfigError(f"{script} not found")
    # Refresh the script from the current template (keeping the run's settings)
    # so older runs get new options such as --exaggeration and render fixes.
    write_globe_script(run_dir, refreshed_settings(run_dir))
    try:
        import bpy  # noqa: F401
    except ImportError:
        raise ConfigError(
            "rendering needs the bpy module: `uv sync --extra blender` "
            "(or run `blender -b -P blender_globe.py -- --render out.png`)"
        ) from None
    out = out or run_dir / "previews" / "render.png"
    cmd = [
        sys.executable,
        str(script),
        "--render",
        str(out),
        "--size",
        str(size),
        "--samples",
        str(samples),
        "--lon",
        str(lon),
        "--lat",
        str(lat),
        "--exaggeration",
        str(exaggeration),
        "--zoom",
        str(zoom),
        "--materials",
        str(int(materials)),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0 or not out.exists():
        tail = (proc.stderr or proc.stdout)[-2000:]
        raise RuntimeError(f"Blender render failed (exit {proc.returncode}):\n{tail}")
    return {"ok": True, "render": str(out)}
