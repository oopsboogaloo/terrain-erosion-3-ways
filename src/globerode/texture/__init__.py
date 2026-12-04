"""Texture maps derived from the terrain (SPEC §12.2, DESIGN §9.4).

``write_textures`` is the pipeline stage: it builds the attribute maps,
writes them, runs the colour rules and writes the colour map, the roughness
map and the material (splat) maps. ``recolour`` re-runs only the rules on a
finished run, from the attribute maps it wrote.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from globerode.config import Config, ConfigError, TextureConfig, curvature_map_name
from globerode.export import read_exr, write_exr, write_mask_png16
from globerode.fields import Fields
from globerode.grid import Grid
from globerode.resample import cube_to_equirect
from globerode.texture.attributes import curvature, slope_aspect_equirect, surface_gradient
from globerode.texture.colour import apply_rules

SPLAT_CHANNELS = 3  # materials per splat file: RGB only, no alpha (D37)


@dataclass
class TextureOutputs:
    paths: list[Path] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)  # for metadata.json
    colour: np.ndarray | None = None  # (h, w, 3) uint8 sRGB, for previews
    colour_file: str | None = None
    roughness_file: str | None = None


def attribute_maps(
    grid: Grid,
    fields: Fields,
    height_eq: np.ndarray,
    land_out: np.ndarray,
    erosion_maps: dict[str, np.ndarray],
    cfg: Config,
) -> dict[str, np.ndarray]:
    """Every map the colour rules can read, as float32 equirect images (see config.BASE_MAPS)."""
    width = cfg.resolution.output_width
    h = width // 2
    # Slopes and curvature describe the visible surface: the sea is flat at sea level.
    surface = np.where(fields["land"], fields["height"], 0.0)
    maps: dict[str, np.ndarray] = {"height": height_eq}
    maps["slope"], maps["aspect"] = slope_aspect_equirect(
        grid, surface_gradient(grid, surface), width
    )
    scales = cfg.texture.curvature_km
    for km, values in zip(
        scales, curvature(grid, surface, [s * 1000.0 for s in scales]), strict=True
    ):
        maps[curvature_map_name(km)] = cube_to_equirect(grid, values, width)
    dist_km = cube_to_equirect(grid, fields["coast_dist"], width) / np.float32(1000.0)
    # Same sign as the exported (re-locked) coast.
    maps["coast_distance"] = np.where(land_out, np.maximum(dist_km, 0.0), np.minimum(dist_km, 0.0))
    if "deposition" in fields and erosion_maps:
        dep = cube_to_equirect(grid, fields["deposition"], width)
        maps["deposition"] = np.where(land_out, np.maximum(dep, 0.0), 0.0).astype(np.float32)
    maps.update(erosion_maps)
    lat = (90.0 - (np.arange(h, dtype=np.float32) + 0.5) / h * 180.0)[:, None]
    maps["latitude"] = np.broadcast_to(lat, (h, width))
    maps["abs_latitude"] = np.broadcast_to(np.abs(lat), (h, width))
    return maps


def write_textures(
    out_dir: Path,
    grid: Grid,
    fields: Fields,
    height_eq: np.ndarray,
    land_out: np.ndarray,
    erosion_maps: dict[str, np.ndarray],
    cfg: Config,
) -> TextureOutputs:
    """Write attribute, colour, roughness and splat maps into ``out_dir``.

    ``erosion_maps`` holds ``flow`` (0..1), ``rivers`` (0/1) and ``erosion``
    (m) at output size, or is empty when erosion did not run.
    """
    out = TextureOutputs()
    maps = attribute_maps(grid, fields, height_eq, land_out, erosion_maps, cfg)
    info: dict[str, Any] = {}

    out.paths.append(write_mask_png16(out_dir / "slope.png", maps["slope"] / 90.0))
    out.paths.append(write_mask_png16(out_dir / "aspect.png", maps["aspect"] / 360.0))
    info["slope"] = {"file": "slope.png", "degrees_range": [0.0, 90.0]}
    info["aspect"] = {"file": "aspect.png", "degrees_range": [0.0, 360.0]}
    info["curvature"] = {}
    for km in cfg.texture.curvature_km:
        name = curvature_map_name(km)
        span = max(float(np.abs(maps[name]).max()), 1e-6)
        out.paths.append(write_mask_png16(out_dir / f"{name}.png", 0.5 + maps[name] / (2 * span)))
        info["curvature"][name] = {"file": f"{name}.png", "metres_range": [-span, span]}
    write_exr(out_dir / "coast_distance.exr", maps["coast_distance"])
    out.paths.append(out_dir / "coast_distance.exr")
    # Distances stop at the furthest any stage or rule of this run needed.
    info["coast_distance"] = {
        "file": "coast_distance.exr",
        "max_km": float(np.abs(maps["coast_distance"]).max()),
    }
    if "deposition" in maps:
        dmax = max(float(maps["deposition"].max()), 1e-9)
        out.paths.append(
            write_mask_png16(out_dir / "mask_deposition.png", maps["deposition"] / dmax)
        )
        info["deposition"] = {"file": "mask_deposition.png", "max_depth_m": dmax}

    colour, colour_info = write_colour_maps(out_dir, cfg.texture, maps, land_out)
    out.paths += [out_dir / f for f in colour_info.pop("files")]
    out.colour, out.colour_file, out.roughness_file = colour, "colour.png", "roughness.png"
    out.info = info | colour_info
    return out


def write_colour_maps(
    out_dir: Path, texture: TextureConfig, maps: Mapping[str, np.ndarray], land_out: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run the rules and write colour, roughness and splat maps.

    Returns the colour image and the metadata entries (plus ``files``, the names written).
    """
    result = apply_rules(texture, maps, land_out)
    Image.fromarray(result.colour, mode="RGB").save(out_dir / "colour.png")
    Image.fromarray(result.roughness).save(out_dir / "roughness.png")
    info: dict[str, Any] = {
        "files": ["colour.png", "roughness.png"],
        "colour": {"file": "colour.png", "colour_space": "sRGB"},
        "roughness": {"file": "roughness.png"},
        "materials": {},
        "skipped_rules": result.skipped,
    }
    for first in range(0, len(result.materials), SPLAT_CHANNELS):
        names = result.materials[first : first + SPLAT_CHANNELS]
        rgb = np.zeros((*land_out.shape, 3), dtype=np.uint8)
        rgb[..., : len(names)] = result.coverage[..., first : first + len(names)]
        file = f"splat_{first // SPLAT_CHANNELS + 1}.png"
        Image.fromarray(rgb, mode="RGB").save(out_dir / file)
        info["files"].append(file)
        for k, name in enumerate(names):
            info["materials"][name] = {"file": file, "channel": "RGB"[k]}
    return result.colour, info


# --- recolour an existing run ---------------------------------------------------------------


def _png01(path: Path) -> np.ndarray:
    """A 16-bit (or 8-bit) grey PNG as float32 in 0..1."""
    img = np.asarray(Image.open(path))
    out: np.ndarray = img.astype(np.float32) / np.float32(
        65535.0 if img.dtype == np.uint16 else 255.0
    )
    return out


def load_maps(run_dir: Path, metadata: dict[str, Any]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Rebuild the rule maps of a finished run from its output files; also the land mask.

    Values come back from 16-bit files, so they match the run's own to about
    1 part in 65 000 of each map's range.
    """
    out_dir = run_dir / "outputs"
    tex, masks = metadata.get("texture") or {}, metadata.get("masks") or {}
    needed = [out_dir / "height_m.exr", out_dir / "slope.png", out_dir / "coast_distance.exr"]
    for path in needed:
        if not path.exists():
            raise ConfigError(
                f"{path} not found: recolour needs a run made with texture maps and exr32 output"
            )
    land = np.asarray(Image.open(out_dir / "mask_land.png")) > 0
    h, w = land.shape
    maps: dict[str, np.ndarray] = {
        "height": read_exr(out_dir / "height_m.exr"),
        "slope": _png01(out_dir / "slope.png") * np.float32(90.0),
        "aspect": _png01(out_dir / "aspect.png") * np.float32(360.0),
        "coast_distance": read_exr(out_dir / "coast_distance.exr"),
    }
    for name, entry in tex.get("curvature", {}).items():
        span = np.float32(entry["metres_range"][1])
        if not re.fullmatch(r"curvature_[0-9.]+km", name):
            raise ConfigError(f"{run_dir / 'metadata.json'}: bad curvature map name {name!r}")
        # The file name comes from the map name, never from the metadata's own path.
        maps[name] = (_png01(out_dir / f"{name}.png") - np.float32(0.5)) * 2 * span
    if "deposition" in tex:
        maps["deposition"] = _png01(out_dir / "mask_deposition.png") * np.float32(
            tex["deposition"]["max_depth_m"]
        )
    if "erosion" in masks:
        maps["flow"] = _png01(out_dir / "mask_flow.png")
        maps["rivers"] = _png01(out_dir / "mask_rivers.png")
        maps["erosion"] = _png01(out_dir / "mask_erosion.png") * np.float32(
            masks["erosion"]["max_depth_m"]
        )
    lat = (90.0 - (np.arange(h, dtype=np.float32) + 0.5) / h * 180.0)[:, None]
    maps["latitude"] = np.broadcast_to(lat, (h, w))
    maps["abs_latitude"] = np.broadcast_to(np.abs(lat), (h, w))
    return maps, land


def recolour(run_dir: Path, texture: TextureConfig) -> tuple[np.ndarray, dict[str, Any]]:
    """Re-run only the colour rules of a finished run with new texture settings.

    Rewrites colour, roughness and splat maps and the ``texture`` entries of
    ``metadata.json``. The attribute maps are reused, so ``curvature_km``
    must be the run's own. Returns the colour image and the new entries.
    """
    meta_path = run_dir / "metadata.json"
    if not meta_path.exists():
        raise ConfigError(f"{meta_path} not found")
    metadata = json.loads(meta_path.read_text())
    maps, land = load_maps(run_dir, metadata)
    have = set(metadata["texture"].get("curvature", {}))
    want = {curvature_map_name(s) for s in texture.curvature_km}
    if want != have:
        raise ConfigError(
            f"texture.curvature_km differs from the run's ({', '.join(sorted(have))}); "
            "curvature maps are made by `globerode run`"
        )
    reach = metadata["texture"].get("coast_distance", {}).get("max_km")
    if reach is not None and texture.coast_distance_reach_km() > reach + 1.0:
        raise ConfigError(
            f"a rule reads coast_distance up to {texture.coast_distance_reach_km():g} km but "
            f"the run measured it only to {reach:.0f} km; this needs a new `globerode run`"
        )
    out_dir = run_dir / "outputs"
    for old in out_dir.glob("splat_*.png"):
        old.unlink()
    colour, info = write_colour_maps(out_dir, texture, maps, land)
    files = info.pop("files")
    metadata["texture"] |= info
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    # Keep summary.json's output list in step when the number of splat files changes.
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        kept = [
            o for o in summary.get("outputs", []) if not re.fullmatch(r"outputs/splat_\d+\.png", o)
        ]
        summary["outputs"] = kept + [f"outputs/{f}" for f in files if f"outputs/{f}" not in kept]
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return colour, info
