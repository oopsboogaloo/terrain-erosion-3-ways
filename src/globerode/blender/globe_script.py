"""Blender globe scene for a globerode run (DESIGN §12.3, SPEC §12.1).

This file is a template: globerode writes a copy into each run directory as
``blender_globe.py`` with SETTINGS filled in. It does not import globerode,
so it runs in any Blender 5.0+:

    blender -b -P blender_globe.py -- --render globe.png      # Blender app
    python blender_globe.py --render globe.png                # bpy module
    (or run its contents through the Blender MCP)

Without --render it only builds the scene (and saves it with --save).

Scene: a radius-1 UV sphere displaced by the height EXR (Cycles adaptive
subdivision for renders, a Displace modifier for the viewport), the run's
baked colour and roughness maps (or, without them, a hypsometric colour ramp
with rivers), sea at sea level (same surface), a sun and a camera.

Materials: when the run has material (splat) maps, each material named in the
colour rules gets a node group ``globerode_<name>`` (inputs Tint, Roughness,
Position; outputs Color, Roughness, Height). The groups are mixed by the splat
maps into one Principled BSDF; where no material covers, the baked colour and
roughness show. The starter groups keep the baked colour and add procedural
detail and bump. To use a real material, replace the inside of its group
(e.g. with image textures) and keep the sockets. ``--materials 0`` turns the
mixing off.
"""

import json
import math
import os
import sys

import bpy

SETTINGS: dict = {}  # globerode replaces this line with the run's settings

HERE = os.path.dirname(os.path.abspath(__file__))


def _path(rel):
    return rel if rel is None or os.path.isabs(rel) else os.path.join(HERE, rel)


def _args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    opts = {
        "render": None,
        "save": None,
        "size": 1024,
        "samples": 32,
        "lon": 0.0,
        "lat": 20.0,
        "exaggeration": 0.0,  # 0 = keep SETTINGS
        "materials": 1,  # 0 = baked colour only, no material mixing
        "zoom": 1.0,  # 2 = the camera sees half as much of the globe
    }
    i = 0
    while i < len(argv):
        key = argv[i].lstrip("-")
        if key in opts and i + 1 < len(argv):
            val = argv[i + 1]
            opts[key] = type(opts[key])(val) if opts[key] is not None else val
            i += 2
        else:
            i += 1
    return opts


def _linear(srgb):
    """sRGB display colour -> linear RGBA."""
    out = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb]
    return (*out, 1.0)


def _image(path, colorspace="Non-Color"):
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = colorspace
    return img


def _lonlat_uv(nodes, links):
    """Object coords -> (u, v) equirect coords: u = lon/2pi + 0.5, v = lat/pi + 0.5."""
    tc = nodes.new("ShaderNodeTexCoord")
    norm = nodes.new("ShaderNodeVectorMath")
    norm.operation = "NORMALIZE"
    links.new(tc.outputs["Object"], norm.inputs[0])
    sep = nodes.new("ShaderNodeSeparateXYZ")
    links.new(norm.outputs["Vector"], sep.inputs[0])
    lon = nodes.new("ShaderNodeMath")
    lon.operation = "ARCTAN2"
    links.new(sep.outputs["Y"], lon.inputs[0])
    links.new(sep.outputs["X"], lon.inputs[1])
    u = nodes.new("ShaderNodeMath")
    u.operation = "MULTIPLY_ADD"
    links.new(lon.outputs[0], u.inputs[0])
    u.inputs[1].default_value = 1.0 / (2.0 * math.pi)
    u.inputs[2].default_value = 0.5
    lat = nodes.new("ShaderNodeMath")
    lat.operation = "ARCSINE"
    links.new(sep.outputs["Z"], lat.inputs[0])
    v = nodes.new("ShaderNodeMath")
    v.operation = "MULTIPLY_ADD"
    links.new(lat.outputs[0], v.inputs[0])
    v.inputs[1].default_value = 1.0 / math.pi
    v.inputs[2].default_value = 0.5
    comb = nodes.new("ShaderNodeCombineXYZ")
    links.new(u.outputs[0], comb.inputs["X"])
    links.new(v.outputs[0], comb.inputs["Y"])
    return comb.outputs["Vector"]


# Starter look per material name: noise scale (features per globe radius),
# noise detail, colour variation (+-), bump height (0..1). Others get "default".
MATERIAL_PRESETS = {
    "rock": (300.0, 8.0, 0.30, 1.0),
    "vegetation": (500.0, 6.0, 0.22, 0.5),
    "sand": (700.0, 3.0, 0.08, 0.15),
    "snow": (250.0, 4.0, 0.04, 0.2),
    "water": (0.0, 0.0, 0.0, 0.0),
    "default": (400.0, 5.0, 0.15, 0.4),
}
BUMP_DISTANCE = 0.0015  # globe radii, for a material height of 1


def _material_group(name):
    """Node group for one material: Tint, Roughness, Position -> Color, Roughness, Height."""
    scale, detail, variation, bump = MATERIAL_PRESETS.get(name, MATERIAL_PRESETS["default"])
    group = bpy.data.node_groups.new("globerode_" + name, "ShaderNodeTree")
    iface = group.interface
    iface.new_socket("Tint", in_out="INPUT", socket_type="NodeSocketColor")
    iface.new_socket("Roughness", in_out="INPUT", socket_type="NodeSocketFloat")
    iface.new_socket("Position", in_out="INPUT", socket_type="NodeSocketVector")
    iface.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor")
    iface.new_socket("Roughness", in_out="OUTPUT", socket_type="NodeSocketFloat")
    iface.new_socket("Height", in_out="OUTPUT", socket_type="NodeSocketFloat")
    nodes, links = group.nodes, group.links
    gin = nodes.new("NodeGroupInput")
    gout = nodes.new("NodeGroupOutput")
    links.new(gin.outputs["Roughness"], gout.inputs["Roughness"])
    if scale <= 0:  # smooth material: baked colour, no detail
        links.new(gin.outputs["Tint"], gout.inputs["Color"])
        return group
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = detail
    links.new(gin.outputs["Position"], noise.inputs["Vector"])
    gain = nodes.new("ShaderNodeMapRange")  # noise 0..1 -> brightness 1 -+ variation
    gain.inputs["To Min"].default_value = 1.0 - variation
    gain.inputs["To Max"].default_value = 1.0 + variation
    links.new(noise.outputs[0], gain.inputs["Value"])
    tint = nodes.new("ShaderNodeVectorMath")
    tint.operation = "SCALE"
    links.new(gin.outputs["Tint"], tint.inputs[0])
    links.new(gain.outputs["Result"], tint.inputs["Scale"])
    links.new(tint.outputs["Vector"], gout.inputs["Color"])
    height = nodes.new("ShaderNodeMath")
    height.operation = "MULTIPLY"
    height.inputs[1].default_value = bump
    links.new(noise.outputs[0], height.inputs[0])
    links.new(height.outputs[0], gout.inputs["Height"])
    return group


def _mix_materials(nodes, links, s, uv, baked_colour, baked_roughness, bsdf):
    """Mix the material groups by the splat maps into the BSDF.

    colour = baked * (1 - sum of coverages) + sum of coverage * material colour,
    and the same for roughness; height (for bump) has no baked part.
    """
    tc = nodes.new("ShaderNodeTexCoord")
    channels = {}  # splat file -> Separate Color node
    colour = rough = height = total = None
    for name, where in s["materials"].items():
        if where["file"] not in channels:
            img = nodes.new("ShaderNodeTexImage")
            img.image = _image(_path(where["file"]))
            img.interpolation = "Linear"
            img.extension = "REPEAT"
            links.new(uv, img.inputs["Vector"])
            sep = nodes.new("ShaderNodeSeparateColor")
            links.new(img.outputs["Color"], sep.inputs[0])
            channels[where["file"]] = sep
        cover = channels[where["file"]].outputs["RGB".index(where["channel"])]
        grp = nodes.new("ShaderNodeGroup")
        grp.node_tree = _material_group(name)
        grp.name = grp.label = name
        links.new(baked_colour, grp.inputs["Tint"])
        links.new(baked_roughness, grp.inputs["Roughness"])
        links.new(tc.outputs["Object"], grp.inputs["Position"])

        part = nodes.new("ShaderNodeVectorMath")
        part.operation = "SCALE"
        links.new(grp.outputs["Color"], part.inputs[0])
        links.new(cover, part.inputs["Scale"])
        if colour is None:
            colour = part.outputs["Vector"]
        else:
            add = nodes.new("ShaderNodeVectorMath")
            links.new(colour, add.inputs[0])
            links.new(part.outputs["Vector"], add.inputs[1])
            colour = add.outputs["Vector"]

        def accumulate(value, cover, so_far):
            node = nodes.new("ShaderNodeMath")
            node.operation = "MULTIPLY_ADD"  # value * cover + so_far
            links.new(value, node.inputs[0])
            links.new(cover, node.inputs[1])
            if so_far is None:
                node.inputs[2].default_value = 0.0
            else:
                links.new(so_far, node.inputs[2])
            return node.outputs[0]

        rough = accumulate(grp.outputs["Roughness"], cover, rough)
        height = accumulate(grp.outputs["Height"], cover, height)
        if total is None:
            total = cover
        else:
            both = nodes.new("ShaderNodeMath")
            links.new(total, both.inputs[0])
            links.new(cover, both.inputs[1])
            total = both.outputs[0]

    # Coverages are rounded to 8 bits one by one, so their sum can pass 1 by a
    # few 255ths: scale the material parts back so the weights sum to 1 at most.
    over = nodes.new("ShaderNodeMath")
    over.operation = "MAXIMUM"
    over.inputs[1].default_value = 1.0
    links.new(total, over.inputs[0])
    norm = nodes.new("ShaderNodeMath")
    norm.operation = "DIVIDE"
    norm.inputs[0].default_value = 1.0
    links.new(over.outputs[0], norm.inputs[1])
    scaled = nodes.new("ShaderNodeVectorMath")
    scaled.operation = "SCALE"
    links.new(colour, scaled.inputs[0])
    links.new(norm.outputs[0], scaled.inputs["Scale"])
    colour = scaled.outputs["Vector"]
    for_rough = nodes.new("ShaderNodeMath")
    for_rough.operation = "MULTIPLY"
    links.new(rough, for_rough.inputs[0])
    links.new(norm.outputs[0], for_rough.inputs[1])
    rough = for_rough.outputs[0]
    for_height = nodes.new("ShaderNodeMath")
    for_height.operation = "MULTIPLY"
    links.new(height, for_height.inputs[0])
    links.new(norm.outputs[0], for_height.inputs[1])
    height = for_height.outputs[0]

    rest = nodes.new("ShaderNodeMath")  # share left to the baked maps
    rest.operation = "SUBTRACT"
    rest.use_clamp = True
    rest.inputs[0].default_value = 1.0
    links.new(total, rest.inputs[1])
    base = nodes.new("ShaderNodeVectorMath")
    base.operation = "SCALE"
    links.new(baked_colour, base.inputs[0])
    links.new(rest.outputs[0], base.inputs["Scale"])
    final = nodes.new("ShaderNodeVectorMath")
    links.new(base.outputs["Vector"], final.inputs[0])
    links.new(colour, final.inputs[1])
    links.new(final.outputs["Vector"], bsdf.inputs["Base Color"])
    final_rough = nodes.new("ShaderNodeMath")
    final_rough.operation = "MULTIPLY_ADD"
    links.new(baked_roughness, final_rough.inputs[0])
    links.new(rest.outputs[0], final_rough.inputs[1])
    links.new(rough, final_rough.inputs[2])
    links.new(final_rough.outputs[0], bsdf.inputs["Roughness"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = BUMP_DISTANCE
    links.new(height, bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])


def _land_material(s):
    mat = bpy.data.materials.new("globerode_land")
    mat.use_nodes = True
    mat.displacement_method = "DISPLACEMENT"
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    links.new(bsdf.outputs[0], out.inputs["Surface"])
    uv = _lonlat_uv(nodes, links)

    tex = nodes.new("ShaderNodeTexImage")
    tex.image = _image(_path(s["height_exr"]))
    tex.interpolation = "Cubic"
    tex.extension = "REPEAT"
    links.new(uv, tex.inputs["Vector"])

    # The sea is the same surface held at sea level (heights below 0 clamped)
    # and coloured as water, so land and sea can never cross. A separate sea
    # sphere z-fought with low coastal land at small exaggeration.
    above = nodes.new("ShaderNodeMath")
    above.operation = "MAXIMUM"
    above.inputs[1].default_value = 0.0
    links.new(tex.outputs["Color"], above.inputs[0])
    disp = nodes.new("ShaderNodeDisplacement")
    disp.inputs["Midlevel"].default_value = 0.0
    disp.inputs["Scale"].default_value = s["exaggeration"] / s["radius_m"]
    links.new(above.outputs[0], disp.inputs["Height"])
    links.new(disp.outputs[0], out.inputs["Displacement"])

    if s.get("colour_png"):
        # Baked colour map from the texture rules (sea and rivers included).
        col = nodes.new("ShaderNodeTexImage")
        col.image = _image(_path(s["colour_png"]), "sRGB")
        col.interpolation = "Cubic"
        col.extension = "REPEAT"
        links.new(uv, col.inputs["Vector"])
        links.new(col.outputs["Color"], bsdf.inputs["Base Color"])
        if s.get("roughness_png"):
            rgh = nodes.new("ShaderNodeTexImage")
            rgh.image = _image(_path(s["roughness_png"]))
            rgh.interpolation = "Linear"
            rgh.extension = "REPEAT"
            links.new(uv, rgh.inputs["Vector"])
            links.new(rgh.outputs["Color"], bsdf.inputs["Roughness"])
            if s.get("materials"):
                _mix_materials(
                    nodes, links, s, uv, col.outputs["Color"], rgh.outputs["Color"], bsdf
                )
        return mat, tex.image

    rng = nodes.new("ShaderNodeMapRange")
    rng.inputs["From Min"].default_value = 0.0
    rng.inputs["From Max"].default_value = max(s["max_height_m"], 1.0)
    links.new(tex.outputs["Color"], rng.inputs["Value"])
    ramp = nodes.new("ShaderNodeValToRGB")
    els = ramp.color_ramp.elements
    # Display (sRGB) colours, converted to the linear values Blender works in.
    stops = [
        (pos, _linear(rgb))
        for pos, rgb in [
            (0.0, (0.35, 0.55, 0.30)),
            (0.08, (0.55, 0.62, 0.35)),
            (0.25, (0.70, 0.62, 0.42)),
            (0.5, (0.58, 0.45, 0.35)),
            (0.75, (0.88, 0.88, 0.88)),
            (1.0, (1.0, 1.0, 1.0)),
        ]
    ]
    els[0].position, els[0].color = stops[0]
    els[1].position, els[1].color = stops[-1]
    for pos, col in stops[1:-1]:
        e = els.new(pos)
        e.color = col
    links.new(rng.outputs["Result"], ramp.inputs["Fac"])
    color = ramp.outputs["Color"]

    if s.get("rivers_png"):
        riv = nodes.new("ShaderNodeTexImage")
        riv.image = _image(_path(s["rivers_png"]))
        riv.interpolation = "Linear"
        links.new(uv, riv.inputs["Vector"])
        mix = nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        links.new(riv.outputs["Color"], mix.inputs["Factor"])
        links.new(color, mix.inputs["A"])
        mix.inputs["B"].default_value = _linear((0.25, 0.45, 0.75))
        color = mix.outputs["Result"]

    is_sea = nodes.new("ShaderNodeMath")
    is_sea.operation = "LESS_THAN"
    is_sea.inputs[1].default_value = 0.0
    links.new(tex.outputs["Color"], is_sea.inputs[0])
    sea_mix = nodes.new("ShaderNodeMix")
    sea_mix.data_type = "RGBA"
    links.new(is_sea.outputs[0], sea_mix.inputs["Factor"])
    links.new(color, sea_mix.inputs["A"])
    sea_mix.inputs["B"].default_value = _linear((0.10, 0.22, 0.42))
    links.new(sea_mix.outputs["Result"], bsdf.inputs["Base Color"])
    rough = nodes.new("ShaderNodeMapRange")  # land 0.85, sea 0.25
    rough.inputs["To Min"].default_value = 0.85
    rough.inputs["To Max"].default_value = 0.25
    links.new(is_sea.outputs[0], rough.inputs["Value"])
    links.new(rough.outputs["Result"], bsdf.inputs["Roughness"])
    return mat, tex.image


def build_scene(s):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.view_settings.view_transform = "Standard"  # keep the colour ramp's colours
    world = bpy.data.worlds.new("globerode_world")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    scene.world = world

    bpy.ops.mesh.primitive_uv_sphere_add(segments=256, ring_count=128, radius=1.0)
    globe = bpy.context.active_object
    globe.name = "globe"
    bpy.ops.object.shade_smooth()
    mat, img = _land_material(s)
    globe.data.materials.append(mat)

    # Viewport preview: Displace modifier along normals (not used in renders).
    tex = bpy.data.textures.new("globerode_height", type="IMAGE")
    tex.image = img
    tex.extension = "REPEAT"
    disp = globe.modifiers.new("preview_displace", "DISPLACE")
    disp.texture = tex
    disp.texture_coords = "UV"
    disp.mid_level = 0.0
    disp.strength = s["exaggeration"] / s["radius_m"]  # (sea floor shows in the viewport only)
    disp.show_render = False

    # Render: adaptive subdivision + true displacement in the material.
    sub = globe.modifiers.new("adaptive", "SUBSURF")
    sub.subdivision_type = "SIMPLE"
    sub.use_adaptive_subdivision = True
    sub.adaptive_space = "PIXEL"
    sub.adaptive_pixel_size = 1.0
    sub.levels = 0
    sub.show_viewport = False

    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = 2.5
    sun_obj = bpy.data.objects.new("sun", sun)
    scene.collection.objects.link(sun_obj)

    cam = bpy.data.cameras.new("camera")
    cam.type = "ORTHO"
    cam.ortho_scale = 2.5 / s.get("zoom", 1.0)  # the globe (diameter 2) fills 80% of the frame
    cam_obj = bpy.data.objects.new("camera", cam)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj, sun_obj


def aim(cam_obj, sun_obj, lon_deg, lat_deg):
    lo, la = math.radians(lon_deg), math.radians(lat_deg)
    d = (math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la))
    cam_obj.location = tuple(4.0 * x for x in d)
    look = cam_obj.location.to_track_quat("Z", "Y")  # camera looks along -Z
    cam_obj.rotation_euler = look.to_euler()
    sun_obj.rotation_euler = (
        (cam_obj.location + type(cam_obj.location)((0.0, 0.0, 1.5)))
        .to_track_quat("Z", "Y")
        .to_euler()
    )


def render(path, size, samples):
    scene = bpy.context.scene
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.cycles.samples = samples
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def main():
    opts = _args()
    settings = dict(SETTINGS)
    if opts["exaggeration"] > 0:
        settings["exaggeration"] = opts["exaggeration"]
    if not opts["materials"]:
        settings["materials"] = None
    if opts["zoom"] > 0:
        settings["zoom"] = opts["zoom"]
    cam, sun = build_scene(settings)
    aim(cam, sun, opts["lon"], opts["lat"])
    if opts["save"]:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(opts["save"]))
    if opts["render"]:
        render(os.path.abspath(opts["render"]), opts["size"], opts["samples"])
    print(json.dumps({"ok": True, "render": opts["render"], "save": opts["save"]}))


if __name__ == "__main__":
    main()
