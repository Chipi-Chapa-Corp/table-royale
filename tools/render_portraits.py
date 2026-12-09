import json
import math
import os
import subprocess
import bpy
from mathutils import Vector

ROOT = "/var/home/kitkat/Projects/AI/table-royale"
FIGHTERS_DIR = os.path.join(ROOT, "assets", "fighters")
OUT_DIR = os.path.join(ROOT, "web", "portraits")
os.makedirs(OUT_DIR, exist_ok=True)

import sys

ALL_IDS = [
    "wooden_table", "monobloc_chair", "drawer_cabinet", "barber_chair",
    "vintage_cabinet", "gothic_cabinet", "gothic_commode", "office_desk",
    "bar_stool", "rocking_chair", "velvet_sofa", "tufted_ottoman",
    "school_desk", "picnic_table", "tool_cart",
    "treasure_chest", "electric_stove", "folding_screen", "tool_chest",
    "wheelchair", "folding_table", "folding_chair", "folding_stool",
    "dynasty_cabinet", "step_ladder",
]
NEW_IDS = ALL_IDS[15:]
IDS = NEW_IDS if "--only-new" in sys.argv else ALL_IDS

for fid in IDS:
    glb = os.path.join(FIGHTERS_DIR, fid, "model.glb")
    rig_path = os.path.join(FIGHTERS_DIR, fid, "rig.json")
    if not os.path.exists(glb) or not os.path.exists(rig_path):
        continue

    rig = json.load(open(rig_path))
    part_pos = {p["id"]: p["initial_pos"] for p in rig["parts"]}

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 28
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.render.resolution_x = 400
    scene.render.resolution_y = 400
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"

    bpy.ops.import_scene.gltf(filepath=glb)
    bpy.context.view_layer.update()

    # Re-assemble each part at its exact rig.json initial_pos (glTF Y-up -> Blender Z-up: (x, -z, y))
    for obj in list(scene.objects):
        if obj.type == "MESH":
            base_name = obj.name.split(".")[0]
            if base_name in part_pos:
                px, py, pz = part_pos[base_name]
                obj.location = Vector((px, -pz, py))
    bpy.context.view_layer.update()

    meshes = [o for o in scene.objects if o.type == "MESH"]
    if not meshes:
        continue

    min_v = Vector((1e9, 1e9, 1e9))
    max_v = Vector((-1e9, -1e9, -1e9))
    for obj in meshes:
        for corner in obj.bound_box:
            w = obj.matrix_world @ Vector(corner)
            min_v.x = min(min_v.x, w.x)
            min_v.y = min(min_v.y, w.y)
            min_v.z = min(min_v.z, w.z)
            max_v.x = max(max_v.x, w.x)
            max_v.y = max(max_v.y, w.y)
            max_v.z = max(max_v.z, w.z)

    center = (min_v + max_v) * 0.5
    size = max_v - min_v
    radius = (size.length * 0.5)

    world = bpy.data.worlds.new("Studio")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.18, 0.19, 0.22, 1.0)
        bg.inputs[1].default_value = 0.95

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 65.0
    cam = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    dist = radius * 3.85
    az = math.radians(-30.0)
    el = math.radians(18.0)
    cam_pos = center + Vector((
        dist * math.cos(el) * math.sin(az),
        -dist * math.cos(el) * math.cos(az),
        dist * math.sin(el) + radius * 0.05,
    ))
    cam.location = cam_pos
    cam.rotation_euler = (center - cam_pos).normalized().to_track_quat("-Z", "Y").to_euler()

    def add_area(name, loc, energy, sz, col):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy
        ld.size = sz
        ld.color = col
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = (center - Vector(loc)).normalized().to_track_quat("-Z", "Y").to_euler()

    add_area("Key", center + Vector((dist * 0.65, -dist * 0.85, dist * 0.95)), 260 * radius * radius, radius * 1.8, (1.0, 0.96, 0.90))
    add_area("Fill", center + Vector((-dist * 0.95, -dist * 0.45, dist * 0.55)), 110 * radius * radius, radius * 2.4, (0.84, 0.91, 1.0))
    add_area("Rim", center + Vector((dist * 0.25, dist * 0.95, dist * 0.80)), 150 * radius * radius, radius * 1.6, (1.0, 0.88, 0.72))

    png_path = os.path.join(OUT_DIR, f"{fid}.png")
    webp_path = os.path.join(OUT_DIR, f"{fid}.webp")
    scene.render.filepath = png_path
    bpy.ops.render.render(write_still=True)

    subprocess.run(
        ["magick", png_path, "-trim", "+repage", "-resize", "300x300", "-gravity", "center",
         "-background", "none", "-extent", "320x320", "-quality", "86", webp_path],
        check=True,
    )
    os.remove(png_path)
    print(f"Rendered {fid}.webp ({os.path.getsize(webp_path) / 1024:.1f} KB)")
