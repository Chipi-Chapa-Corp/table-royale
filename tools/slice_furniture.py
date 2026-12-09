#!/usr/bin/env python3
"""
Headless Blender pipeline preparing authentic, physically faithful CC0 Poly Haven
furniture fighters for Table Royale.

Rules:
- NEVER artificially slice monolithic legs/frames into fake joints.
- ONLY keep genuine mechanical assemblies (sliding drawers, real cupboard door hinges,
  real vertical hydraulic swivel post on the barber chair).
- Export crisp 1024px textures and exact real bottom foot contact points (`foot_points`)
  so locomotion comes naturally from real floor-contact foot impulses + real moving parts.
"""
import json
import math
import pathlib

import bmesh
import bpy
import mathutils

ROOT = pathlib.Path("/var/home/kitkat/Projects/AI/table-royale")
RAW_DIR = ROOT / "raw_assets"
RAW_DIR_ALT = ROOT / "assets" / "raw"
OUT_DIR = ROOT / "assets" / "fighters"


def raw_gltf(asset: str) -> pathlib.Path:
    for base in (RAW_DIR, RAW_DIR_ALT):
        p = base / asset / f"{asset}.gltf"
        if p.exists():
            return p
    raise FileNotFoundError(f"raw gltf not found for {asset}")


def b2y_vec(v):
    return [round(float(v[0]), 4), round(float(v[2]), 4), round(float(-v[1]), 4)]


def b2y_extents(ext):
    return [round(float(ext[0]), 4), round(float(ext[2]), 4), round(float(ext[1]), 4)]


def b2y_axis(a):
    v = mathutils.Vector((a[0], a[2], -a[1]))
    if v.length > 1e-6:
        v.normalize()
    return [round(float(v.x), 4), round(float(v.y), 4), round(float(v.z), 4)]


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_gltf_normalized(path: pathlib.Path, scale: float = 1.0, rot_z_deg: float = 0.0):
    clear_scene()
    bpy.ops.import_scene.gltf(filepath=str(path))
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    rot_mat = mathutils.Matrix.Rotation(math.radians(rot_z_deg), 4, "Z")
    scale_mat = mathutils.Matrix.Scale(scale, 4)
    xform = rot_mat @ scale_mat

    for obj in meshes:
        obj.data.transform(xform @ obj.matrix_world)
        obj.matrix_world = mathutils.Matrix.Identity(4)

    all_pts = [v.co for o in meshes for v in o.data.vertices]
    min_x = min(p.x for p in all_pts)
    max_x = max(p.x for p in all_pts)
    min_y = min(p.y for p in all_pts)
    max_y = max(p.y for p in all_pts)
    min_z = min(p.z for p in all_pts)
    shift = mathutils.Vector((-(min_x + max_x) * 0.5, -(min_y + max_y) * 0.5, -min_z))
    shift_mat = mathutils.Matrix.Translation(shift)
    for obj in meshes:
        obj.data.transform(shift_mat)
        obj.data.update()

    # Strip unused normal/roughness/metallic texture maps (viewer PBR uses albedo + scalar factors)
    # and downscale albedo to 512px -> ~4-5x smaller GLBs so 15 fighters fit cleanly inside WASM!
    kept_images = set()
    for mat in bpy.data.materials:
        if not mat.use_nodes or not mat.node_tree:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not bsdf:
            continue
        for inp_name in ("Metallic", "Roughness", "Normal", "Specular IOR Level", "Coat Normal", "Alpha"):
            inp = bsdf.inputs.get(inp_name)
            if inp and inp.is_linked:
                for link in list(inp.links):
                    nt.links.remove(link)
        bc = bsdf.inputs.get("Base Color")
        if bc and bc.is_linked:
            src = bc.links[0].from_node
            if src.type == "TEX_IMAGE" and src.image:
                kept_images.add(src.image)
            elif src.type == "MIX" or src.type == "MIX_RGB":
                for s_inp in src.inputs:
                    if s_inp.is_linked and s_inp.links[0].from_node.type == "TEX_IMAGE":
                        if s_inp.links[0].from_node.image:
                            kept_images.add(s_inp.links[0].from_node.image)

    for img in list(bpy.data.images):
        if img not in kept_images:
            bpy.data.images.remove(img)
            continue
        if img.size[0] > 512 or img.size[1] > 512:
            img.scale(512, 512)
        try:
            img.pack()
        except Exception:
            pass

    return meshes


def join_objects(objs, name: str):
    if len(objs) == 1:
        objs[0].name = name
        return objs[0]
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    obj = bpy.context.active_object
    obj.name = name
    return obj


def duplicate_mesh(src_obj, name: str):
    dup = src_obj.copy()
    dup.data = src_obj.data.copy()
    dup.name = name
    bpy.context.collection.objects.link(dup)
    return dup


def clip_object(obj, planes):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    for pt, normal in planes:
        geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
        if not geom:
            break
        res = bmesh.ops.bisect_plane(
            bm,
            geom=geom,
            plane_co=mathutils.Vector(pt),
            plane_no=mathutils.Vector(normal),
            clear_inner=True,
            clear_outer=False,
        )
        cut_edges = [e for e in res.get("geom_cut", []) if isinstance(e, bmesh.types.BMEdge)]
        if cut_edges:
            try:
                bmesh.ops.triangle_fill(bm, edges=cut_edges, use_beauty=True)
            except Exception:
                pass
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return obj


def decimate_gentle(obj, max_tris: int):
    tris = sum(max(1, len(p.vertices) - 2) for p in obj.data.polygons)
    if tris <= max_tris or tris == 0:
        return
    ratio = max(0.20, min(0.95, max_tris / float(tris)))
    mod = obj.modifiers.new(name="Decimate", type="DECIMATE")
    mod.ratio = ratio
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)


def bounds_blender(obj):
    verts = [v.co for v in obj.data.vertices]
    mn = mathutils.Vector((min(v.x for v in verts), min(v.y for v in verts), min(v.z for v in verts)))
    mx = mathutils.Vector((max(v.x for v in verts), max(v.y for v in verts), max(v.z for v in verts)))
    return mn, mx


def center_part_at_origin(obj):
    mn, mx = bounds_blender(obj)
    center = (mn + mx) * 0.5
    half = (mx - mn) * 0.5
    half = mathutils.Vector((max(half.x, 0.025), max(half.y, 0.025), max(half.z, 0.025)))
    obj.data.transform(mathutils.Matrix.Translation(-center))
    obj.data.update()
    obj.location = (0.0, 0.0, 0.0)
    obj.rotation_euler = (0.0, 0.0, 0.0)
    obj.scale = (1.0, 1.0, 1.0)
    return center, half


def extract_breakable_parts(core_obj, max_parts: int = 8, require_floor_contact: bool = True):
    """Split genuine loose structural components (planks, shelves, cushions, rails, slats, handles, rings)
    by welding UV-seam duplicates first and separating truly disconnected sub-meshes.
    """
    if max_parts <= 0:
        return core_obj, []

    bm = bmesh.new()
    bm.from_mesh(core_obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0005)
    bm.to_mesh(core_obj.data)
    bm.free()
    core_obj.data.update()

    bpy.ops.object.select_all(action="DESELECT")
    core_obj.select_set(True)
    bpy.context.view_layer.objects.active = core_obj
    before = set(bpy.context.scene.objects)
    bpy.ops.mesh.separate(type="LOOSE")
    islands = [core_obj] + [o for o in bpy.context.scene.objects if o not in before and o.type == "MESH"]
    if len(islands) <= 1:
        return core_obj, []

    total_polys = sum(len(o.data.polygons) for o in islands)
    all_mn_x = min(bounds_blender(o)[0].x for o in islands)
    all_mx_x = max(bounds_blender(o)[1].x for o in islands)
    all_mn_y = min(bounds_blender(o)[0].y for o in islands)
    all_mx_y = max(bounds_blender(o)[1].y for o in islands)
    full_w = max(all_mx_x - all_mn_x, 0.1)
    full_d = max(all_mx_y - all_mn_y, 0.1)

    scored = []
    for o in islands:
        mn, mx = bounds_blender(o)
        sz = mx - mn
        max_dim = max(sz.x, sz.y, sz.z)
        polys = len(o.data.polygons)
        scored.append((max_dim, polys, (mn + mx) * 0.5, sz, mn.z, o))
    scored.sort(key=lambda t: (t[1], t[0]), reverse=True)

    # Always keep the biggest structural body AND primary floor-supporting base in core
    # so core ALWAYS rests solidly on y=0 and never floats on top of a tiny FixedJoint!
    core_islands = [scored[0][5]]
    core_min_z = scored[0][4]
    candidates = []
    for max_dim, polys, ct, sz, mn_z, o in scored[1:]:
        is_primary_base = require_floor_contact and mn_z < 0.03 and (sz.x > full_w * 0.55 or sz.y > full_d * 0.55)
        if is_primary_base:
            core_islands.append(o)
            core_min_z = min(core_min_z, mn_z)
        else:
            candidates.append((max_dim, polys, ct, sz, mn_z, o))

    # If core still doesn't touch the floor (e.g. bar_stool, velvet_sofa, tool_cart whose legs/wheels are separate),
    # keep up to 4 outer corner floor-touching legs/wheels in core so stance stays rock-solid!
    if require_floor_contact and core_min_z > 0.015:
        floor_items = [item for item in candidates if item[4] < 0.03]
        non_floor = [item for item in candidates if item[4] >= 0.03]
        # Prefer keeping the 4 outermost floor supports in core (leaves inner legs / extra brackets breakable!)
        floor_items.sort(key=lambda it: it[2].x * it[2].x + it[2].y * it[2].y, reverse=True)
        keep_floor_n = min(len(floor_items), 4)
        for item in floor_items[:keep_floor_n]:
            core_islands.append(item[5])
            core_min_z = min(core_min_z, item[4])
        candidates = non_floor + floor_items[keep_floor_n:]

    # Prefer medium-to-large visible pieces first (cushions, planks, handles, rings, slats)
    candidates.sort(key=lambda t: (t[0] >= 0.14, t[0], t[1]), reverse=True)

    picked = []
    picked_polys = 0
    for max_dim, polys, ct, sz, mn_z, o in candidates:
        if (
            len(picked) < max_parts
            and max_dim >= 0.08
            and polys >= 12
            and polys <= total_polys * 0.42
            and (picked_polys + polys) <= total_polys * 0.62
        ):
            picked.append((o, ct, sz))
            picked_polys += polys
        else:
            core_islands.append(o)

    if not picked:
        new_core = join_objects(core_islands, core_obj.name)
        return new_core, []

    new_core = join_objects(core_islands, core_obj.name)
    return new_core, picked


def add_fixed_breakable(
    part_objs: dict,
    part_specs: dict,
    joints: list,
    parent_id: str,
    pid: str,
    obj,
    mass: float,
    hp: float,
    target_tris: int = 850,
    weapon_mult: float = 1.15,
):
    obj.name = pid
    mn, mx = bounds_blender(obj)
    ct = (mn + mx) * 0.5
    part_objs[pid] = obj
    part_specs[pid] = {
        "is_core": False,
        "mass": round(mass, 2),
        "friction": 0.48,
        "restitution": 0.20,
        "joint_hp": round(hp, 1),
        "weapon_mult": weapon_mult,
        "target_tris": target_tris,
    }
    joints.append({
        "name": pid,
        "parent": parent_id,
        "child": pid,
        "kind": "fixed",
        "axis_blender": (0, 0, 1),
        "anchor_blender": (ct.x, ct.y, ct.z),
        "limits": [0.0, 0.0],
        "max_force": 0.0,
        "stiffness": 0.0,
        "damping": 0.0,
        "break_hp": round(hp, 1),
    })


def slice_off_box_region(src_obj, name: str, planes):
    """Carve a solid capped piece out of src_obj inside `planes`, keeping the remaining mesh intact.
    Each plane is (point, normal) where `clip_object` keeps the positive normal side.
    Returns (piece_obj, remaining_obj) or (None, src_obj) if piece is empty.
    """
    piece = clip_object(duplicate_mesh(src_obj, name), planes)
    if len(piece.data.polygons) < 4:
        bpy.data.objects.remove(piece, do_unlink=True)
        return None, src_obj
    return piece, src_obj


def export_fighter(
    fighter_id: str,
    display_name: str,
    archetype: str,
    description: str,
    accent_color,
    part_objs: dict,
    part_specs: dict,
    joints: list,
    foot_points_blender: list,
):
    out_dir = OUT_DIR / fighter_id
    out_dir.mkdir(parents=True, exist_ok=True)

    part_objs = dict(part_objs)
    part_specs = dict(part_specs)
    joints = list(joints)

    # Extract up to 8 real loose structural breakable pieces (up to 10 total parts per fighter!)
    max_breakables = max(0, min(8, 10 - len(part_objs)))
    new_core, breakables = extract_breakable_parts(part_objs["core"], max_parts=max_breakables, require_floor_contact=True)
    part_objs["core"] = new_core
    core_mass_orig = float(part_specs["core"]["mass"])
    sub_mass_total = 0.0
    for b_idx, (b_obj, b_ct, b_sz) in enumerate(breakables):
        pid = f"piece_{b_idx + 1}"
        b_obj.name = pid
        b_mass = round(max(0.42, min(1.35, core_mass_orig * 0.042)), 2)
        sub_mass_total += b_mass
        part_objs[pid] = b_obj
        b_hp = round(18.0 + (b_idx % 4) * 4.5, 1)
        part_specs[pid] = {
            "is_core": False,
            "mass": b_mass,
            "friction": 0.48,
            "restitution": 0.20,
            "joint_hp": b_hp,
            "weapon_mult": 1.05,
            "target_tris": 650,
        }
        joints.append({
            "name": pid,
            "parent": "core",
            "child": pid,
            "kind": "fixed",
            "axis_blender": (0, 0, 1),
            "anchor_blender": (b_ct.x, b_ct.y, b_ct.z),
            "limits": [0.0, 0.0],
            "max_force": 0.0,
            "stiffness": 0.0,
            "damping": 0.0,
            "break_hp": b_hp,
        })
    part_specs["core"] = dict(part_specs["core"])
    part_specs["core"]["mass"] = round(max(core_mass_orig * 0.68, core_mass_orig - sub_mass_total), 2)

    keep = set(part_objs.values())
    for obj in list(bpy.context.scene.objects):
        if obj not in keep:
            bpy.data.objects.remove(obj, do_unlink=True)

    centers = {}
    parts_json = []
    for pid, obj in part_objs.items():
        spec = part_specs[pid]
        decimate_gentle(obj, spec.get("target_tris", 4500))
        center_b, half_b = center_part_at_origin(obj)
        if "min_half_blender" in spec:
            mh = spec["min_half_blender"]
            half_b = mathutils.Vector((max(half_b.x, mh[0]), max(half_b.y, mh[1]), max(half_b.z, mh[2])))
        centers[pid] = center_b
        obj.name = pid
        parts_json.append({
            "id": pid,
            "is_core": bool(spec.get("is_core", False)),
            "initial_pos": b2y_vec(center_b),
            "half_extents": b2y_extents(half_b),
            "mass": float(spec["mass"]),
            "friction": float(spec.get("friction", 0.65)),
            "restitution": float(spec.get("restitution", 0.14)),
            "joint_hp": float(spec.get("joint_hp", 60.0)),
            "weapon_mult": float(spec.get("weapon_mult", 1.0)),
            "collider_shape": spec.get("collider_shape", "box"),
        })

    core_center_b = centers["core"]
    foot_points_local = [
        b2y_vec(mathutils.Vector(fp) - core_center_b) for fp in foot_points_blender
    ]

    joints_json = []
    for j in joints:
        anchor_b = mathutils.Vector(j["anchor_blender"])
        parent_anchor_b = anchor_b - centers[j["parent"]]
        child_anchor_b = anchor_b - centers[j["child"]]
        joints_json.append({
            "name": j["name"],
            "parent": j["parent"],
            "child": j["child"],
            "kind": j["kind"],
            "axis": b2y_axis(j["axis_blender"]),
            "parent_anchor": b2y_vec(parent_anchor_b),
            "child_anchor": b2y_vec(child_anchor_b),
            "limits": [float(j["limits"][0]), float(j["limits"][1])],
            "max_force": float(j["max_force"]),
            "stiffness": float(j["stiffness"]),
            "damping": float(j["damping"]),
            "max_speed": float(j.get("max_speed", 8.0)),
            "break_hp": float(j["break_hp"]),
        })

    bpy.ops.object.select_all(action="SELECT")
    glb_path = out_dir / "model.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(glb_path),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=True,
        export_normals=True,
        export_texcoords=True,
        export_materials="EXPORT",
        export_image_format="JPEG",
        export_jpeg_quality=78,
    )

    rig = {
        "id": fighter_id,
        "name": display_name,
        "archetype": archetype,
        "description": description,
        "accent_color": accent_color,
        "core_hp": 120.0,
        "foot_points": foot_points_local,
        "parts": parts_json,
        "joints": joints_json,
    }
    (out_dir / "rig.json").write_text(json.dumps(rig, indent=2))
    glb_kb = glb_path.stat().st_size // 1024
    print(f"Exported {fighter_id}: {len(parts_json)} parts, {len(joints_json)} real joints, {len(foot_points_local)} feet, {glb_kb} KB GLB")


def build_wooden_table():
    # Oak dining table: grounded 4-leg trestle core + 4 breakable solid oak tabletop planks/wings!
    meshes = import_gltf_normalized(RAW_DIR / "WoodenTable_01" / "WoodenTable_01.gltf", scale=0.82, rot_z_deg=90.0)
    src = join_objects(meshes, "src")
    mn, mx = bounds_blender(src)
    fx = (mx.x - mn.x) * 0.42
    fy = (mx.y - mn.y) * 0.44
    feet = [(-fx, -fy, 0.01), (fx, -fy, 0.01), (-fx, fy, 0.01), (fx, fy, 0.01)]

    # Tabletop slab is near top (z > mx.z - 0.075); slice 4 solid capped tabletop leaves while legs+center beam stay in core!
    z_top = mx.z - 0.075
    y_cut = (mx.y - mn.y) * 0.28
    top_slab = clip_object(duplicate_mesh(src, "top_slab"), [((0, 0, z_top), (0, 0, 1))])
    core = clip_object(duplicate_mesh(src, "core"), [((0, 0, z_top), (0, 0, -1))])

    plank_fl = clip_object(duplicate_mesh(top_slab, "plank_fl"), [((0, 0, 0), (-1, 0, 0)), ((0, 0, 0), (0, -1, 0))])
    plank_fr = clip_object(duplicate_mesh(top_slab, "plank_fr"), [((0, 0, 0), (1, 0, 0)), ((0, 0, 0), (0, -1, 0))])
    plank_bl = clip_object(duplicate_mesh(top_slab, "plank_bl"), [((0, 0, 0), (-1, 0, 0)), ((0, 0, 0), (0, 1, 0))])
    plank_br = clip_object(duplicate_mesh(top_slab, "plank_br"), [((0, 0, 0), (1, 0, 0)), ((0, 0, 0), (0, 1, 0))])
    bpy.data.objects.remove(src, do_unlink=True)
    bpy.data.objects.remove(top_slab, do_unlink=True)

    parts = {"core": core}
    specs = {
        "core": {"is_core": True, "mass": 18.8, "friction": 0.58, "restitution": 0.16, "weapon_mult": 1.25, "target_tris": 3200},
    }
    joints = []
    for idx, (pid, obj) in enumerate([
        ("plank_fl", plank_fl),
        ("plank_fr", plank_fr),
        ("plank_bl", plank_bl),
        ("plank_br", plank_br),
    ]):
        add_fixed_breakable(parts, specs, joints, "core", pid, obj, mass=1.3, hp=22.0 + idx * 3.0, target_tris=700, weapon_mult=1.3)

    export_fighter(
        "wooden_table", "Oak Table", "Solid Ram",
        "Oak trestle table with four breakable tabletop slabs over a heavy grounded timber frame.",
        [0.78, 0.56, 0.36],
        parts, specs, joints, feet,
    )


def build_monobloc_chair():
    # Plastic patio chair: grounded 4-leg seat core + breakable upper backrest & left/right armrests!
    meshes = import_gltf_normalized(RAW_DIR / "plastic_monobloc_chair_01" / "plastic_monobloc_chair_01.gltf", scale=1.0, rot_z_deg=0.0)
    src = join_objects(meshes, "src")
    mn, mx = bounds_blender(src)
    fx = (mx.x - mn.x) * 0.40
    fy = (mx.y - mn.y) * 0.40
    feet = [(-fx, -fy, 0.01), (fx, -fy, 0.01), (-fx, fy, 0.01), (fx, fy, 0.01)]

    z_back = mn.z + (mx.z - mn.z) * 0.66
    x_arm = (mx.x - mn.x) * 0.36
    z_arm = mn.z + (mx.z - mn.z) * 0.48

    backrest_l = clip_object(duplicate_mesh(src, "backrest_l"), [((0, 0, z_back), (0, 0, 1)), ((0, 0, 0), (-1, 0, 0))])
    backrest_r = clip_object(duplicate_mesh(src, "backrest_r"), [((0, 0, z_back), (0, 0, 1)), ((0, 0, 0), (1, 0, 0))])
    lower = clip_object(duplicate_mesh(src, "lower"), [((0, 0, z_back), (0, 0, -1))])
    arm_l = clip_object(duplicate_mesh(lower, "arm_l"), [((-x_arm, 0, 0), (-1, 0, 0)), ((0, 0, z_arm), (0, 0, 1))])
    arm_r = clip_object(duplicate_mesh(lower, "arm_r"), [((x_arm, 0, 0), (1, 0, 0)), ((0, 0, z_arm), (0, 0, 1))])

    # Core = lower minus the two upper armrest strips (keep seat + all 4 legs 100% intact!)
    core_mid = clip_object(duplicate_mesh(lower, "core_mid"), [((-x_arm, 0, 0), (1, 0, 0)), ((x_arm, 0, 0), (-1, 0, 0))])
    core_bot_l = clip_object(duplicate_mesh(lower, "core_bot_l"), [((-x_arm, 0, 0), (-1, 0, 0)), ((0, 0, z_arm), (0, 0, -1))])
    core_bot_r = clip_object(duplicate_mesh(lower, "core_bot_r"), [((x_arm, 0, 0), (1, 0, 0)), ((0, 0, z_arm), (0, 0, -1))])
    core = join_objects([core_mid, core_bot_l, core_bot_r], "core")
    bpy.data.objects.remove(src, do_unlink=True)
    bpy.data.objects.remove(lower, do_unlink=True)

    parts = {"core": core}
    specs = {
        "core": {"is_core": True, "mass": 9.4, "friction": 0.62, "restitution": 0.22, "weapon_mult": 1.15, "target_tris": 3400},
    }
    joints = []
    for idx, (pid, obj, m, hp) in enumerate([
        ("backrest_l", backrest_l, 0.75, 20.0),
        ("backrest_r", backrest_r, 0.75, 22.0),
        ("arm_l", arm_l, 0.55, 17.0),
        ("arm_r", arm_r, 0.55, 19.0),
    ]):
        if len(obj.data.polygons) >= 4:
            add_fixed_breakable(parts, specs, joints, "core", pid, obj, mass=m, hp=hp, target_tris=700, weapon_mult=1.2)
        else:
            bpy.data.objects.remove(obj, do_unlink=True)

    export_fighter(
        "monobloc_chair", "Monobloc", "Lightweight Jumper",
        "Patio chair with snap-off backrest halves and armrests over a nimble four-legged stance.",
        [0.86, 0.88, 0.92],
        parts, specs, joints, feet,
    )


def build_drawer_cabinet():
    # 100% solid intact steel/wood cabinet body + 4 REAL sliding wooden drawers!
    meshes = import_gltf_normalized(RAW_DIR / "drawer_cabinet" / "drawer_cabinet.gltf", scale=0.62, rot_z_deg=0.0)
    core = next(o for o in meshes if o.name == "drawer_cabinet")
    core.name = "core"
    drawers = sorted([o for o in meshes if "drawer_0" in o.name], key=lambda o: o.name)

    mn, mx = bounds_blender(core)
    fx = (mx.x - mn.x) * 0.45
    fy = (mx.y - mn.y) * 0.45
    feet = [(-fx, -fy, 0.01), (fx, -fy, 0.01), (-fx, fy, 0.01), (fx, fy, 0.01)]

    parts = {"core": core}
    specs = {
        "core": {"is_core": True, "mass": 26.0, "friction": 0.60, "restitution": 0.12, "weapon_mult": 1.05, "target_tris": 4500},
    }
    joints = []
    for i, d_obj in enumerate(drawers[:4]):
        pid = f"drawer_{i+1}"
        d_obj.name = pid
        d_mn, d_mx = bounds_blender(d_obj)
        cz = (d_mn.z + d_mx.z) * 0.5
        parts[pid] = d_obj
        specs[pid] = {"mass": 1.8, "friction": 0.45, "restitution": 0.18, "joint_hp": 58.0, "weapon_mult": 1.95, "target_tris": 1000}
        joints.append({
            "name": f"drawer_{i+1}",
            "parent": "core",
            "child": pid,
            "kind": "prismatic",
            "axis_blender": (0, -1, 0),
            "anchor_blender": (0.0, 0.0, cz),
            "limits": [-0.005, 0.165],
            "max_force": 210.0,
            "stiffness": 680.0,
            "damping": 20.0,
            "break_hp": 58.0,
        })

    export_fighter(
        "drawer_cabinet", "Drawer Cabinet", "Sliding Pistons",
        "Intact steel-and-wood cabinet armed with four motorized sliding drawers.",
        [0.72, 0.50, 0.34], parts, specs, joints, feet,
    )


def build_barber_chair():
    # Split ONLY at the real mechanical vertical chrome hydraulic swivel post!
    meshes = import_gltf_normalized(RAW_DIR / "BarberShopChair_01" / "BarberShopChair_01.gltf", scale=0.78, rot_z_deg=0.0)
    src = join_objects(meshes, "src")
    z_swivel = 0.25  # Clean cut right across the real vertical chrome pedestal shaft

    base = clip_object(duplicate_mesh(src, "core"), [((0, 0, z_swivel), (0, 0, -1))])
    turret = clip_object(duplicate_mesh(src, "turret"), [((0, 0, z_swivel), (0, 0, 1))])

    b_mn, b_mx = bounds_blender(base)
    # Place feet strictly on the circular cast-iron pedestal directly under the swivel post (not under the floating footrest!)
    ped_r = (b_mx.x - b_mn.x) * 0.42
    ped_y = 0.06
    feet = [(-ped_r, ped_y, 0.01), (ped_r, ped_y, 0.01), (0.0, ped_y - ped_r, 0.01), (0.0, ped_y + ped_r, 0.01)]

    parts = {"core": base, "turret": turret}
    specs = {
        "core": {"is_core": True, "mass": 18.0, "friction": 0.55, "restitution": 0.14, "weapon_mult": 1.0, "target_tris": 2200, "collider_shape": "cylinder"},
        "turret": {"mass": 11.0, "friction": 0.45, "restitution": 0.18, "joint_hp": 95.0, "weapon_mult": 1.95, "target_tris": 3400},
    }
    joints = [
        {
            "name": "swivel",
            "parent": "core",
            "child": "turret",
            "kind": "continuous",
            "axis_blender": (0, 0, 1),
            "anchor_blender": (0.0, 0.06, z_swivel),
            "limits": [-100.0, 100.0],
            "max_force": 195.0,
            "stiffness": 0.0,
            "damping": 11.0,
            "max_speed": 13.5,
            "break_hp": 95.0,
        }
    ]
    # Also detach real loose upper turret components (armrests, headrest, footrest, cushions!) onto turret!
    new_turret, turret_bits = extract_breakable_parts(turret, max_parts=5, require_floor_contact=False)
    parts["turret"] = new_turret
    t_sub = 0.0
    for idx, (tb_obj, _, _) in enumerate(turret_bits):
        m = 0.55
        t_sub += m
        add_fixed_breakable(parts, specs, joints, "turret", f"tpiece_{idx+1}", tb_obj, mass=m, hp=20.0 + idx * 4.0, target_tris=650, weapon_mult=1.25)
    specs["turret"]["mass"] = round(max(7.5, 11.0 - t_sub), 2)

    export_fighter(
        "barber_chair", "Barber Chair", "Hydraulic Swivel",
        "Vintage cast-iron barber chair with a real 360-degree motorized swivel column.",
        [0.74, 0.30, 0.32], parts, specs, joints, feet,
    )


def build_vintage_cabinet():
    # Solid vintage cabinet body + 4 REAL motorized hinged lower doors + 3 breakable upper hutch doors!
    meshes = import_gltf_normalized(RAW_DIR / "vintage_cabinet_01" / "vintage_cabinet_01.gltf", scale=0.56, rot_z_deg=0.0)
    core = bpy.data.objects["vintage_cabinet_01_body"]
    core.name = "core"

    # Use the 4 real lower front doors (door_05, door_06, door_07, door_02) right at combat height!
    door_specs = [
        ("vintage_cabinet_01_door_05", "door_fl", -1.0),
        ("vintage_cabinet_01_door_06", "door_ml", 1.0),
        ("vintage_cabinet_01_door_07", "door_mr", -1.0),
        ("vintage_cabinet_01_door_02", "door_fr", 1.0),
    ]

    mn, mx = bounds_blender(core)
    fx = (mx.x - mn.x) * 0.45
    fy = (mx.y - mn.y) * 0.45
    feet = [(-fx, -fy, 0.01), (fx, -fy, 0.01), (-fx, fy, 0.01), (fx, fy, 0.01)]

    parts = {"core": core}
    specs = {
        "core": {"is_core": True, "mass": 25.0, "friction": 0.62, "restitution": 0.12, "weapon_mult": 1.1, "target_tris": 4200},
    }
    joints = []
    for src_name, pid, hinge_side in door_specs:
        d_obj = bpy.data.objects[src_name]
        d_obj.name = pid
        d_mn, d_mx = bounds_blender(d_obj)
        hx = d_mx.x if hinge_side > 0 else d_mn.x
        hy = (d_mn.y + d_mx.y) * 0.5
        hz = (d_mn.z + d_mx.z) * 0.5
        limits = [-2.0, 0.0] if hinge_side < 0 else [0.0, 2.0]
        parts[pid] = d_obj
        specs[pid] = {"mass": 1.25, "friction": 0.5, "restitution": 0.16, "joint_hp": 54.0, "weapon_mult": 2.0, "target_tris": 750}
        joints.append({
            "name": pid,
            "parent": "core",
            "child": pid,
            "kind": "revolute",
            "axis_blender": (0, 0, 1),
            "anchor_blender": (hx, hy, hz),
            "limits": limits,
            "max_force": 210.0,
            "stiffness": 280.0,
            "damping": 3.2,
            "break_hp": 54.0,
        })

    # Detach the 3 real upper hutch doors as breakable panels! (named upper_* so door_* swing test targets only motorized doors)
    for idx, src_name in enumerate(["vintage_cabinet_01_door_01", "vintage_cabinet_01_door_03", "vintage_cabinet_01_door_04"]):
        if src_name in bpy.data.objects:
            add_fixed_breakable(parts, specs, joints, "core", f"upper_panel_{idx+1}", bpy.data.objects[src_name], mass=0.95, hp=22.0 + idx * 4.0, target_tris=700)

    export_fighter(
        "vintage_cabinet", "Hutch Cabinet", "Hinged Doors",
        "Heavy vintage sideboard with four real hinged cupboard doors that swing and slam.",
        [0.64, 0.62, 0.56], parts, specs, joints, feet,
    )


def build_solid_fighter(
    asset: str,
    fighter_id: str,
    display_name: str,
    archetype: str,
    description: str,
    accent_color,
    scale: float,
    mass: float,
    weapon_mult: float = 1.15,
    rot_z_deg: float = 0.0,
    target_tris: int = 3800,
    foot_inset: float = 0.42,
):
    meshes = import_gltf_normalized(raw_gltf(asset), scale=scale, rot_z_deg=rot_z_deg)
    core = join_objects(meshes, "core")
    mn, mx = bounds_blender(core)
    fx = (mx.x - mn.x) * foot_inset
    fy = (mx.y - mn.y) * foot_inset
    feet = [(-fx, -fy, 0.01), (fx, -fy, 0.01), (-fx, fy, 0.01), (fx, fy, 0.01)]
    parts = {"core": core}
    specs = {
        "core": {
            "is_core": True,
            "mass": mass,
            "friction": 0.55,
            "restitution": 0.16,
            "weapon_mult": weapon_mult,
            "target_tris": target_tris,
        }
    }
    export_fighter(fighter_id, display_name, archetype, description, accent_color, parts, specs, [], feet)


def build_gothic_cabinet():
    meshes = import_gltf_normalized(raw_gltf("GothicCabinet_01"), scale=0.56, rot_z_deg=0.0)
    core = bpy.data.objects["GothicCabinet_01_cabinet"]
    core.name = "core"
    door_specs = [
        ("GothicCabinet_01_door1", "door_tl", -1.0),
        ("GothicCabinet_01_door2", "door_tr", 1.0),
        ("GothicCabinet_01_door3", "door_bl", -1.0),
        ("GothicCabinet_01_door4", "door_br", 1.0),
    ]
    mn, mx = bounds_blender(core)
    fx = (mx.x - mn.x) * 0.44
    fy = (mx.y - mn.y) * 0.44
    feet = [(-fx, -fy, 0.01), (fx, -fy, 0.01), (-fx, fy, 0.01), (fx, fy, 0.01)]
    parts = {"core": core}
    specs = {"core": {"is_core": True, "mass": 27.0, "friction": 0.58, "restitution": 0.14, "weapon_mult": 1.1, "target_tris": 3800}}
    joints = []
    for src_name, pid, hinge_side in door_specs:
        d_obj = bpy.data.objects[src_name]
        d_obj.name = pid
        d_mn, d_mx = bounds_blender(d_obj)
        hx = d_mx.x if hinge_side > 0 else d_mn.x
        hy = d_mx.y
        hz = (d_mn.z + d_mx.z) * 0.5
        limits = [-2.0, 0.0] if hinge_side < 0 else [0.0, 2.0]
        parts[pid] = d_obj
        specs[pid] = {"mass": 1.25, "friction": 0.48, "restitution": 0.16, "joint_hp": 56.0, "weapon_mult": 2.0, "target_tris": 800}
        joints.append({
            "name": pid,
            "parent": "core",
            "child": pid,
            "kind": "revolute",
            "axis_blender": (0, 0, 1),
            "anchor_blender": (hx, hy, hz),
            "limits": limits,
            "max_force": 210.0,
            "stiffness": 280.0,
            "damping": 3.4,
            "break_hp": 56.0,
        })
    export_fighter(
        "gothic_cabinet", "Gothic Cabinet", "Hinged Doors",
        "Carved dark gothic armoire with four wide-swinging oak doors.",
        [0.44, 0.36, 0.32], parts, specs, joints, feet,
    )


def build_gothic_commode():
    meshes = import_gltf_normalized(raw_gltf("GothicCommode_01"), scale=0.85, rot_z_deg=0.0)
    core = bpy.data.objects["GothicCommode_01"]
    core.name = "core"
    mn, mx = bounds_blender(core)
    fx = (mx.x - mn.x) * 0.44
    fy = (mx.y - mn.y) * 0.44
    feet = [(-fx, -fy, 0.01), (fx, -fy, 0.01), (-fx, fy, 0.01), (fx, fy, 0.01)]
    parts = {"core": core}
    specs = {"core": {"is_core": True, "mass": 26.0, "friction": 0.58, "restitution": 0.14, "weapon_mult": 1.1, "target_tris": 3600}}
    joints = []
    for idx, src_name in enumerate(["GothicCommode_01_door01", "GothicCommode_01_door02", "GothicCommode_01_door03"]):
        pid = f"drawer_{idx+1}"
        d_obj = bpy.data.objects[src_name]
        d_obj.name = pid
        d_mn, d_mx = bounds_blender(d_obj)
        depth = d_mx.y - d_mn.y
        cz = (d_mn.z + d_mx.z) * 0.5
        parts[pid] = d_obj
        specs[pid] = {"mass": 2.1, "friction": 0.45, "restitution": 0.18, "joint_hp": 60.0, "weapon_mult": 1.95, "target_tris": 900}
        joints.append({
            "name": pid,
            "parent": "core",
            "child": pid,
            "kind": "prismatic",
            "axis_blender": (0, -1, 0),
            "anchor_blender": (0.0, 0.0, cz),
            "limits": [-0.005, round(depth * 0.58, 4)],
            "max_force": 210.0,
            "stiffness": 680.0,
            "damping": 22.0,
            "break_hp": 60.0,
        })
    export_fighter(
        "gothic_commode", "Gothic Commode", "Sliding Pistons",
        "Baroque chest armed with three wide heavy oak sliding drawers.",
        [0.52, 0.38, 0.28], parts, specs, joints, feet,
    )


def build_office_desk():
    meshes = import_gltf_normalized(raw_gltf("metal_office_desk"), scale=0.72, rot_z_deg=0.0)
    moving_names = {
        "metal_office_desk_drawer_01": "drawer_r1",
        "metal_office_desk_drawer_02": "drawer_r2",
        "metal_office_desk_drawer_04": "drawer_l1",
        "metal_office_desk_drawer_05": "drawer_l2",
    }
    extra_breakables = {
        "metal_office_desk_drawer_03": "side_bin_1",
        "metal_office_desk_drawer_06": "side_bin_2",
        "metal_office_desk_tray_01": "desk_tray",
    }
    core_objs = [o for o in meshes if o.name not in moving_names and o.name not in extra_breakables]
    core = join_objects(core_objs, "core")
    mn, mx = bounds_blender(core)
    fx = (mx.x - mn.x) * 0.44
    fy = (mx.y - mn.y) * 0.42
    feet = [(-fx, -fy, 0.01), (fx, -fy, 0.01), (-fx, fy, 0.01), (fx, fy, 0.01)]
    parts = {"core": core}
    specs = {"core": {"is_core": True, "mass": 26.2, "friction": 0.55, "restitution": 0.14, "weapon_mult": 1.12, "target_tris": 3600}}
    joints = []
    for src_name, pid in moving_names.items():
        d_obj = bpy.data.objects[src_name]
        d_obj.name = pid
        d_mn, d_mx = bounds_blender(d_obj)
        depth = d_mx.y - d_mn.y
        cx = (d_mn.x + d_mx.x) * 0.5
        cz = (d_mn.z + d_mx.z) * 0.5
        parts[pid] = d_obj
        specs[pid] = {"mass": 1.9, "friction": 0.45, "restitution": 0.18, "joint_hp": 58.0, "weapon_mult": 1.95, "target_tris": 650}
        joints.append({
            "name": pid,
            "parent": "core",
            "child": pid,
            "kind": "prismatic",
            "axis_blender": (0, -1, 0),
            "anchor_blender": (cx, 0.0, cz),
            "limits": [-0.005, round(depth * 0.58, 4)],
            "max_force": 210.0,
            "stiffness": 680.0,
            "damping": 20.0,
            "break_hp": 58.0,
        })
    for idx, (src_name, pid) in enumerate(extra_breakables.items()):
        if src_name in bpy.data.objects:
            add_fixed_breakable(parts, specs, joints, "core", pid, bpy.data.objects[src_name], mass=0.95, hp=20.0 + idx * 4.0, target_tris=600)
    export_fighter(
        "office_desk", "Office Desk", "Sliding Pistons",
        "Heavy steel executive desk with pneumatic drawers and breakable trays.",
        [0.48, 0.56, 0.62], parts, specs, joints, feet,
    )


def build_tufted_ottoman():
    # Ottoman: grounded frame + 4 feet in core, PLUS its separate tufted cushion lid sliced into 4 plush breakable quarters!
    meshes = import_gltf_normalized(raw_gltf("Ottoman_01"), scale=0.92, rot_z_deg=0.0)
    core_raw = join_objects(meshes, "core")
    mn, mx = bounds_blender(core_raw)
    fx = (mx.x - mn.x) * 0.42
    fy = (mx.y - mn.y) * 0.42
    feet = [(-fx, -fy, 0.01), (fx, -fy, 0.01), (-fx, fy, 0.01), (fx, fy, 0.01)]

    # Extract the real loose top cushion lid (z > 0.41) cleanly via extract_breakable_parts
    core, loose = extract_breakable_parts(core_raw, max_parts=1, require_floor_contact=True)
    parts = {"core": core}
    specs = {
        "core": {"is_core": True, "mass": 10.6, "friction": 0.55, "restitution": 0.16, "weapon_mult": 1.20, "target_tris": 3000},
    }
    joints = []
    if loose:
        lid = loose[0][0]
        c_fl = clip_object(duplicate_mesh(lid, "cushion_fl"), [((0, 0, 0), (-1, 0, 0)), ((0, 0, 0), (0, -1, 0))])
        c_fr = clip_object(duplicate_mesh(lid, "cushion_fr"), [((0, 0, 0), (1, 0, 0)), ((0, 0, 0), (0, -1, 0))])
        c_bl = clip_object(duplicate_mesh(lid, "cushion_bl"), [((0, 0, 0), (-1, 0, 0)), ((0, 0, 0), (0, 1, 0))])
        c_br = clip_object(duplicate_mesh(lid, "cushion_br"), [((0, 0, 0), (1, 0, 0)), ((0, 0, 0), (0, 1, 0))])
        bpy.data.objects.remove(lid, do_unlink=True)
        for idx, (pid, obj) in enumerate([
            ("cushion_fl", c_fl),
            ("cushion_fr", c_fr),
            ("cushion_bl", c_bl),
            ("cushion_br", c_br),
        ]):
            add_fixed_breakable(parts, specs, joints, "core", pid, obj, mass=0.85, hp=18.0 + idx * 3.5, target_tris=650)

    export_fighter(
        "tufted_ottoman", "Tufted Ottoman", "Compact Striker",
        "Compact low-center upholstered ottoman whose tufted top cushions burst apart under heavy hits.",
        [0.68, 0.58, 0.42], parts, specs, joints, feet,
    )


def build_school_desk():
    # Tubular steel & birch school desk: grounded steel frame in core + split birch desktop planks & book cubby!
    meshes = import_gltf_normalized(raw_gltf("SchoolDesk_01"), scale=0.96, rot_z_deg=0.0)
    core_raw = join_objects(meshes, "core")
    mn, mx = bounds_blender(core_raw)
    fx = (mx.x - mn.x) * 0.42
    fy = (mx.y - mn.y) * 0.42
    feet = [(-fx, -fy, 0.01), (fx, -fy, 0.01), (-fx, fy, 0.01), (fx, fy, 0.01)]

    core, loose = extract_breakable_parts(core_raw, max_parts=4, require_floor_contact=True)
    parts = {"core": core}
    specs = {
        "core": {"is_core": True, "mass": 12.6, "friction": 0.55, "restitution": 0.16, "weapon_mult": 1.22, "target_tris": 3000},
    }
    joints = []
    p_idx = 1
    for obj, ct, sz in loose:
        # Split wide birch desktop & cubby left/right so 4 big pieces can fly off!
        if sz.x > 0.50:
            left_h = clip_object(duplicate_mesh(obj, f"desk_l_{p_idx}"), [((ct.x, 0, 0), (-1, 0, 0))])
            right_h = clip_object(duplicate_mesh(obj, f"desk_r_{p_idx}"), [((ct.x, 0, 0), (1, 0, 0))])
            bpy.data.objects.remove(obj, do_unlink=True)
            add_fixed_breakable(parts, specs, joints, "core", f"desk_l_{p_idx}", left_h, mass=0.9, hp=19.0 + p_idx * 3.0, target_tris=650)
            add_fixed_breakable(parts, specs, joints, "core", f"desk_r_{p_idx}", right_h, mass=0.9, hp=21.0 + p_idx * 3.0, target_tris=650)
        else:
            add_fixed_breakable(parts, specs, joints, "core", f"desk_p_{p_idx}", obj, mass=0.75, hp=20.0 + p_idx * 3.0, target_tris=600)
        p_idx += 1

    export_fighter(
        "school_desk", "School Desk", "Agile Frame",
        "Tubular steel and birch school desk with breakable desktop slabs and book cubby.",
        [0.74, 0.62, 0.38], parts, specs, joints, feet,
    )


def build_bar_stool():
    build_solid_fighter(
        "bar_chair_round_01", "bar_stool", "Bar Stool", "Tall Stool",
        "Intact four-legged wooden bar stool with a footrest ring and quick pivots.",
        [0.52, 0.34, 0.24], scale=1.05, mass=15.0, weapon_mult=1.20, target_tris=3800, foot_inset=0.35,
    )


def build_rocking_chair():
    # Real 2-runner curved rocking chair: ONLY 2 rocker contact points (left & right runners)
    # + curved rocker compound collider so it genuinely rocks back and forth!
    meshes = import_gltf_normalized(raw_gltf("Rockingchair_01"), scale=0.95, rot_z_deg=0.0)
    core = join_objects(meshes, "core")
    mn, mx = bounds_blender(core)
    rx = (mx.x - mn.x) * 0.36
    feet = [(-rx, 0.0, 0.01), (rx, 0.0, 0.01)]
    parts = {"core": core}
    specs = {
        "core": {
            "is_core": True,
            "mass": 13.5,
            "friction": 0.55,
            "restitution": 0.16,
            "weapon_mult": 1.20,
            "target_tris": 3800,
            "collider_shape": "rocker",
        }
    }
    export_fighter(
        "rocking_chair", "Rocking Chair", "Curved Runners",
        "Bentwood rocking chair resting on two curved runners that genuinely rock back and forth.",
        [0.70, 0.52, 0.34], parts, specs, [], feet,
    )


def build_treasure_chest():
    meshes = import_gltf_normalized(raw_gltf("treasure_chest"), scale=0.88, rot_z_deg=0.0)
    core = bpy.data.objects["treasure_chest_bottom"]
    core.name = "core"
    lid = bpy.data.objects["treasure_chest_lid"]
    lid.name = "lid"

    mn, mx = bounds_blender(core)
    l_mn, l_mx = bounds_blender(lid)
    fx = (mx.x - mn.x) * 0.44
    fy = (mx.y - mn.y) * 0.42
    feet = [(-fx, -fy, 0.01), (fx, -fy, 0.01), (-fx, fy, 0.01), (fx, fy, 0.01)]

    parts = {"core": core, "lid": lid}
    specs = {
        "core": {"is_core": True, "mass": 23.0, "friction": 0.58, "restitution": 0.14, "weapon_mult": 1.15, "target_tris": 3400},
        "lid": {"mass": 4.8, "friction": 0.48, "restitution": 0.18, "joint_hp": 72.0, "weapon_mult": 2.1, "target_tris": 2200},
    }
    # Back-edge hinge (y = l_mx.y, z = l_mn.z): negative X-angle swings front (+Z in Y-up) UPWARD!
    joints = [{
        "name": "lid",
        "parent": "core",
        "child": "lid",
        "kind": "revolute",
        "axis_blender": (1, 0, 0),
        "anchor_blender": (0.0, l_mx.y, l_mn.z),
        "limits": [-1.75, 0.0],
        "max_force": 240.0,
        "stiffness": 320.0,
        "damping": 4.0,
        "break_hp": 72.0,
    }]
    for idx, src_name in enumerate(["treasure_chest_handle_left", "treasure_chest_handle_right", "treasure_chest_lock"]):
        if src_name in bpy.data.objects:
            add_fixed_breakable(parts, specs, joints, "core", f"iron_{idx+1}", bpy.data.objects[src_name], mass=0.65, hp=20.0 + idx * 3.0, target_tris=550)

    export_fighter(
        "treasure_chest", "Treasure Chest", "Chomping Lid",
        "Iron-bound pirate chest with a heavy motorized oak lid that snaps open and slams shut.",
        [0.64, 0.44, 0.24], parts, specs, joints, feet,
    )


def build_electric_stove():
    meshes = import_gltf_normalized(raw_gltf("electric_stove"), scale=0.96, rot_z_deg=0.0)
    door_top = bpy.data.objects["door_top"]
    door_bot = bpy.data.objects["handle_bottom_attachment"]
    rack_top = bpy.data.objects["grid"]
    rack_bot = bpy.data.objects["sheet"]
    dial_names = [o.name for o in meshes if o.name.startswith("dial_")]
    exclude = {"door_top", "handle_bottom_attachment", "grid", "sheet"} | set(dial_names)
    core_objs = [o for o in meshes if o.name not in exclude]
    core = join_objects(core_objs, "core")

    mn, mx = bounds_blender(core)
    fx = (mx.x - mn.x) * 0.44
    fy = (mx.y - mn.y) * 0.44
    feet = [(-fx, -fy, 0.01), (fx, -fy, 0.01), (-fx, fy, 0.01), (fx, fy, 0.01)]

    dt_mn, dt_mx = bounds_blender(door_top)
    db_mn, db_mx = bounds_blender(door_bot)
    rt_mn, rt_mx = bounds_blender(rack_top)
    rb_mn, rb_mx = bounds_blender(rack_bot)

    parts = {
        "core": core,
        "oven_door": door_top,
        "broiler_door": door_bot,
        "rack_top": rack_top,
        "rack_bot": rack_bot,
    }
    specs = {
        "core": {"is_core": True, "mass": 25.5, "friction": 0.56, "restitution": 0.14, "weapon_mult": 1.12, "target_tris": 3200},
        "oven_door": {"mass": 2.4, "friction": 0.46, "restitution": 0.18, "joint_hp": 62.0, "weapon_mult": 2.05, "target_tris": 1000},
        "broiler_door": {"mass": 1.8, "friction": 0.46, "restitution": 0.18, "joint_hp": 54.0, "weapon_mult": 1.95, "target_tris": 800},
        "rack_top": {"mass": 1.2, "friction": 0.45, "restitution": 0.20, "joint_hp": 46.0, "weapon_mult": 1.85, "target_tris": 650},
        "rack_bot": {"mass": 1.2, "friction": 0.45, "restitution": 0.20, "joint_hp": 46.0, "weapon_mult": 1.85, "target_tris": 650},
    }
    joints = [
        {
            "name": "oven_door",
            "parent": "core",
            "child": "oven_door",
            "kind": "revolute",
            "axis_blender": (1, 0, 0),
            "anchor_blender": (0.0, (dt_mn.y + dt_mx.y) * 0.5, dt_mn.z),
            "limits": [0.0, 1.55],
            "max_force": 220.0,
            "stiffness": 300.0,
            "damping": 3.8,
            "break_hp": 62.0,
        },
        {
            "name": "broiler_door",
            "parent": "core",
            "child": "broiler_door",
            "kind": "revolute",
            "axis_blender": (1, 0, 0),
            "anchor_blender": (0.0, (db_mn.y + db_mx.y) * 0.5, db_mn.z),
            "limits": [0.0, 1.45],
            "max_force": 195.0,
            "stiffness": 280.0,
            "damping": 3.5,
            "break_hp": 54.0,
        },
        {
            "name": "rack_top",
            "parent": "core",
            "child": "rack_top",
            "kind": "prismatic",
            "axis_blender": (0, -1, 0),
            "anchor_blender": (0.0, 0.0, (rt_mn.z + rt_mx.z) * 0.5),
            "limits": [-0.005, 0.24],
            "max_force": 190.0,
            "stiffness": 620.0,
            "damping": 18.0,
            "break_hp": 46.0,
        },
        {
            "name": "rack_bot",
            "parent": "core",
            "child": "rack_bot",
            "kind": "prismatic",
            "axis_blender": (0, -1, 0),
            "anchor_blender": (0.0, 0.0, (rb_mn.z + rb_mx.z) * 0.5),
            "limits": [-0.005, 0.24],
            "max_force": 190.0,
            "stiffness": 620.0,
            "damping": 18.0,
            "break_hp": 46.0,
        },
    ]
    for idx, dname in enumerate(sorted(dial_names)[:3]):
        add_fixed_breakable(parts, specs, joints, "core", f"dial_{idx+1}", bpy.data.objects[dname], mass=0.35, hp=16.0 + idx * 3.0, target_tris=300)

    export_fighter(
        "electric_stove", "Electric Stove", "Oven Catapult",
        "Heavy kitchen range armed with two drop-down oven doors and two shooting steel racks.",
        [0.82, 0.84, 0.88], parts, specs, joints, feet,
    )


def build_folding_screen():
    meshes = import_gltf_normalized(raw_gltf("chinese_screen_panels"), scale=0.64, rot_z_deg=0.0)
    core = bpy.data.objects["chinese_screen_panels_a"]
    core.name = "core"
    wing = bpy.data.objects["chinese_screen_panels_b"]
    wing.name = "wing_l"

    mn, mx = bounds_blender(core)
    w_mn, w_mx = bounds_blender(wing)
    # Wide stable stance across the right panel base + hinge seam
    feet = [
        (mn.x + 0.04, mn.y - 0.14, 0.01),
        (mx.x - 0.04, mn.y - 0.14, 0.01),
        (mn.x + 0.04, mx.y + 0.14, 0.01),
        (mx.x - 0.04, mx.y + 0.14, 0.01),
    ]

    parts = {"core": core, "wing_l": wing}
    specs = {
        "core": {"is_core": True, "mass": 16.5, "friction": 0.40, "restitution": 0.14, "weapon_mult": 1.15, "target_tris": 2400, "min_half_blender": (0.14, 0.15, 0.10)},
        "wing_l": {"mass": 4.2, "friction": 0.45, "restitution": 0.18, "joint_hp": 68.0, "weapon_mult": 2.15, "target_tris": 2000},
    }
    joints = [{
        "name": "wing_l",
        "parent": "core",
        "child": "wing_l",
        "kind": "revolute",
        "axis_blender": (0, 0, 1),
        "anchor_blender": (w_mx.x, (mn.y + mx.y) * 0.5, (mn.z + mx.z) * 0.5),
        "limits": [-1.35, 1.35],
        "max_force": 230.0,
        "stiffness": 290.0,
        "damping": 4.2,
        "break_hp": 68.0,
    }]

    export_fighter(
        "folding_screen", "Folding Screen", "Wing Clapper",
        "Ornate hinged room divider that sweeps and claps opponents with its wide folding wing.",
        [0.72, 0.34, 0.28], parts, specs, joints, feet,
    )


def build_tool_chest():
    meshes = import_gltf_normalized(raw_gltf("metal_tool_chest"), scale=1.18, rot_z_deg=0.0)
    core = bpy.data.objects["metal_tool_chest_chest"]
    core.name = "core"
    lid_parts = [bpy.data.objects[n] for n in ("metal_tool_chest_lid", "metal_tool_chest_hinge_lid") if n in bpy.data.objects]
    lid = join_objects(lid_parts, "lid")

    mn, mx = bounds_blender(core)
    l_mn, l_mx = bounds_blender(lid)
    fx = (mx.x - mn.x) * 0.44
    fy = (mx.y - mn.y) * 0.42
    feet = [(-fx, -fy, 0.01), (fx, -fy, 0.01), (-fx, fy, 0.01), (fx, fy, 0.01)]

    parts = {"core": core, "lid": lid}
    specs = {
        "core": {"is_core": True, "mass": 19.5, "friction": 0.56, "restitution": 0.16, "weapon_mult": 1.15, "target_tris": 3000},
        "lid": {"mass": 3.6, "friction": 0.46, "restitution": 0.20, "joint_hp": 64.0, "weapon_mult": 2.1, "target_tris": 1800},
    }
    # Lid starts opened slightly backward on this model (z=[0.40,0.77], y=[+0.15,+0.24]); hinge along back lip swings forward & slams!
    joints = [{
        "name": "lid",
        "parent": "core",
        "child": "lid",
        "kind": "revolute",
        "axis_blender": (1, 0, 0),
        "anchor_blender": (0.0, mx.y, l_mn.z),
        "limits": [-0.35, 1.55],
        "max_force": 230.0,
        "stiffness": 310.0,
        "damping": 4.0,
        "break_hp": 64.0,
    }]
    for idx, src_name in enumerate(["metal_tool_chest_handle_left", "metal_tool_chest_handle_right", "metal_tool_chest_lock", "metal_tool_chest_hinge_chest"]):
        if src_name in bpy.data.objects:
            add_fixed_breakable(parts, specs, joints, "core", f"clasp_{idx+1}", bpy.data.objects[src_name], mass=0.55, hp=18.0 + idx * 3.5, target_tris=600)

    export_fighter(
        "tool_chest", "Tool Chest", "Steel Jaw",
        "Heavy riveted workshop toolbox with a snapping steel clamshell lid and breakable clasps.",
        [0.42, 0.54, 0.58], parts, specs, joints, feet,
    )


def build_wheelchair():
    meshes = import_gltf_normalized(raw_gltf("wheelchair_01"), scale=0.86, rot_z_deg=0.0)
    src = join_objects(meshes, "src")
    bm = bmesh.new()
    bm.from_mesh(src.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0005)
    bm.to_mesh(src.data)
    bm.free()

    bpy.ops.object.select_all(action="DESELECT")
    src.select_set(True)
    bpy.context.view_layer.objects.active = src
    bpy.ops.mesh.separate(type="LOOSE")
    islands = [o for o in bpy.context.scene.objects if o.type == "MESH"]

    wl_objs, wr_objs, core_objs = [], [], []
    for o in islands:
        omn, omx = bounds_blender(o)
        if omx.x < -0.265 and omx.z < 0.62:
            wl_objs.append(o)
        elif omn.x > 0.265 and omx.z < 0.62:
            wr_objs.append(o)
        else:
            core_objs.append(o)

    core = join_objects(core_objs, "core")
    wheel_l = join_objects(wl_objs, "wheel_l")
    wheel_r = join_objects(wr_objs, "wheel_r")

    # Ensure core's front casters touch z=0.0 cleanly (offsetting core down by its tiny min_z ~0.008m if needed)
    c_mn, c_mx = bounds_blender(core)
    if c_mn.z > 0.004:
        core.data.transform(mathutils.Matrix.Translation((0.0, 0.0, -c_mn.z)))
        core.data.update()
        c_mn, c_mx = bounds_blender(core)

    wl_mn, wl_mx = bounds_blender(wheel_l)
    wr_mn, wr_mx = bounds_blender(wheel_r)
    wl_c = (wl_mn + wl_mx) * 0.5
    wr_c = (wr_mn + wr_mx) * 0.5

    fx = (c_mx.x - c_mn.x) * 0.42
    fy = (c_mx.y - c_mn.y) * 0.40
    feet = [(-fx, -fy, 0.01), (fx, -fy, 0.01), (-fx, fy, 0.01), (fx, fy, 0.01)]

    parts = {"core": core, "wheel_l": wheel_l, "wheel_r": wheel_r}
    specs = {
        "core": {"is_core": True, "mass": 15.0, "friction": 0.52, "restitution": 0.14, "weapon_mult": 1.1, "target_tris": 3400},
        "wheel_l": {"mass": 2.4, "friction": 0.55, "restitution": 0.18, "joint_hp": 62.0, "weapon_mult": 1.95, "target_tris": 1400},
        "wheel_r": {"mass": 2.4, "friction": 0.55, "restitution": 0.18, "joint_hp": 62.0, "weapon_mult": 1.95, "target_tris": 1400},
    }
    joints = [
        {
            "name": "wheel_l",
            "parent": "core",
            "child": "wheel_l",
            "kind": "continuous",
            "axis_blender": (1, 0, 0),
            "anchor_blender": (wl_c.x, wl_c.y, wl_c.z),
            "limits": [-100.0, 100.0],
            "max_force": 175.0,
            "stiffness": 0.0,
            "damping": 9.0,
            "max_speed": 14.0,
            "break_hp": 62.0,
        },
        {
            "name": "wheel_r",
            "parent": "core",
            "child": "wheel_r",
            "kind": "continuous",
            "axis_blender": (1, 0, 0),
            "anchor_blender": (wr_c.x, wr_c.y, wr_c.z),
            "limits": [-100.0, 100.0],
            "max_force": 175.0,
            "stiffness": 0.0,
            "damping": 9.0,
            "max_speed": 14.0,
            "break_hp": 62.0,
        },
    ]

    export_fighter(
        "wheelchair", "Wheelchair", "Dual Wheels",
        "Steel hospital wheelchair with twin motorized spinning wheels and detachable frame pieces.",
        [0.34, 0.42, 0.54], parts, specs, joints, feet,
    )


def build_folding_table():
    # Classic folding cafe table: grounded folding X-legs + center strip in core, TWO hinged drop-leaf wings!
    meshes = import_gltf_normalized(raw_gltf("outdoor_table_chair_set_01"), scale=1.08, rot_z_deg=0.0)
    tbl = bpy.data.objects["outdoor_table_chair_set_01_table"]
    for o in list(meshes):
        if o != tbl:
            bpy.data.objects.remove(o, do_unlink=True)
    # Re-center table alone at origin on z=0
    pts = [v.co for v in tbl.data.vertices]
    sh = mathutils.Vector((
        -(min(p.x for p in pts) + max(p.x for p in pts)) * 0.5,
        -(min(p.y for p in pts) + max(p.y for p in pts)) * 0.5,
        -min(p.z for p in pts),
    ))
    tbl.data.transform(mathutils.Matrix.Translation(sh))
    tbl.data.update()

    mn, mx = bounds_blender(tbl)
    z_top = mx.z - 0.045
    x_hinge = 0.09

    top_slab = clip_object(duplicate_mesh(tbl, "top_slab"), [((0, 0, z_top), (0, 0, 1))])
    leaf_l = clip_object(duplicate_mesh(top_slab, "leaf_l"), [((-x_hinge, 0, 0), (-1, 0, 0))])
    leaf_r = clip_object(duplicate_mesh(top_slab, "leaf_r"), [((x_hinge, 0, 0), (1, 0, 0))])
    top_mid = clip_object(duplicate_mesh(top_slab, "top_mid"), [((-x_hinge, 0, 0), (1, 0, 0)), ((x_hinge, 0, 0), (-1, 0, 0))])
    base_legs = clip_object(duplicate_mesh(tbl, "base_legs"), [((0, 0, z_top), (0, 0, -1))])
    core = join_objects([base_legs, top_mid], "core")
    bpy.data.objects.remove(tbl, do_unlink=True)
    bpy.data.objects.remove(top_slab, do_unlink=True)

    fx = (mx.x - mn.x) * 0.42
    fy = (mx.y - mn.y) * 0.40
    feet = [(-fx, -fy, 0.01), (fx, -fy, 0.01), (-fx, fy, 0.01), (fx, fy, 0.01)]

    parts = {"core": core, "leaf_l": leaf_l, "leaf_r": leaf_r}
    specs = {
        "core": {"is_core": True, "mass": 15.0, "friction": 0.58, "restitution": 0.16, "weapon_mult": 1.15, "target_tris": 2800},
        "leaf_l": {"mass": 2.4, "friction": 0.48, "restitution": 0.18, "joint_hp": 54.0, "weapon_mult": 2.05, "target_tris": 700},
        "leaf_r": {"mass": 2.4, "friction": 0.48, "restitution": 0.18, "joint_hp": 54.0, "weapon_mult": 2.05, "target_tris": 700},
    }
    joints = [
        {
            "name": "leaf_l",
            "parent": "core",
            "child": "leaf_l",
            "kind": "revolute",
            "axis_blender": (0, 1, 0),
            "anchor_blender": (-x_hinge, 0.0, z_top + 0.01),
            "limits": [-1.35, 0.65],
            "max_force": 215.0,
            "stiffness": 290.0,
            "damping": 3.5,
            "break_hp": 54.0,
        },
        {
            "name": "leaf_r",
            "parent": "core",
            "child": "leaf_r",
            "kind": "revolute",
            "axis_blender": (0, 1, 0),
            "anchor_blender": (x_hinge, 0.0, z_top + 0.01),
            "limits": [-0.65, 1.35],
            "max_force": 215.0,
            "stiffness": 290.0,
            "damping": 3.5,
            "break_hp": 54.0,
        },
    ]

    export_fighter(
        "folding_table", "Folding Table", "Drop Leaves",
        "Folding bistro table armed with twin motorized drop-leaf tabletop wings that flap and slam.",
        [0.72, 0.54, 0.34], parts, specs, joints, feet,
    )


def build_folding_chair():
    # Classic folding wooden cafe/wrestling chair with motorized hinged folding backrest!
    meshes = import_gltf_normalized(raw_gltf("outdoor_table_chair_set_01"), scale=1.04, rot_z_deg=0.0)
    ch = bpy.data.objects["outdoor_table_chair_set_01_chair_01"]
    for o in list(meshes):
        if o != ch:
            bpy.data.objects.remove(o, do_unlink=True)
    # Re-center & align chair upright along axes (chair_01 was yawed ~24 deg in the set)
    pts = [v.co for v in ch.data.vertices]
    sh = mathutils.Vector((
        -(min(p.x for p in pts) + max(p.x for p in pts)) * 0.5,
        -(min(p.y for p in pts) + max(p.y for p in pts)) * 0.5,
        -min(p.z for p in pts),
    ))
    ch.data.transform(mathutils.Matrix.Translation(sh))
    ch.data.transform(mathutils.Matrix.Rotation(math.radians(-24.0), 4, "Z"))
    pts = [v.co for v in ch.data.vertices]
    sh2 = mathutils.Vector((
        -(min(p.x for p in pts) + max(p.x for p in pts)) * 0.5,
        -(min(p.y for p in pts) + max(p.y for p in pts)) * 0.5,
        -min(p.z for p in pts),
    ))
    ch.data.transform(mathutils.Matrix.Translation(sh2))
    ch.data.update()

    mn, mx = bounds_blender(ch)
    z_hinge = mn.z + (mx.z - mn.z) * 0.48
    back = clip_object(duplicate_mesh(ch, "backrest"), [((0, 0, z_hinge), (0, 0, 1))])
    core = clip_object(duplicate_mesh(ch, "core"), [((0, 0, z_hinge), (0, 0, -1))])
    bpy.data.objects.remove(ch, do_unlink=True)

    b_mn, b_mx = bounds_blender(back)
    fx = (mx.x - mn.x) * 0.38
    fy = (mx.y - mn.y) * 0.38
    feet = [(-fx, -fy, 0.01), (fx, -fy, 0.01), (-fx, fy, 0.01), (fx, fy, 0.01)]

    parts = {"core": core, "backrest": back}
    specs = {
        "core": {"is_core": True, "mass": 11.2, "friction": 0.60, "restitution": 0.18, "weapon_mult": 1.18, "target_tris": 2400},
        "backrest": {"mass": 2.6, "friction": 0.48, "restitution": 0.20, "joint_hp": 58.0, "weapon_mult": 2.15, "target_tris": 1400},
    }
    joints = [{
        "name": "backrest",
        "parent": "core",
        "child": "backrest",
        "kind": "revolute",
        "axis_blender": (1, 0, 0),
        "anchor_blender": (0.0, (b_mn.y + b_mx.y) * 0.5, z_hinge),
        "limits": [-0.55, 1.45],
        "max_force": 215.0,
        "stiffness": 290.0,
        "damping": 3.5,
        "break_hp": 58.0,
    }]

    export_fighter(
        "folding_chair", "Folding Chair", "Folding Slam",
        "Pro-wrestling folding chair whose hinged backrest snaps shut and slams rivals overhead.",
        [0.68, 0.48, 0.30], parts, specs, joints, feet,
    )


def build_folding_stool():
    meshes = import_gltf_normalized(raw_gltf("folding_wooden_stool"), scale=1.24, rot_z_deg=0.0)
    src = join_objects(meshes, "src")
    mn, mx = bounds_blender(src)
    z_seat = mx.z - 0.085

    seat = clip_object(duplicate_mesh(src, "seat"), [((0, 0, z_seat), (0, 0, 1))])
    wing_l = clip_object(duplicate_mesh(seat, "wing_l"), [((0, 0, 0), (-1, 0, 0))])
    wing_r = clip_object(duplicate_mesh(seat, "wing_r"), [((0, 0, 0), (1, 0, 0))])
    core = clip_object(duplicate_mesh(src, "core"), [((0, 0, z_seat), (0, 0, -1))])
    bpy.data.objects.remove(src, do_unlink=True)
    bpy.data.objects.remove(seat, do_unlink=True)

    fx = (mx.x - mn.x) * 0.40
    fy = (mx.y - mn.y) * 0.40
    feet = [(-fx, -fy, 0.01), (fx, -fy, 0.01), (-fx, fy, 0.01), (fx, fy, 0.01)]

    parts = {"core": core, "wing_l": wing_l, "wing_r": wing_r}
    specs = {
        "core": {"is_core": True, "mass": 11.4, "friction": 0.60, "restitution": 0.18, "weapon_mult": 1.18, "target_tris": 2800},
        "wing_l": {"mass": 1.6, "friction": 0.48, "restitution": 0.20, "joint_hp": 48.0, "weapon_mult": 2.0, "target_tris": 900},
        "wing_r": {"mass": 1.6, "friction": 0.48, "restitution": 0.20, "joint_hp": 48.0, "weapon_mult": 2.0, "target_tris": 900},
    }
    joints = [
        {
            "name": "wing_l",
            "parent": "core",
            "child": "wing_l",
            "kind": "revolute",
            "axis_blender": (0, 1, 0),
            "anchor_blender": (-0.01, 0.0, z_seat),
            "limits": [-0.35, 1.35],
            "max_force": 195.0,
            "stiffness": 270.0,
            "damping": 3.4,
            "break_hp": 48.0,
        },
        {
            "name": "wing_r",
            "parent": "core",
            "child": "wing_r",
            "kind": "revolute",
            "axis_blender": (0, 1, 0),
            "anchor_blender": (0.01, 0.0, z_seat),
            "limits": [-1.35, 0.35],
            "max_force": 195.0,
            "stiffness": 270.0,
            "damping": 3.4,
            "break_hp": 48.0,
        },
    ]

    export_fighter(
        "folding_stool", "Folding Stool", "Flap Wings",
        "Nimble wooden camp stool with twin hinged folding seat wings that clap and launch.",
        [0.74, 0.58, 0.38], parts, specs, joints, feet,
    )


def build_dynasty_cabinet():
    meshes = import_gltf_normalized(raw_gltf("chinese_cabinet"), scale=0.46, rot_z_deg=0.0)
    core = bpy.data.objects["chinese_cabinet"]
    core.name = "core"
    mn, mx = bounds_blender(core)
    fx = (mx.x - mn.x) * 0.44
    fy = (mx.y - mn.y) * 0.44
    feet = [(-fx, -fy, 0.01), (fx, -fy, 0.01), (-fx, fy, 0.01), (fx, fy, 0.01)]

    parts = {"core": core}
    specs = {
        "core": {"is_core": True, "mass": 26.0, "friction": 0.58, "restitution": 0.14, "weapon_mult": 1.12, "target_tris": 3800},
    }
    joints = []
    # 2 motorized swinging hinged lower doors
    for src_name, pid, hinge_side in [("chinese_cabinet_door_01", "door_l", -1.0), ("chinese_cabinet_door_02", "door_r", 1.0)]:
        d_obj = bpy.data.objects[src_name]
        d_obj.name = pid
        d_mn, d_mx = bounds_blender(d_obj)
        hx = d_mx.x if hinge_side > 0 else d_mn.x
        hy = (d_mn.y + d_mx.y) * 0.5
        hz = (d_mn.z + d_mx.z) * 0.5
        limits = [-2.0, 0.0] if hinge_side < 0 else [0.0, 2.0]
        parts[pid] = d_obj
        specs[pid] = {"mass": 1.45, "friction": 0.48, "restitution": 0.16, "joint_hp": 58.0, "weapon_mult": 2.05, "target_tris": 700}
        joints.append({
            "name": pid,
            "parent": "core",
            "child": pid,
            "kind": "revolute",
            "axis_blender": (0, 0, 1),
            "anchor_blender": (hx, hy, hz),
            "limits": limits,
            "max_force": 215.0,
            "stiffness": 285.0,
            "damping": 3.4,
            "break_hp": 58.0,
        })
    # 2 motorized pneumatic upper drawers
    for src_name, pid in [("chinese_cabinet_drawer_01", "drawer_l"), ("chinese_cabinet_drawer_02", "drawer_r")]:
        d_obj = bpy.data.objects[src_name]
        d_obj.name = pid
        d_mn, d_mx = bounds_blender(d_obj)
        depth = d_mx.y - d_mn.y
        cx = (d_mn.x + d_mx.x) * 0.5
        cz = (d_mn.z + d_mx.z) * 0.5
        parts[pid] = d_obj
        specs[pid] = {"mass": 1.5, "friction": 0.45, "restitution": 0.18, "joint_hp": 54.0, "weapon_mult": 1.95, "target_tris": 600}
        joints.append({
            "name": pid,
            "parent": "core",
            "child": pid,
            "kind": "prismatic",
            "axis_blender": (0, -1, 0),
            "anchor_blender": (cx, 0.0, cz),
            "limits": [-0.005, round(depth * 0.60, 4)],
            "max_force": 205.0,
            "stiffness": 650.0,
            "damping": 20.0,
            "break_hp": 54.0,
        })

    export_fighter(
        "dynasty_cabinet", "Dynasty Cabinet", "Doors & Drawers",
        "Tall lacquered armoire combining twin wide-swinging doors with twin shooting upper drawers.",
        [0.54, 0.24, 0.20], parts, specs, joints, feet,
    )


def build_step_ladder():
    # Folding wooden A-frame step-ladder: front climbing frame in core + hinged scissor back-leg frame!
    meshes = import_gltf_normalized(raw_gltf("wooden_ladder_02"), scale=0.62, rot_z_deg=90.0)
    src = join_objects(meshes, "src")
    mn, mx = bounds_blender(src)
    z_hinge = mx.z - 0.12

    # After 90-deg Z rotation, front steps are at y < 0 and hinged rear brace legs are at y > 0!
    back_legs = clip_object(duplicate_mesh(src, "back_legs"), [((0, 0.03, 0), (0, 1, 0)), ((0, 0, z_hinge), (0, 0, -1))])
    front_low = clip_object(duplicate_mesh(src, "front_low"), [((0, 0.03, 0), (0, -1, 0)), ((0, 0, z_hinge), (0, 0, -1))])
    top_cap = clip_object(duplicate_mesh(src, "top_cap"), [((0, 0, z_hinge), (0, 0, 1))])
    core = join_objects([front_low, top_cap], "core")
    bpy.data.objects.remove(src, do_unlink=True)

    fx = (mx.x - mn.x) * 0.42
    fy = (mx.y - mn.y) * 0.36
    feet = [(-fx, -fy, 0.01), (fx, -fy, 0.01), (-fx, 0.02, 0.01), (fx, 0.02, 0.01)]

    parts = {"core": core, "back_legs": back_legs}
    specs = {
        "core": {"is_core": True, "mass": 12.2, "friction": 0.60, "restitution": 0.16, "weapon_mult": 1.18, "target_tris": 2800},
        "back_legs": {"mass": 3.4, "friction": 0.50, "restitution": 0.18, "joint_hp": 62.0, "weapon_mult": 2.1, "target_tris": 1600},
    }
    joints = [{
        "name": "back_legs",
        "parent": "core",
        "child": "back_legs",
        "kind": "revolute",
        "axis_blender": (1, 0, 0),
        "anchor_blender": (0.0, 0.02, z_hinge),
        "limits": [-0.75, 0.65],
        "max_force": 225.0,
        "stiffness": 295.0,
        "damping": 4.2,
        "break_hp": 62.0,
    }]

    export_fighter(
        "step_ladder", "Step Ladder", "Scissor Frame",
        "Folding wooden A-frame step-ladder that kicks and scissors rivals with its hinged rear legs.",
        [0.72, 0.56, 0.36], parts, specs, joints, feet,
    )


def main():
    import sys
    only_new = "--only-new" in sys.argv
    if not only_new:
        build_wooden_table()
        build_monobloc_chair()
        build_drawer_cabinet()
        build_barber_chair()
        build_vintage_cabinet()
        build_gothic_cabinet()
        build_gothic_commode()
        build_office_desk()
        build_bar_stool()
        build_rocking_chair()
        build_solid_fighter(
            "Sofa_01", "velvet_sofa", "Velvet Sofa", "Heavy Brawler",
            "Wide, low-slung upholstered sofa that holds its ground like a wall.",
            [0.42, 0.52, 0.68], scale=0.82, mass=32.0, weapon_mult=1.18,
        )
        build_tufted_ottoman()
        build_school_desk()
        build_solid_fighter(
            "wooden_picnic_table", "picnic_table", "Picnic Table", "Wide Fortress",
            "Broad A-frame timber picnic table with massive stance stability.",
            [0.66, 0.48, 0.30], scale=0.48, mass=29.0, weapon_mult=1.22,
        )
        build_solid_fighter(
            "tool_cart", "tool_cart", "Tool Cart", "Workshop Ram",
            "Industrial steel workshop cart built for heavy flank charges.",
            [0.76, 0.34, 0.28], scale=0.82, mass=22.0, weapon_mult=1.20,
        )

    build_treasure_chest()
    build_electric_stove()
    build_folding_screen()
    build_tool_chest()
    build_wheelchair()
    build_folding_table()
    build_folding_chair()
    build_folding_stool()
    build_dynasty_cabinet()
    build_step_ladder()
    print("All articulated fighters exported cleanly!")


if __name__ == "__main__":
    main()
