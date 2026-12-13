"""Standalone Blender 5.1+ Look-Dev Scene Importer & Renderer.

Builds a sunlit coastal dining room matching the reference photo aesthetic:
- Procedural travertine tiled floor, warm plaster walls, open coastal window & sky
- Overhead woven pendant lamp & subtle tabletop ceramic accents
- Two-tone procedural oak wood frames + woven grey fabric seat cushions on all chairs
- Multi-material SMPL-X outfit zones (skin, navy sweater, chino trousers, dark shoes)
- Blender 5.1 EEVEE Next raytracing, AgX/Filmic color management, and smooth tracking camera

Usage:
  blender --background --python blender_import.py -- \
    --workspace "e:/blenderdon try 3/workspace" --render_mp4
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import bpy  # type: ignore
import numpy as np

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from bedroom_studio import apply_bedroom_object_materials, setup_bedroom_studio


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _set_input(node: bpy.types.Node, names: Tuple[str, ...], val) -> None:
    for n in names:
        if n in node.inputs:
            node.inputs[n].default_value = val
            return


def make_oak_material(name: str = "Oak_Wood_Mat", tint: Tuple[float, float, float] = (1.0, 1.0, 1.0)) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    _set_input(bsdf, ("Roughness",), 0.36)
    _set_input(bsdf, ("Coat Weight", "Clearcoat"), 0.14)
    _set_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.22)

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (10.0, 2.2, 10.0)

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 6.5
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.65
    noise.inputs["Distortion"].default_value = 1.6

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (0.28 * tint[0], 0.14 * tint[1], 0.05 * tint[2], 1.0)
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = (0.56 * tint[0], 0.32 * tint[1], 0.13 * tint[2], 1.0)

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.05
    bump.inputs["Distance"].default_value = 0.005

    nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_fabric_material(name: str, rgba: Tuple[float, float, float, float]) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    _set_input(bsdf, ("Roughness",), 0.88)
    _set_input(bsdf, ("Sheen Weight", "Sheen"), 0.45)

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 95.0
    noise.inputs["Detail"].default_value = 6.0

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.2
    ramp.color_ramp.elements[0].color = (rgba[0] * 0.82, rgba[1] * 0.82, rgba[2] * 0.82, 1.0)
    ramp.color_ramp.elements[1].position = 0.85
    ramp.color_ramp.elements[1].color = (min(1.0, rgba[0] * 1.12), min(1.0, rgba[1] * 1.12), min(1.0, rgba[2] * 1.12), 1.0)

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.06
    bump.inputs["Distance"].default_value = 0.003

    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_travertine_floor_material() -> bpy.types.Material:
    mat = bpy.data.materials.new(name="Travertine_Tile_Mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    _set_input(bsdf, ("Roughness",), 0.42)

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (1.1, 1.1, 1.1)

    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.5
    brick.inputs["Color1"].default_value = (0.72, 0.64, 0.54, 1.0)
    brick.inputs["Color2"].default_value = (0.66, 0.58, 0.48, 1.0)
    brick.inputs["Mortar"].default_value = (0.42, 0.37, 0.31, 1.0)
    brick.inputs["Scale"].default_value = 1.6
    brick.inputs["Mortar Size"].default_value = 0.008
    brick.inputs["Mortar Smooth"].default_value = 0.25
    brick.inputs["Row Height"].default_value = 0.65
    brick.inputs["Brick Width"].default_value = 0.85

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 4.0
    noise.inputs["Detail"].default_value = 5.0

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 0.18

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.04
    bump.inputs["Distance"].default_value = 0.005

    nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], brick.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    nt.links.new(brick.outputs["Color"], mix.inputs[6])
    nt.links.new(noise.outputs["Color"], mix.inputs[7])
    nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(brick.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_simple_pbr(name: str, rgba: tuple, roughness: float = 0.55, emission: float = 0.0) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        _set_input(bsdf, ("Base Color",), rgba)
        _set_input(bsdf, ("Roughness",), roughness)
        if emission > 0.0:
            _set_input(bsdf, ("Emission Color", "Emission"), rgba)
            _set_input(bsdf, ("Emission Strength",), emission)
    return mat


def setup_coastal_studio(focus_xy: Tuple[float, float], total_frames: int) -> None:
    fx, fy = focus_xy

    # Daylight sky world lighting
    scene = bpy.context.scene
    world = bpy.data.worlds.new("CoastalWorld")
    scene.world = world
    world.use_nodes = True
    wnodes = world.node_tree.nodes
    wlinks = world.node_tree.links
    wnodes.clear()
    wout = wnodes.new("ShaderNodeOutputWorld")
    wbg = wnodes.new("ShaderNodeBackground")
    wbg.inputs["Strength"].default_value = 0.55
    try:
        wsky = wnodes.new("ShaderNodeTexSky")
        wsky.sky_type = "NISHITA" if "NISHITA" in [e.identifier for e in wsky.bl_rna.properties["sky_type"].enum_items] else "PREETHAM"
        wsky.sun_elevation = np.deg2rad(32.0)
        wsky.sun_rotation = np.deg2rad(135.0)
        wlinks.new(wsky.outputs["Color"], wbg.inputs["Color"])
    except Exception:
        wbg.inputs["Color"].default_value = (0.72, 0.82, 0.94, 1.0)
    wlinks.new(wbg.outputs["Background"], wout.inputs["Surface"])

    # Travertine tiled floor
    bpy.ops.mesh.primitive_plane_add(size=18.0, location=(fx, fy, 0.0))
    ground = bpy.context.active_object
    ground.name = "TravertineFloor"
    ground.data.materials.append(make_travertine_floor_material())

    # Warm plaster back walls framing the dining room cleanly behind the table (never blocking camera)
    plaster_mat = make_fabric_material("Plaster_Wall_Mat", (0.83, 0.78, 0.71, 1.0))
    # Rear plaster wall (+Y = +2.85)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.2, 2.85, 1.65))
    wall_back = bpy.context.active_object
    wall_back.name = "BackPlasterWall"
    wall_back.scale = (8.5, 0.16, 3.3)
    wall_back.data.materials.append(plaster_mat)

    # Window mullion frame & exterior ocean/coastal horizon plane on the -X coastal side
    ocean_mat = make_simple_pbr("Coastal_Backdrop_Mat", (0.45, 0.68, 0.84, 1.0), roughness=0.9, emission=0.45)
    bpy.ops.mesh.primitive_plane_add(size=12.0, location=(-5.8, 0.5, 1.6), rotation=(0.0, np.deg2rad(90.0), 0.0))
    ocean = bpy.context.active_object
    ocean.name = "OceanSkyBackdrop"
    ocean.data.materials.append(ocean_mat)

    # White window frame pillar on far left
    frame_mat = make_simple_pbr("Window_Trim_Mat", (0.92, 0.91, 0.89, 1.0), roughness=0.4)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-3.35, 2.75, 1.65))
    post = bpy.context.active_object
    post.name = "WindowMullion"
    post.scale = (0.12, 0.12, 3.3)
    post.data.materials.append(frame_mat)

    # Woven rattan pendant lamp above the dining table
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=0.34, location=(fx + 0.05, fy, 2.18))
    lamp = bpy.context.active_object
    lamp.name = "RattanPendant"
    # Flatten bottom hemisphere look
    for v in lamp.data.vertices:
        if v.co.z < -0.05:
            v.co.z = -0.05
    lamp.data.materials.append(make_oak_material("Rattan_Mat", tint=(1.15, 0.95, 0.72)))

    # Hanging cord
    bpy.ops.mesh.primitive_cylinder_add(radius=0.008, depth=1.2, location=(fx + 0.05, fy, 2.85))
    cord = bpy.context.active_object
    cord.name = "LampCord"
    cord.data.materials.append(make_simple_pbr("Cord_Mat", (0.1, 0.1, 0.1, 1.0), roughness=0.5))

    # Static tabletop ceramic vase + green mug (resting cleanly on Z=0.76m tabletop middle)
    bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.045, depth=0.18, location=(0.12, 0.28, 0.85))
    vase = bpy.context.active_object
    vase.name = "TableVase"
    vase.data.materials.append(make_simple_pbr("GlassVase_Mat", (0.85, 0.89, 0.92, 1.0), roughness=0.15))

    bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.04, depth=0.095, location=(0.02, -0.18, 0.808))
    mug = bpy.context.active_object
    mug.name = "TableMug"
    mug.data.materials.append(make_simple_pbr("SageMug_Mat", (0.28, 0.42, 0.33, 1.0), roughness=0.35))

    # Warm sunlight streaming diagonally from the coastal window (-X/+Y -> +X/-Y)
    bpy.ops.object.light_add(type="SUN", location=(-4.0, 2.0, 5.0), rotation=(np.deg2rad(52.0), np.deg2rad(-38.0), np.deg2rad(-25.0)))
    sun = bpy.context.active_object
    sun.name = "CoastalSunlight"
    sun.data.energy = 2.35
    sun.data.angle = np.deg2rad(2.5)
    sun.data.color = (1.0, 0.96, 0.90)

    # Cool sky window fill
    bpy.ops.object.light_add(type="AREA", location=(-4.2, 0.2, 2.2), rotation=(0.0, np.deg2rad(-72.0), 0.0))
    win_fill = bpy.context.active_object
    win_fill.name = "WindowFillLight"
    win_fill.data.energy = 420.0
    win_fill.data.size = 4.2
    win_fill.data.color = (0.86, 0.93, 1.0)

    # Warm overhead dining pendant bounce
    bpy.ops.object.light_add(type="AREA", location=(fx + 0.05, fy, 2.08))
    pend = bpy.context.active_object
    pend.name = "PendantLight"
    pend.data.energy = 140.0
    pend.data.size = 0.65
    pend.data.color = (1.0, 0.88, 0.72)

    # Soft front-right studio fill so dark shadows remain readable
    bpy.ops.object.light_add(type="AREA", location=(fx + 3.8, fy - 3.8, 3.0))
    fill = bpy.context.active_object
    fill.name = "RoomBounceFill"
    fill.data.energy = 180.0
    fill.data.size = 4.5
    fill.data.color = (0.98, 0.94, 0.88)

    # Target Empty + subtle dynamic camera sweep covering the full room
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(fx - 0.25, fy, 0.82))
    target_empty = bpy.context.active_object
    target_empty.name = "CameraTarget"

    bpy.ops.object.camera_add(location=(fx + 3.5, fy - 4.2, 2.65))
    cam = bpy.context.active_object
    cam.data.lens = 26.0
    track = cam.constraints.new(type="TRACK_TO")
    track.target = target_empty
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"
    scene.camera = cam

    # Subtle gentle cinematic camera glide
    mid_f = max(2, total_frames // 2)
    cam.location = (fx + 3.4, fy - 4.3, 2.60)
    cam.keyframe_insert(data_path="location", frame=1)
    cam.location = (fx + 3.9, fy - 3.6, 2.95)
    cam.keyframe_insert(data_path="location", frame=mid_f)
    cam.location = (fx + 3.2, fy - 4.1, 2.75)
    cam.keyframe_insert(data_path="location", frame=total_frames)


def import_mesh(filepath: Path, name: str) -> bpy.types.Object:
    ext = filepath.suffix.lower()
    if ext == ".ply":
        bpy.ops.wm.ply_import(filepath=str(filepath))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(filepath))
    else:
        raise ValueError(f"Unsupported mesh extension: {ext}")
    obj = bpy.context.active_object
    obj.name = name
    return obj


def _compute_chair_cushion_poly_indices_bpy(mesh_data: bpy.types.Mesh) -> List[int]:
    """Identify face indices belonging to the grey cushion seat pad in chair rest coordinates."""
    return [
        1 if (0.056 <= p.center.z <= 0.112 and abs(p.center.x) <= 0.235 and abs(p.center.y) <= 0.235) else 0
        for p in mesh_data.polygons
    ]


def _compute_smplx_poly_zones_bpy(mesh_data: bpy.types.Mesh, zones_npy: Path) -> Optional[List[int]]:
    """Map SMPL-X per-vertex outfit zones (0=skin, 1=shirt, 2=pants, 3=shoes) onto triangles."""
    if not zones_npy.exists():
        return None
    v_zones = np.load(zones_npy)
    if len(v_zones) != len(mesh_data.vertices):
        return None
    return [int(max(int(v_zones[vi]) for vi in p.vertices)) for p in mesh_data.polygons]


def _keyframe_visibility(obj: bpy.types.Object, start_f: int, end_f: int, total_f: int) -> None:
    if start_f > 1:
        obj.hide_viewport = True
        obj.hide_render = True
        obj.keyframe_insert(data_path="hide_viewport", frame=1)
        obj.keyframe_insert(data_path="hide_render", frame=1)
        obj.keyframe_insert(data_path="hide_viewport", frame=start_f - 1)
        obj.keyframe_insert(data_path="hide_render", frame=start_f - 1)
    obj.hide_viewport = False
    obj.hide_render = False
    obj.keyframe_insert(data_path="hide_viewport", frame=start_f)
    obj.keyframe_insert(data_path="hide_render", frame=start_f)
    if end_f < total_f:
        obj.hide_viewport = True
        obj.hide_render = True
        obj.keyframe_insert(data_path="hide_viewport", frame=end_f + 1)
        obj.keyframe_insert(data_path="hide_render", frame=end_f + 1)


def load_scene_and_motion(
    workspace: Path,
    render_mp4: bool,
    dry_check: bool = False,
    scene_preset: str = "auto",
    fast_preview: bool = False,
) -> None:
    clear_scene()

    manifest_path = workspace / "outputs" / "output_manifest.json"
    if not manifest_path.exists():
        manifest_path = workspace / "clean_meshes" / "clean_manifest.json"

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    objects = data.get("objects", [])
    if objects:
        avg_x = sum(o["world_com_m"][0] for o in objects) / len(objects)
        avg_y = sum(o["world_com_m"][1] for o in objects) / len(objects)
    else:
        avg_x, avg_y = 0.0, 0.0

    out_dir = workspace / "outputs"
    stream_path = out_dir / "motion_stream.npz"
    use_stream = stream_path.exists()
    stream_data = np.load(stream_path) if use_stream else None

    if use_stream and stream_data is not None:
        human_verts = np.ascontiguousarray(stream_data["human_verts"], dtype=np.float32)
        human_faces = stream_data["human_faces"]
        total_frames = max(1, int(human_verts.shape[0]))
        human_frames: List[Path] = []
    else:
        def _sort_key(p: Path) -> tuple:
            m = re.search(r"oidx_(\d+)", str(p))
            oidx = int(m.group(1)) if m else 9999
            return (oidx, int(p.stem))

        human_frames = sorted(
            (
                p for p in out_dir.rglob("*.ply")
                if p.stem.isdigit() and "ball_" not in str(p)
            ),
            key=_sort_key,
        )
        total_frames = max(1, len(human_frames))

    is_bedroom = scene_preset == "bedroom" or (
        scene_preset == "auto"
        and any(k in o.get("label", "").lower() for o in objects for k in ("bed", "nightstand", "vanity"))
    )
    if is_bedroom:
        setup_bedroom_studio((avg_x, avg_y), total_frames, make_fabric_material, make_simple_pbr)
    else:
        setup_coastal_studio((avg_x, avg_y), total_frames)

    if dry_check:
        _ = (
            make_oak_material("Oak_Table_Mat"),
            make_fabric_material("Chair_Cushion_Mat", (0.64, 0.66, 0.68, 1.0)),
            make_simple_pbr("Char_Skin_Mat", (0.82, 0.62, 0.50, 1.0)),
        )
        print("[Blender] Dry check of coastal studio & shaders passed.")
        return

    # Pre-create shared PBR furniture materials
    oak_table_mat = make_oak_material("Oak_Table_Mat", tint=(1.0, 1.0, 1.0))
    oak_chair_mat = make_oak_material("Oak_Chair_Mat", tint=(0.98, 0.94, 0.88))
    cushion_mat = make_fabric_material("Chair_Cushion_Mat", (0.64, 0.66, 0.68, 1.0))

    # Pre-create shared SMPL-X 5-zone character materials (0=skin,1=shirt,2=pants,3=shoes,4=hair)
    skin_mat = make_simple_pbr("Char_Skin_Mat", (0.62, 0.43, 0.33, 1.0), roughness=0.58)
    shirt_mat = make_fabric_material("Char_Shirt_Mat", (0.16, 0.25, 0.38, 1.0))
    pants_mat = make_fabric_material("Char_Pants_Mat", (0.38, 0.33, 0.28, 1.0))
    shoes_mat = make_simple_pbr("Char_Shoes_Mat", (0.14, 0.14, 0.16, 1.0), roughness=0.45)
    hair_mat = make_simple_pbr("Char_Hair_Mat", (0.14, 0.10, 0.08, 1.0), roughness=0.72)

    if use_stream and stream_data is not None:
        chair_names = [str(n) for n in stream_data["chair_names"].tolist()]
        chair_pos = stream_data["chair_pos"]    # (T, K, 3)
        chair_quat = stream_data["chair_quat"]  # (T, K, 4) [w, x, y, z]
        chair_idx_map = {n: ci for ci, n in enumerate(chair_names)}

        for idx, item in enumerate(objects):
            ply_path = Path(item["clean_ply"])
            if not ply_path.exists():
                continue
            label = item.get("label", "")
            is_movable = item["name"] in chair_idx_map
            obj = import_mesh(ply_path, item["name"])
            obj.data.materials.clear()
            if is_bedroom:
                apply_bedroom_object_materials(obj, label, make_oak_material, make_fabric_material, make_simple_pbr)
            elif not is_movable or (idx == 0 and "chair" not in label.lower()):
                obj.data.materials.append(oak_table_mat)
            else:
                obj.data.materials.append(oak_chair_mat)
                obj.data.materials.append(cushion_mat)
                c_idx = _compute_chair_cushion_poly_indices_bpy(obj.data)
                if len(c_idx) == len(obj.data.polygons):
                    obj.data.polygons.foreach_set("material_index", c_idx)

            if is_movable:
                ci = chair_idx_map[item["name"]]
                obj.rotation_mode = "QUATERNION"
                # Keyframe exact pose only on start, changing frames, and end for fast clean evaluation
                prev_p = None
                prev_q = None
                for t in range(total_frames):
                    p = chair_pos[t, ci]
                    q = chair_quat[t, ci]
                    changed = (
                        prev_p is None
                        or t == total_frames - 1
                        or float(np.max(np.abs(p - prev_p))) > 1e-4
                        or float(np.max(np.abs(q - prev_q))) > 1e-4
                    )
                    if changed:
                        obj.location = (float(p[0]), float(p[1]), float(p[2]))
                        obj.rotation_quaternion = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
                        obj.keyframe_insert(data_path="location", frame=t + 1)
                        obj.keyframe_insert(data_path="rotation_quaternion", frame=t + 1)
                        prev_p = p
                        prev_q = q
            else:
                com = item.get("world_com_m", [0.0, 0.0, 0.0])
                obj.location = (float(com[0]), float(com[1]), float(com[2]))

        # Build ONE single SMPLX_Character mesh and stream per-frame vertices via handler
        char_mesh = bpy.data.meshes.new("SMPLX_Char_Mesh")
        char_mesh.from_pydata(human_verts[0].tolist(), [], human_faces.tolist())
        char_mesh.update()
        char_obj = bpy.data.objects.new("SMPLX_Character", char_mesh)
        bpy.context.scene.collection.objects.link(char_obj)

        char_mesh.polygons.foreach_set("use_smooth", [True] * len(char_mesh.polygons))
        smplx_poly_zones = _compute_smplx_poly_zones_bpy(
            char_mesh, workspace / "smplx_outfit_zones.npy"
        )
        if smplx_poly_zones is not None and len(smplx_poly_zones) == len(char_mesh.polygons):
            char_mesh.materials.append(skin_mat)
            char_mesh.materials.append(shirt_mat)
            char_mesh.materials.append(pants_mat)
            char_mesh.materials.append(shoes_mat)
            char_mesh.materials.append(hair_mat)
            char_mesh.polygons.foreach_set("material_index", smplx_poly_zones)
        else:
            char_mesh.materials.append(shirt_mat)

        verts_flat = [np.ascontiguousarray(human_verts[t].reshape(-1), dtype=np.float32) for t in range(total_frames)]

        def _stream_human_frame(scn):
            f_idx = max(0, min(len(verts_flat) - 1, int(scn.frame_current) - 1))
            char_mesh.vertices.foreach_set("co", verts_flat[f_idx])
            char_mesh.update()
            char_obj.update_tag()

        bpy.app.handlers.frame_change_pre.clear()
        bpy.app.handlers.frame_change_pre.append(_stream_human_frame)
        print(f"[Blender] Streaming {total_frames} frames with 6 scene objects (fast mode).")
    else:
        oidx_ranges: Dict[int, List[int]] = {}
        for idx, hp in enumerate(human_frames):
            m = re.search(r"oidx_(\d+)", str(hp))
            oidx = int(m.group(1)) if m else 0
            fnum = idx + 1
            if oidx not in oidx_ranges:
                oidx_ranges[oidx] = [fnum, fnum]
            else:
                oidx_ranges[oidx][1] = fnum

        steps = data.get("steps") or []
        moved_oidx_by_name: Dict[str, int] = {}
        chair_name_by_oidx: Dict[int, str] = {}
        if steps:
            for k, st in enumerate(steps):
                oi = 2 * k + 1
                moved_oidx_by_name[st["target_object"]] = oi
                chair_name_by_oidx[oi] = st["target_object"]
        elif data.get("target_object"):
            moved_oidx_by_name[data["target_object"]] = 1
            chair_name_by_oidx[1] = data["target_object"]

        cushion_indices_by_name: Dict[str, List[int]] = {}
        for idx, item in enumerate(objects):
            ply_path = Path(item["clean_ply"])
            if not ply_path.exists():
                continue
            is_table = idx == 0 or "table" in item.get("label", "").lower()
            obj = import_mesh(ply_path, item["name"])
            obj.data.materials.clear()
            if is_table:
                obj.data.materials.append(oak_table_mat)
            else:
                obj.data.materials.append(oak_chair_mat)
                obj.data.materials.append(cushion_mat)
                c_idx = _compute_chair_cushion_poly_indices_bpy(obj.data)
                if len(c_idx) == len(obj.data.polygons):
                    obj.data.polygons.foreach_set("material_index", c_idx)
                    cushion_indices_by_name[item["name"]] = c_idx

            com = item.get("world_com_m", [0.0, 0.0, 0.0])
            obj.location = (float(com[0]), float(com[1]), float(com[2]))
            if item["name"] in moved_oidx_by_name:
                oidx = moved_oidx_by_name[item["name"]]
                if oidx in oidx_ranges:
                    start_f = oidx_ranges[oidx][0]
                    _keyframe_visibility(obj, 1, start_f - 1 if start_f > 1 else 0, total_frames)

        smplx_poly_zones = None

        for frame_idx, h_path in enumerate(human_frames):
            frame_num = frame_idx + 1
            m = re.search(r"oidx_(\d+)", str(h_path))
            oidx = int(m.group(1)) if m else 0
            bpy.ops.wm.ply_import(filepath=str(h_path))
            h_obj = bpy.context.active_object
            if smplx_poly_zones is None:
                smplx_poly_zones = _compute_smplx_poly_zones_bpy(
                    h_obj.data, workspace / "smplx_outfit_zones.npy"
                )
            h_obj.data.polygons.foreach_set("use_smooth", [True] * len(h_obj.data.polygons))
            h_obj.data.materials.clear()
            if smplx_poly_zones is not None and len(smplx_poly_zones) == len(h_obj.data.polygons):
                h_obj.data.materials.append(skin_mat)
                h_obj.data.materials.append(shirt_mat)
                h_obj.data.materials.append(pants_mat)
                h_obj.data.materials.append(shoes_mat)
                h_obj.data.materials.append(hair_mat)
                h_obj.data.polygons.foreach_set("material_index", smplx_poly_zones)
            else:
                h_obj.data.materials.append(shirt_mat)
            _keyframe_visibility(h_obj, frame_num, frame_num, total_frames)

            obj_frame = h_path.with_name(f"{h_path.stem}_object.ply")
            if obj_frame.exists():
                bpy.ops.wm.ply_import(filepath=str(obj_frame))
                o_obj = bpy.context.active_object
                o_obj.data.materials.clear()
                o_obj.data.materials.append(oak_chair_mat)
                o_obj.data.materials.append(cushion_mat)
                cname = chair_name_by_oidx.get(oidx)
                if cname and cname in cushion_indices_by_name:
                    c_idx = cushion_indices_by_name[cname]
                    if len(c_idx) == len(o_obj.data.polygons):
                        o_obj.data.polygons.foreach_set("material_index", c_idx)
                is_last_of_oidx = oidx in oidx_ranges and frame_num == oidx_ranges[oidx][1]
                end_vis = total_frames if is_last_of_oidx else frame_num
                _keyframe_visibility(o_obj, frame_num, end_vis, total_frames)

    scene = bpy.context.scene
    for engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES"):
        try:
            scene.render.engine = engine
            break
        except TypeError:
            continue

    if hasattr(scene, "eevee"):
        if hasattr(scene.eevee, "use_raytracing"):
            scene.eevee.use_raytracing = True
        if hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = 6 if fast_preview else 12

    for vt in ("AgX", "Filmic"):
        try:
            scene.view_settings.view_transform = vt
            break
        except TypeError:
            continue
    for lk in ("AgX - Medium High Contrast", "Medium High Contrast"):
        try:
            scene.view_settings.look = lk
            break
        except TypeError:
            continue

    if fast_preview:
        scene.render.resolution_x = 960
        scene.render.resolution_y = 540
        scene.render.fps = 18
        scene.frame_step = 2
    else:
        scene.render.resolution_x = 1280
        scene.render.resolution_y = 720
        scene.render.fps = 36
        scene.frame_step = 1
    scene.frame_start = 1
    scene.frame_end = total_frames

    blend_out = workspace / "outputs" / "scene_animation.blend"
    blend_out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    print(f"[Blender] Saved {blend_out}")

    if render_mp4:
        mp4_out = workspace / "outputs" / "preview.mp4"
        try:
            scene.render.image_settings.file_format = "FFMPEG"
            scene.render.ffmpeg.format = "MPEG4"
            scene.render.filepath = str(mp4_out)
            bpy.ops.render.render(animation=True)
        except TypeError:
            if hasattr(scene.render.image_settings, "media_type"):
                scene.render.image_settings.media_type = "VIDEO"
                scene.render.ffmpeg.format = "MPEG4"
                scene.render.filepath = str(mp4_out)
                bpy.ops.render.render(animation=True)
            else:
                frames_dir = workspace / "outputs" / "render_frames"
                frames_dir.mkdir(parents=True, exist_ok=True)
                scene.render.image_settings.file_format = "PNG"
                scene.render.filepath = str(frames_dir / "frame_")
                bpy.ops.render.render(animation=True)
        print(f"[Blender] Rendered {mp4_out}")


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Blender Coastal Dining Look-Dev & Importer")
    parser.add_argument("--workspace", type=str, required=True)
    parser.add_argument("--render_mp4", action="store_true")
    parser.add_argument("--dry_check", action="store_true")
    parser.add_argument("--fast_preview", action="store_true")
    parser.add_argument("--scene_preset", type=str, default="auto", choices=["auto", "coastal", "bedroom"])
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    load_scene_and_motion(
        Path(args.workspace),
        render_mp4=args.render_mp4,
        dry_check=args.dry_check,
        scene_preset=args.scene_preset,
        fast_preview=args.fast_preview,
    )
