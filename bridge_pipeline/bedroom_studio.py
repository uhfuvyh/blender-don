"""Luxury Bedroom Look-Dev Studio & Furniture Material Assigner for Blender 5.1+.

Matches the aesthetic of the user's bedroom reference photo:
- Cream veined marble floor + geometric diamond area rug
- Warm plaster back wall with terracotta arch, three cream molded arches with floral relief,
  and terracotta panel + round brushed-brass mirror
- Recessed tray ceiling with warm cove glow, circular medallion, and 4 smoked-glass globe pendants
- Floor-to-ceiling sheer cream curtains framing left and right sides
- Multi-material PBR zones for `platform_bed`, `nightstand_table`, and `vanity_table`
"""

from typing import Callable, List, Tuple

import bpy  # type: ignore
import numpy as np


def _make_marble_material(name: str, base_rgba: Tuple[float, float, float, float], vein_rgba: Tuple[float, float, float, float], roughness: float = 0.25) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.22

    tc = nt.nodes.new("ShaderNodeTexCoord")
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.inputs["Scale"].default_value = 2.4
    wave.inputs["Distortion"].default_value = 6.5
    wave.inputs["Detail"].default_value = 6.0

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[0].color = base_rgba
    ramp.color_ramp.elements[1].position = 0.88
    ramp.color_ramp.elements[1].color = vein_rgba

    nt.links.new(tc.outputs["Object"], wave.inputs["Vector"])
    nt.links.new(wave.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_rug_material() -> bpy.types.Material:
    mat = bpy.data.materials.new(name="Diamond_Rug_Mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.94
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.55

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Rotation"].default_value = (0.0, 0.0, np.deg2rad(45.0))
    mapping.inputs["Scale"].default_value = (4.5, 4.5, 1.0)

    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.0
    brick.inputs["Color1"].default_value = (0.76, 0.72, 0.65, 1.0)
    brick.inputs["Color2"].default_value = (0.74, 0.70, 0.63, 1.0)
    brick.inputs["Mortar"].default_value = (0.42, 0.35, 0.29, 1.0)
    brick.inputs["Scale"].default_value = 1.4
    brick.inputs["Mortar Size"].default_value = 0.045
    brick.inputs["Mortar Smooth"].default_value = 0.15
    brick.inputs["Row Height"].default_value = 1.0
    brick.inputs["Brick Width"].default_value = 1.0

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.12
    bump.inputs["Distance"].default_value = 0.005

    nt.links.new(tc.outputs["Object"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], brick.inputs["Vector"])
    nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(brick.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_metal_material(name: str, rgba: Tuple[float, float, float, float], roughness: float = 0.26, metallic: float = 0.92) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Metallic"].default_value = metallic
        bsdf.inputs["Roughness"].default_value = roughness
    return mat


def setup_bedroom_studio(
    focus_xy: Tuple[float, float],
    total_frames: int,
    make_fabric_fn: Callable,
    make_simple_fn: Callable,
) -> None:
    """Build architectural interior walls, tray ceiling, pendants, mirror, rug, curtains & lights."""
    scene = bpy.context.scene
    world = bpy.data.worlds.new("BedroomWorld")
    scene.world = world
    world.use_nodes = True
    wnodes = world.node_tree.nodes
    wlinks = world.node_tree.links
    wnodes.clear()
    wout = wnodes.new("ShaderNodeOutputWorld")
    wbg = wnodes.new("ShaderNodeBackground")
    wbg.inputs["Color"].default_value = (0.86, 0.80, 0.72, 1.0)
    wbg.inputs["Strength"].default_value = 0.35
    wlinks.new(wbg.outputs["Background"], wout.inputs["Surface"])

    # Materials
    marble_floor_mat = _make_marble_material(
        "Marble_Floor_Mat",
        (0.86, 0.83, 0.78, 1.0),
        (0.77, 0.73, 0.67, 1.0),
        roughness=0.22,
    )
    cream_wall_mat = make_fabric_fn("Cream_Plaster_Mat", (0.84, 0.78, 0.70, 1.0))
    terracotta_mat = make_fabric_fn("Terracotta_Arch_Mat", (0.44, 0.21, 0.16, 1.0))
    trim_mat = make_simple_fn("Arch_Molding_Mat", (0.88, 0.83, 0.76, 1.0), roughness=0.45)
    brass_mat = _make_metal_material("Brushed_Brass_Mat", (0.78, 0.63, 0.35, 1.0), roughness=0.26, metallic=0.92)
    mirror_mat = _make_metal_material("Vanity_Mirror_Mat", (0.88, 0.86, 0.84, 1.0), roughness=0.03, metallic=1.0)
    cove_glow_mat = make_simple_fn("Tray_Cove_Glow", (1.0, 0.82, 0.58, 1.0), roughness=0.5, emission=2.6)
    glass_smoke_mat = make_simple_fn("Smoked_Glass_Mat", (0.42, 0.36, 0.31, 1.0), roughness=0.14)
    curtain_mat = make_fabric_fn("Sheer_Curtain_Mat", (0.86, 0.82, 0.76, 1.0))

    # 1. Cream marble floor
    bpy.ops.mesh.primitive_plane_add(size=18.0, location=(0.0, 0.8, 0.0))
    floor = bpy.context.active_object
    floor.name = "MarbleFloor"
    floor.data.materials.append(marble_floor_mat)

    # 2. Geometric diamond area rug under bed (sitting at Z = 0.004m)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.78, 0.003))
    rug = bpy.context.active_object
    rug.name = "DiamondRug"
    rug.scale = (2.60, 2.50, 0.006)
    rug.data.materials.append(_make_rug_material())

    # 3. Back Plaster Wall (Y = +2.38m)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 2.38, 1.65))
    back_wall = bpy.context.active_object
    back_wall.name = "BedroomBackWall"
    back_wall.scale = (6.8, 0.16, 3.30)
    back_wall.data.materials.append(cream_wall_mat)

    # Terracotta arch panel on left behind nightstand (X = -1.36)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-1.36, 2.28, 1.25))
    arch_l_rect = bpy.context.active_object
    arch_l_rect.name = "TerracottaPanelLeft"
    arch_l_rect.scale = (0.72, 0.03, 2.40)
    arch_l_rect.data.materials.append(terracotta_mat)

    bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.36, depth=0.03, location=(-1.36, 2.28, 2.45), rotation=(np.deg2rad(90.0), 0.0, 0.0))
    arch_l_top = bpy.context.active_object
    arch_l_top.name = "TerracottaArchCapLeft"
    arch_l_top.data.materials.append(terracotta_mat)

    # Three cream arched relief bays behind the bed (X = -0.62, 0.0, +0.62)
    for k, ax in enumerate((-0.62, 0.0, 0.62)):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(ax, 2.285, 1.25))
        panel = bpy.context.active_object
        panel.name = f"CreamArchBay_{k}"
        panel.scale = (0.56, 0.02, 2.40)
        panel.data.materials.append(trim_mat)

        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.28, depth=0.02, location=(ax, 2.285, 2.45), rotation=(np.deg2rad(90.0), 0.0, 0.0))
        cap = bpy.context.active_object
        cap.name = f"CreamArchCap_{k}"
        cap.data.materials.append(trim_mat)

    # Right terracotta rectangular panel behind vanity + vertical cove LED strip (X = +1.46)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(1.46, 2.28, 1.55))
    panel_r = bpy.context.active_object
    panel_r.name = "TerracottaPanelRight"
    panel_r.scale = (0.98, 0.03, 3.00)
    panel_r.data.materials.append(terracotta_mat)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.95, 2.285, 1.55))
    led_strip = bpy.context.active_object
    led_strip.name = "RightWallCoveLED"
    led_strip.scale = (0.02, 0.02, 2.85)
    led_strip.data.materials.append(cove_glow_mat)

    # 4. Round brushed-brass mirror above vanity (+1.46, 2.25, 1.48)
    bpy.ops.mesh.primitive_cylinder_add(vertices=36, radius=0.40, depth=0.018, location=(1.46, 2.25, 1.48), rotation=(np.deg2rad(90.0), 0.0, 0.0))
    mirror = bpy.context.active_object
    mirror.name = "RoundVanityMirror"
    mirror.data.materials.append(mirror_mat)

    bpy.ops.mesh.primitive_torus_add(major_radius=0.41, minor_radius=0.018, major_segments=42, minor_segments=12, location=(1.46, 2.25, 1.48), rotation=(np.deg2rad(90.0), 0.0, 0.0))
    mirror_rim = bpy.context.active_object
    mirror_rim.name = "RoundVanityMirrorRim"
    mirror_rim.data.materials.append(brass_mat)

    # 5. Continuous floor-to-ceiling sheer curtains + outer warm glow planes on X = -2.75 and X = +2.75
    sheer_back_mat = make_simple_fn("Curtain_Back_Glow", (0.94, 0.90, 0.84, 1.0), roughness=0.9, emission=0.42)
    for side_tag, cx, ox in (("Left", -2.72, -2.88), ("Right", 2.72, 2.88)):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(ox, 0.65, 1.62))
        back_drape = bpy.context.active_object
        back_drape.name = f"CurtainBackGlow_{side_tag}"
        back_drape.scale = (0.04, 3.8, 3.25)
        back_drape.data.materials.append(sheer_back_mat)

        for fold in range(20):
            fy = -1.05 + fold * 0.175
            bpy.ops.mesh.primitive_cylinder_add(vertices=14, radius=0.10, depth=3.20, location=(cx, fy, 1.60))
            drape = bpy.context.active_object
            drape.name = f"Curtain_{side_tag}_{fold}"
            drape.scale = (0.48, 1.18, 1.0)
            drape.data.materials.append(curtain_mat)

    # 6. Recessed Tray Ceiling + Medallion + 4 Smoked Glass Globe Pendants
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.90, 3.16))
    ceil_top = bpy.context.active_object
    ceil_top.name = "CeilingTrayTop"
    ceil_top.scale = (5.8, 3.6, 0.08)
    ceil_top.data.materials.append(trim_mat)

    # Cove trim strips framing recessed ceiling glow
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 1.98, 3.06))
    cove_bar = bpy.context.active_object
    cove_bar.name = "CeilingCoveGlowBar"
    cove_bar.scale = (3.4, 0.05, 0.05)
    cove_bar.data.materials.append(cove_glow_mat)

    # Medallion ring above bed
    bpy.ops.mesh.primitive_torus_add(major_radius=0.62, minor_radius=0.03, major_segments=36, minor_segments=10, location=(0.0, 0.82, 3.11))
    medallion = bpy.context.active_object
    medallion.name = "CeilingMedallion"
    medallion.data.materials.append(trim_mat)

    # 4 smoked glass pendant globes with thin brass rods
    pendant_specs = [
        (-0.20, 0.92, 2.38, 0.11),
        ( 0.00, 0.72, 2.15, 0.12),
        ( 0.22, 0.94, 2.48, 0.11),
        ( 0.10, 0.62, 2.28, 0.105),
    ]
    for idx_p, (px, py, pz, pr) in enumerate(pendant_specs):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, radius=pr, location=(px, py, pz))
        globe = bpy.context.active_object
        globe.name = f"PendantGlobe_{idx_p}"
        globe.data.materials.append(glass_smoke_mat)

        rod_len = 3.12 - pz
        bpy.ops.mesh.primitive_cylinder_add(radius=0.006, depth=rod_len, location=(px, py, pz + 0.5 * rod_len))
        rod = bpy.context.active_object
        rod.name = f"PendantRod_{idx_p}"
        rod.data.materials.append(brass_mat)

    # 7. Decorative pleated cream vanity stool tucked gracefully to the far right corner (+2.22, 1.48)
    #    (far clear of the vanity pull path around X=+1.46)
    bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.21, depth=0.41, location=(2.22, 1.48, 0.225))
    stool = bpy.context.active_object
    stool.name = "CreamVanityStool"
    stool.data.materials.append(curtain_mat)
    bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.20, depth=0.035, location=(2.22, 1.48, 0.0175))
    stool_base = bpy.context.active_object
    stool_base.name = "CreamVanityStoolBase"
    stool_base.data.materials.append(brass_mat)

    # 8. Warm sunlit bedroom lighting rig
    # Afternoon window sun from Left (-X) casting soft diagonal rays across back wall & bed
    bpy.ops.object.light_add(type="SUN", location=(-4.0, 0.5, 4.2), rotation=(np.deg2rad(54.0), np.deg2rad(-44.0), np.deg2rad(-15.0)))
    sun = bpy.context.active_object
    sun.name = "BedroomSun"
    sun.data.energy = 2.05
    sun.data.angle = np.deg2rad(4.0)
    sun.data.color = (1.0, 0.94, 0.85)

    # Warm left/right sheer curtain window softboxes
    bpy.ops.object.light_add(type="AREA", location=(-3.6, 0.8, 1.75), rotation=(0.0, np.deg2rad(-82.0), 0.0))
    win_l = bpy.context.active_object
    win_l.name = "WindowFillLeft"
    win_l.data.energy = 260.0
    win_l.data.size = 3.2
    win_l.data.color = (1.0, 0.95, 0.88)

    bpy.ops.object.light_add(type="AREA", location=(3.6, 0.8, 1.75), rotation=(0.0, np.deg2rad(82.0), 0.0))
    win_r = bpy.context.active_object
    win_r.name = "WindowFillRight"
    win_r.data.energy = 220.0
    win_r.data.size = 3.2
    win_r.data.color = (1.0, 0.96, 0.91)

    # Overhead warm pendant & ceiling bounce
    bpy.ops.object.light_add(type="AREA", location=(0.0, 0.8, 2.75))
    ceil_fill = bpy.context.active_object
    ceil_fill.name = "CeilingAmbient"
    ceil_fill.data.energy = 150.0
    ceil_fill.data.size = 2.4
    ceil_fill.data.color = (1.0, 0.88, 0.74)

    # Soft front camera bounce fill so human faces and dark wood grain read clearly
    bpy.ops.object.light_add(type="AREA", location=(0.0, -3.5, 2.3))
    front_fill = bpy.context.active_object
    front_fill.name = "FrontBounce"
    front_fill.data.energy = 140.0
    front_fill.data.size = 4.2
    front_fill.data.color = (0.98, 0.94, 0.89)

    # 9. Front bedroom architectural camera matching reference photo framing, with gentle glide
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(-0.15, 0.85, 0.80))
    target_empty = bpy.context.active_object
    target_empty.name = "CameraTarget"

    bpy.ops.object.camera_add(location=(0.18, -3.85, 2.05))
    cam = bpy.context.active_object
    cam.data.lens = 25.0
    track = cam.constraints.new(type="TRACK_TO")
    track.target = target_empty
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"
    scene.camera = cam

    mid_f = max(2, total_frames // 2)
    cam.location = (0.18, -3.85, 2.02)
    cam.keyframe_insert(data_path="location", frame=1)
    cam.location = (-0.35, -3.70, 2.28)
    cam.keyframe_insert(data_path="location", frame=mid_f)
    cam.location = (-0.65, -3.80, 2.15)
    cam.keyframe_insert(data_path="location", frame=total_frames)


def apply_bedroom_object_materials(
    obj: bpy.types.Object,
    label: str,
    make_oak_fn: Callable,
    make_fabric_fn: Callable,
    make_simple_fn: Callable,
) -> None:
    """Assign authentic photo-matched PBR material zones in local rest coordinates."""
    mesh = obj.data
    mesh.materials.clear()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))

    lbl = label.lower()
    if "bed" in lbl:
        boucle_mat = make_fabric_fn("Bed_Boucle_Mat", (0.56, 0.37, 0.31, 1.0))
        linen_mat = make_fabric_fn("Bed_Linen_Mat", (0.87, 0.84, 0.80, 1.0))
        throw_mat = make_fabric_fn("Bed_Throw_Mat", (0.31, 0.19, 0.13, 1.0))
        accent_mat = make_fabric_fn("Bed_Gold_Pillow_Mat", (0.74, 0.60, 0.41, 1.0))
        mesh.materials.append(boucle_mat)   # 0
        mesh.materials.append(linen_mat)    # 1
        mesh.materials.append(throw_mat)    # 2
        mesh.materials.append(accent_mat)   # 3

        zs = [v.co.z for v in mesh.vertices]
        z_floor = min(zs)
        y_max = max(v.co.y for v in mesh.vertices)
        idxs: List[int] = []
        for p in mesh.polygons:
            cx, cy = p.center.x, p.center.y
            cz = p.center.z - z_floor
            if cy >= (y_max - 0.22):
                idxs.append(0)
            elif abs(cx) < 0.24 and (y_max - 0.56) <= cy <= (y_max - 0.28) and cz >= 0.50:
                idxs.append(3)
            elif cy <= (y_max - 1.32) and cz >= 0.315 and abs(cx) <= 0.865:
                idxs.append(2)
            elif cz <= 0.312 or abs(cx) >= 0.86:
                idxs.append(0)
            else:
                idxs.append(1)
        mesh.polygons.foreach_set("material_index", idxs)

    elif "nightstand" in lbl:
        walnut_mat = make_oak_fn("Nightstand_Walnut_Mat", tint=(0.64, 0.44, 0.28))
        marble_top_mat = _make_marble_material(
            "Nightstand_Marble_Mat",
            (0.90, 0.88, 0.84, 1.0),
            (0.60, 0.56, 0.50, 1.0),
            roughness=0.18,
        )
        mesh.materials.append(walnut_mat)      # 0
        mesh.materials.append(marble_top_mat)  # 1
        z_max = max(v.co.z for v in mesh.vertices)
        idxs = [1 if p.center.z >= (z_max - 0.052) else 0 for p in mesh.polygons]
        mesh.polygons.foreach_set("material_index", idxs)

    elif "vanity" in lbl:
        white_lacquer_mat = make_simple_fn("Vanity_White_Mat", (0.89, 0.87, 0.84, 1.0), roughness=0.28)
        brass_leg_mat = _make_metal_material("Vanity_Brass_Mat", (0.76, 0.60, 0.34, 1.0), roughness=0.28, metallic=0.90)
        mesh.materials.append(white_lacquer_mat)  # 0
        mesh.materials.append(brass_leg_mat)      # 1
        z_max = max(v.co.z for v in mesh.vertices)
        idxs = [
            0 if (p.center.z >= (z_max - 0.165) and p.center.y >= -0.222) else 1
            for p in mesh.polygons
        ]
        mesh.polygons.foreach_set("material_index", idxs)
    else:
        mesh.materials.append(make_oak_fn("Bedroom_Wood_Mat"))
