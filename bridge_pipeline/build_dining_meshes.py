"""Generate clean, watertight, realistic-proportion dining table and chair meshes.

Matches the layout of the user's dining-room photo (1 central oak table + 4
curved-back dining chairs) at true metric scale (table ~0.76 m tall, chairs
~0.84 m tall so backrest top rails match natural human hand-pull height).
Outputs clean ASCII PLY files to `workspace/clean_meshes/` and registers them
into `hoifhli_release/data/processed_data/rest_object_geo/` + `grasp_generation/objects/`.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import trimesh


def _make_tapered_prism(
    p0: np.ndarray,
    p1: np.ndarray,
    r0: Tuple[float, float],
    r1: Tuple[float, float],
    sections: int = 8,
) -> trimesh.Trimesh:
    """Create a watertight tapered strut connecting p0 -> p1."""
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    if length < 1e-6:
        raise ValueError("Zero-length prism")
    z_axis = vec / length
    up_ref = np.array([1.0, 0.0, 0.0]) if abs(z_axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(up_ref, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)

    angles = np.linspace(0.0, 2.0 * np.pi, sections, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    ring0 = p0[None, :] + (r0[0] * cos_a[:, None]) * x_axis[None, :] + (r0[1] * sin_a[:, None]) * y_axis[None, :]
    ring1 = p1[None, :] + (r1[0] * cos_a[:, None]) * x_axis[None, :] + (r1[1] * sin_a[:, None]) * y_axis[None, :]

    verts = np.vstack([ring0, ring1, p0[None, :], p1[None, :]])
    c0_idx = 2 * sections
    c1_idx = 2 * sections + 1

    faces = []
    for i in range(sections):
        j = (i + 1) % sections
        # Side quad -> 2 triangles (outward winding)
        faces.append([i, j, sections + j])
        faces.append([i, sections + j, sections + i])
        # Bottom cap (normal -z_axis)
        faces.append([c0_idx, j, i])
        # Top cap (normal +z_axis)
        faces.append([c1_idx, sections + i, sections + j])

    m = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=True)
    trimesh.repair.fix_normals(m)
    return m


def _make_rounded_box(extents: Tuple[float, float, float], center: Tuple[float, float, float], bevel: float = 0.015) -> trimesh.Trimesh:
    """Create a chamfered/beveled box with outward normals."""
    sx, sy, sz = extents
    box = trimesh.creation.box(extents=(sx, sy, sz))
    # Subdivide once & apply gentle Laplacian smoothing on corners via radial bevel clamping
    verts = box.vertices.copy()
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    inner = np.array([max(hx - bevel, 0.0), max(hy - bevel, 0.0), max(hz - bevel, 0.0)])
    # Use a slightly finer grid box by subdividing before beveling
    sub = box.subdivide().subdivide()
    v = sub.vertices.copy()
    clamped = np.clip(v, -inner, inner)
    delta = v - clamped
    dnorm = np.linalg.norm(delta, axis=1, keepdims=True)
    mask = dnorm[:, 0] > 1e-6
    v[mask] = clamped[mask] + (delta[mask] / dnorm[mask]) * bevel
    out = trimesh.Trimesh(vertices=v, faces=sub.faces.copy(), process=True)
    out.apply_translation(center)
    trimesh.repair.fix_normals(out)
    return out


def _make_curved_backrest(
    center_xy: Tuple[float, float],
    radius_x: float,
    radius_y: float,
    z_bot: float,
    z_top: float,
    thickness: float,
    theta_start_deg: float = 110.0,
    theta_end_deg: float = 250.0,
    segments: int = 24,
) -> trimesh.Trimesh:
    """Create a watertight curved horseshoe backrest/armrest rail facing +X (back at -X)."""
    thetas = np.deg2rad(np.linspace(theta_start_deg, theta_end_deg, segments + 1))
    outer_rx = radius_x + thickness * 0.5
    inner_rx = max(radius_x - thickness * 0.5, 0.05)
    outer_ry = radius_y + thickness * 0.5
    inner_ry = max(radius_y - thickness * 0.5, 0.05)

    cx, cy = center_xy
    # 4 rings: inner_bot, outer_bot, outer_top, inner_top
    verts = []
    for i, th in enumerate(thetas):
        c, s = np.cos(th), np.sin(th)
        # Drop height gently at armrest tips
        t_frac = abs((i / segments) - 0.5) * 2.0  # 0 at center back, 1 at armrest tips
        local_z_bot = z_bot - 0.05 * (t_frac ** 1.6)
        local_z_top = z_top - 0.13 * (t_frac ** 1.8)
        verts.append([cx + inner_rx * c, cy + inner_ry * s, local_z_bot])
        verts.append([cx + outer_rx * c, cy + outer_ry * s, local_z_bot])
        verts.append([cx + outer_rx * c, cy + outer_ry * s, local_z_top])
        verts.append([cx + inner_rx * c, cy + inner_ry * s, local_z_top])

    verts = np.asarray(verts, dtype=np.float64)
    faces = []
    for k in range(segments):
        b0 = 4 * k
        b1 = 4 * (k + 1)
        # Connect ring b0 -> b1 around the 4-vertex cross section (0=ib, 1=ob, 2=ot, 3=it)
        for edge in range(4):
            e_next = (edge + 1) % 4
            v00 = b0 + edge
            v01 = b0 + e_next
            v10 = b1 + edge
            v11 = b1 + e_next
            faces.append([v00, v10, v11])
            faces.append([v00, v11, v01])

    # End caps at k=0 and k=segments
    faces.append([0, 1, 2])
    faces.append([0, 2, 3])
    e0 = 4 * segments
    faces.append([e0 + 0, e0 + 2, e0 + 1])
    faces.append([e0 + 0, e0 + 3, e0 + 2])

    m = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=True)
    trimesh.repair.fix_normals(m)
    return m


def build_dining_table() -> trimesh.Trimesh:
    """Build clean oak dining table (~0.90m x 1.76m x 0.76m) matching the photo."""
    parts = []
    # Tabletop at Z = 0.705 .. 0.760 (76 cm standard dining height)
    parts.append(_make_rounded_box((0.90, 1.76, 0.055), (0.0, 0.0, 0.7325), bevel=0.012))

    # Twin geometric U/V-sled leg frames at y = -0.68 and y = +0.68 (flush Z=0 to 0.705)
    for y_leg in (-0.68, 0.68):
        # Bottom runner bar along X
        parts.append(_make_tapered_prism(
            np.array([-0.26, y_leg, 0.022]),
            np.array([0.26, y_leg, 0.022]),
            (0.022, 0.032),
            (0.022, 0.032),
            sections=8,
        ))
        # Left & right angled legs rising from runner to underside of tabletop
        parts.append(_make_tapered_prism(
            np.array([-0.25, y_leg, 0.030]),
            np.array([-0.36, y_leg, 0.706]),
            (0.026, 0.030),
            (0.032, 0.034),
            sections=8,
        ))
        parts.append(_make_tapered_prism(
            np.array([0.25, y_leg, 0.030]),
            np.array([0.36, y_leg, 0.706]),
            (0.026, 0.030),
            (0.032, 0.034),
            sections=8,
        ))

    # Center longitudinal stretcher bar beneath tabletop for stability
    parts.append(_make_tapered_prism(
        np.array([0.0, -0.67, 0.675]),
        np.array([0.0, 0.67, 0.675]),
        (0.025, 0.035),
        (0.025, 0.035),
        sections=8,
    ))

    table = trimesh.util.concatenate(parts)
    v, f = trimesh.remesh.subdivide_to_size(table.vertices, table.faces, max_edge=0.05, max_iter=6)
    table = trimesh.Trimesh(vertices=v, faces=f, process=True)
    trimesh.repair.fix_normals(table)
    return table


def build_dining_chair(facing_yaw_deg: float = 0.0) -> trimesh.Trimesh:
    """Build curved-back wooden dining chair with cushion (~0.54m x 0.52m x 0.84m).

    Canonical orientation before `facing_yaw_deg`: chair faces +X (backrest at -X).
    """
    parts = []

    # Seat frame & upholstered cushion (Z = 0.415 .. 0.485)
    parts.append(_make_rounded_box((0.46, 0.48, 0.038), (0.01, 0.0, 0.434), bevel=0.010))
    parts.append(_make_rounded_box((0.43, 0.45, 0.040), (0.02, 0.0, 0.472), bevel=0.016))

    # 4 splayed wooden legs (touching Z=0 cleanly)
    leg_specs = [
        (np.array([-0.23, -0.24, 0.0]), np.array([-0.17, -0.19, 0.42])),
        (np.array([-0.23,  0.24, 0.0]), np.array([-0.17,  0.19, 0.42])),
        (np.array([ 0.22, -0.22, 0.0]), np.array([ 0.17, -0.19, 0.42])),
        (np.array([ 0.22,  0.22, 0.0]), np.array([ 0.17,  0.19, 0.42])),
    ]
    for p_bot, p_top in leg_specs:
        parts.append(_make_tapered_prism(p_bot, p_top, (0.017, 0.017), (0.022, 0.022), sections=8))

    # Side/back vertical posts from seat up to curved backrest/armrest rail
    post_specs = [
        # Two rear backrest supports
        (np.array([-0.18, -0.14, 0.45]), np.array([-0.23, -0.15, 0.76])),
        (np.array([-0.18,  0.14, 0.45]), np.array([-0.23,  0.15, 0.76])),
        # Two forward armrest supports
        (np.array([ 0.05, -0.21, 0.45]), np.array([ 0.02, -0.23, 0.68])),
        (np.array([ 0.05,  0.21, 0.45]), np.array([ 0.02,  0.23, 0.68])),
    ]
    for p_bot, p_top in post_specs:
        parts.append(_make_tapered_prism(p_bot, p_top, (0.018, 0.018), (0.019, 0.019), sections=8))

    # Curved horseshoe wooden backrest & armrest rail (top ~0.835m at rear center)
    parts.append(
        _make_curved_backrest(
            center_xy=(0.01, 0.0),
            radius_x=0.235,
            radius_y=0.235,
            z_bot=0.725,
            z_top=0.835,
            thickness=0.042,
            theta_start_deg=88.0,
            theta_end_deg=272.0,
            segments=24,
        )
    )

    chair = trimesh.util.concatenate(parts)
    v, f = trimesh.remesh.subdivide_to_size(chair.vertices, chair.faces, max_edge=0.045, max_iter=6)
    chair = trimesh.Trimesh(vertices=v, faces=f, process=True)
    if abs(facing_yaw_deg) > 1e-4:
        rot = trimesh.transformations.rotation_matrix(
            np.deg2rad(facing_yaw_deg), [0.0, 0.0, 1.0]
        )
        chair.apply_transform(rot)
    trimesh.repair.fix_normals(chair)
    return chair


def export_clean_scene(
    clean_dir: Path,
    hoifhli_dir: Path,
) -> Dict[str, Any]:
    """Generate all 5 watertight objects, align CoM to rest_object_geo, and write manifest."""
    clean_dir.mkdir(parents=True, exist_ok=True)
    rest_geo_dir = hoifhli_dir / "data" / "processed_data" / "rest_object_geo"
    grasp_obj_dir = hoifhli_dir / "grasp_generation" / "objects"
    rest_geo_dir.mkdir(parents=True, exist_ok=True)
    grasp_obj_dir.mkdir(parents=True, exist_ok=True)

    # Exact dining-room layout matching user's photo (table clear of chair legs)
    specs = [
        ("scene_obj_00", "dining_table", build_dining_table(), np.array([0.096, 0.017])),
        ("scene_obj_01", "dining_chair_1", build_dining_chair(facing_yaw_deg=0.0), np.array([-0.74, -0.38])),
        ("scene_obj_02", "dining_chair_2", build_dining_chair(facing_yaw_deg=180.0), np.array([0.93, 0.42])),
        ("scene_obj_03", "dining_chair_3", build_dining_chair(facing_yaw_deg=0.0), np.array([-0.74, 0.42])),
        ("scene_obj_04", "dining_chair_4", build_dining_chair(facing_yaw_deg=180.0), np.array([0.93, -0.38])),
    ]

    cleaned_objects: List[Dict[str, Any]] = []
    for name, label, mesh, target_xy in specs:
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        # Shift Z so min_z == 0, then center at mean vertex (hoifhli_release rest_object_geo convention)
        verts[:, 2] -= verts[:, 2].min()
        local_com = verts.mean(axis=0)
        rest_verts = verts - local_com

        world_com = np.array([float(target_xy[0]), float(target_xy[1]), float(local_com[2])], dtype=np.float64)

        aligned = trimesh.Trimesh(
            vertices=rest_verts,
            faces=np.asarray(mesh.faces, dtype=np.int64),
            process=False,
        )
        trimesh.repair.fix_normals(aligned)

        ply_bytes = trimesh.exchange.ply.export_ply(aligned, encoding="ascii")
        clean_ply = clean_dir / f"{name}.ply"
        rest_ply = rest_geo_dir / f"{name}.ply"
        clean_ply.write_bytes(ply_bytes)
        rest_ply.write_bytes(ply_bytes)
        aligned.export(str(grasp_obj_dir / f"{name}.obj"))

        meta_json = {
            "rest_pose_ori_obj_rot": np.eye(3, dtype=float).tolist(),
            "rest_pose_ori_com_pos": [world_com.tolist()],
            "obj_trans_to_com_pos": [[0.0, 0.0, 0.0]],
        }
        (rest_geo_dir / f"{name}.json").write_text(json.dumps(meta_json), encoding="utf-8")

        bounds = np.asarray(aligned.bounds, dtype=float)
        extents = bounds[1] - bounds[0]
        cleaned_objects.append(
            {
                "name": name,
                "label": label,
                "clean_ply": str(clean_ply),
                "rest_geo_ply": str(rest_ply),
                "is_watertight": bool(aligned.is_watertight),
                "num_vertices": int(len(aligned.vertices)),
                "num_faces": int(len(aligned.faces)),
                "extents_m": extents.tolist(),
                "world_com_m": world_com.tolist(),
                "static_height_floor": float(world_com[2]),
            }
        )
        print(
            f"[DiningMeshes] {name} ({label}): verts={len(aligned.vertices)}, "
            f"watertight={aligned.is_watertight}, extents={np.round(extents, 3).tolist()}, "
            f"world_com={np.round(world_com, 3).tolist()}"
        )

    manifest = {"objects": cleaned_objects}
    manifest_path = clean_dir / "clean_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DiningMeshes] Saved manifest to {manifest_path}")
    return manifest


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Generate clean watertight dining furniture meshes")
    parser.add_argument("--clean_dir", type=str, default=str(root / "workspace" / "clean_meshes"))
    parser.add_argument("--hoifhli_dir", type=str, default=str(root / "hoifhli_release"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    export_clean_scene(Path(args.clean_dir), Path(args.hoifhli_dir))
