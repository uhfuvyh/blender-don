"""Generate clean, watertight, real-scale 3D bedroom furniture meshes from reference photo.

Matches the luxury bedroom layout:
- `scene_obj_00` (`platform_bed`, static): upholstered dusty-rose boucle platform bed
  with twin rounded headboard cushions, mattress, sleeping pillows, throw blanket (~1.88x2.12x1.14m).
- `scene_obj_01` (`nightstand_table`, movable): round fluted wood bedside table with
  marble top (~0.56x0.56x0.62m) on the left of the bed.
- `scene_obj_02` (`vanity_table`, movable): white console vanity table with brass rail &
  tapered legs (~0.84x0.44x0.77m) on the right of the bed.

Outputs clean ASCII PLYs to `workspace_bedroom/clean_meshes/` and registers them
into `hoifhli_release/data/processed_data/rest_object_geo/` + `grasp_generation/objects/`.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import trimesh

from build_dining_meshes import _make_rounded_box, _make_tapered_prism


def _make_rounded_cylinder(
    radius: float,
    height: float,
    center: Tuple[float, float, float],
    sections: int = 28,
) -> trimesh.Trimesh:
    """Create a subdivided watertight cylinder centered at `center`."""
    cyl = trimesh.creation.cylinder(radius=radius, height=height, sections=sections)
    cyl.apply_translation(center)
    trimesh.repair.fix_normals(cyl)
    return cyl


def build_platform_bed() -> trimesh.Trimesh:
    """Build upholstered platform bed (~1.88m x 2.12m x 1.14m), foot at -Y, headboard at +Y."""
    parts: List[trimesh.Trimesh] = []

    # Low padded boucle bed frame base (Z = 0.03 .. 0.31, sitting cleanly above tiny feet)
    parts.append(_make_rounded_box((1.88, 2.04, 0.28), (0.0, 0.02, 0.17), bevel=0.04))

    # 4 recessed short dark wood plinth feet touching Z=0
    for fx in (-0.82, 0.82):
        for fy in (-0.90, 0.94):
            parts.append(_make_rounded_cylinder(0.035, 0.04, (fx, fy, 0.02), sections=12))

    # Plush mattress (Z = 0.28 .. 0.52)
    parts.append(_make_rounded_box((1.66, 1.94, 0.24), (0.0, 0.01, 0.40), bevel=0.045))

    # Folded mocha throw blanket draped across foot of bed (Z = 0.30 .. 0.545, Y = -0.96 .. -0.34)
    parts.append(_make_rounded_box((1.72, 0.62, 0.25), (0.0, -0.65, 0.415), bevel=0.04))

    # Twin rounded-top boucle headboard panels at +Y = +0.96 (Z = 0.28 .. 1.14)
    for hx in (-0.47, 0.47):
        parts.append(_make_rounded_box((0.91, 0.18, 0.86), (hx, 0.96, 0.71), bevel=0.085))

    # Two white sleeping pillows + central accent pillow against headboard
    for px in (-0.42, 0.42):
        parts.append(_make_rounded_box((0.68, 0.36, 0.15), (px, 0.68, 0.595), bevel=0.05))
    parts.append(_make_rounded_box((0.46, 0.22, 0.14), (0.0, 0.52, 0.59), bevel=0.04))

    bed = trimesh.util.concatenate(parts)
    v, f = trimesh.remesh.subdivide_to_size(bed.vertices, bed.faces, max_edge=0.075, max_iter=5)
    bed = trimesh.Trimesh(vertices=v, faces=f, process=True)
    trimesh.repair.fix_normals(bed)
    return bed


def build_nightstand_table() -> trimesh.Trimesh:
    """Build round fluted wood nightstand with marble top (~0.56m dia x 0.62m tall)."""
    parts: List[trimesh.Trimesh] = []

    # Dark recessed floor plinth (Z = 0.00 .. 0.05)
    parts.append(_make_rounded_cylinder(0.22, 0.05, (0.0, 0.0, 0.025), sections=28))

    # Main fluted drum cabinet body (Z = 0.05 .. 0.57)
    parts.append(_make_rounded_cylinder(0.255, 0.52, (0.0, 0.0, 0.31), sections=32))

    # Subtle vertical wood flutes around perimeter (24 flutes matching photo)
    for k in range(24):
        ang = 2.0 * np.pi * k / 24.0
        r = 0.252
        parts.append(
            _make_tapered_prism(
                np.array([r * np.cos(ang), r * np.sin(ang), 0.06]),
                np.array([r * np.cos(ang), r * np.sin(ang), 0.56]),
                (0.014, 0.014),
                (0.014, 0.014),
                sections=6,
            )
        )

    # Marble tabletop overhang disk (Z = 0.57 .. 0.62, radius 0.28 -> dia 0.56m)
    parts.append(_make_rounded_cylinder(0.28, 0.05, (0.0, 0.0, 0.595), sections=32))

    tbl = trimesh.util.concatenate(parts)
    v, f = trimesh.remesh.subdivide_to_size(tbl.vertices, tbl.faces, max_edge=0.055, max_iter=5)
    tbl = trimesh.Trimesh(vertices=v, faces=f, process=True)
    trimesh.repair.fix_normals(tbl)
    return tbl


def build_vanity_table() -> trimesh.Trimesh:
    """Build sleek white dressing/vanity console table with brass legs (~0.84m x 0.44m x 0.77m)."""
    parts: List[trimesh.Trimesh] = []

    # Matte white drawer box top apron (Z = 0.61 .. 0.77)
    parts.append(_make_rounded_box((0.84, 0.44, 0.16), (0.0, 0.0, 0.69), bevel=0.012))

    # Recessed thin brass pull accent strip along front edge (-Y)
    parts.append(_make_rounded_box((0.46, 0.018, 0.020), (0.0, -0.222, 0.68), bevel=0.004))

    # 4 slender tapered brushed-brass/wood legs (Z = 0.00 .. 0.615)
    leg_coords = [
        (-0.37, -0.17),
        ( 0.37, -0.17),
        (-0.37,  0.17),
        ( 0.37,  0.17),
    ]
    for lx, ly in leg_coords:
        parts.append(
            _make_tapered_prism(
                np.array([lx, ly, 0.0]),
                np.array([lx * 0.96, ly * 0.94, 0.615]),
                (0.016, 0.016),
                (0.022, 0.022),
                sections=10,
            )
        )

    # Rear lower stretcher rail linking back legs at Z = 0.18 for visual solidity
    parts.append(
        _make_tapered_prism(
            np.array([-0.37, 0.165, 0.18]),
            np.array([ 0.37, 0.165, 0.18]),
            (0.011, 0.011),
            (0.011, 0.011),
            sections=8,
        )
    )

    vanity = trimesh.util.concatenate(parts)
    v, f = trimesh.remesh.subdivide_to_size(vanity.vertices, vanity.faces, max_edge=0.055, max_iter=5)
    vanity = trimesh.Trimesh(vertices=v, faces=f, process=True)
    trimesh.repair.fix_normals(vanity)
    return vanity


def export_bedroom_scene(clean_dir: Path, hoifhli_dir: Path) -> Dict[str, Any]:
    """Generate all 3 watertight bedroom furniture meshes, align to rest_object_geo, write manifest."""
    clean_dir.mkdir(parents=True, exist_ok=True)
    rest_geo_dir = hoifhli_dir / "data" / "processed_data" / "rest_object_geo"
    grasp_obj_dir = hoifhli_dir / "grasp_generation" / "objects"
    rest_geo_dir.mkdir(parents=True, exist_ok=True)
    grasp_obj_dir.mkdir(parents=True, exist_ok=True)

    # Bedroom layout matching reference photo (camera from -Y looking +Y at headboard)
    specs = [
        ("scene_obj_00", "platform_bed", build_platform_bed(), np.array([0.0, 1.05])),
        ("scene_obj_01", "nightstand_table", build_nightstand_table(), np.array([-1.32, 1.52])),
        ("scene_obj_02", "vanity_table", build_vanity_table(), np.array([1.46, 1.52])),
    ]

    cleaned_objects: List[Dict[str, Any]] = []
    for name, label, mesh, target_xy in specs:
        verts = np.asarray(mesh.vertices, dtype=np.float64)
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
            f"[BedroomMeshes] {name} ({label}): verts={len(aligned.vertices)}, "
            f"watertight={aligned.is_watertight}, extents={np.round(extents, 3).tolist()}, "
            f"world_com={np.round(world_com, 3).tolist()}"
        )

    manifest = {"objects": cleaned_objects}
    manifest_path = clean_dir / "clean_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[BedroomMeshes] Saved manifest to {manifest_path}")
    return manifest


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Generate clean watertight bedroom furniture meshes")
    parser.add_argument("--clean_dir", type=str, default=str(root / "workspace_bedroom" / "clean_meshes"))
    parser.add_argument("--hoifhli_dir", type=str, default=str(root / "hoifhli_release"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    export_bedroom_scene(Path(args.clean_dir), Path(args.hoifhli_dir))
