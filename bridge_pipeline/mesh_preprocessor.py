"""Stage 2: Mesh repair, coordinate alignment, and watertightness guarantee.

Converts raw PartCrafter segmented meshes (Y-up) into Z-up, meter-scale,
center-of-mass-aligned watertight ASCII PLY meshes matching hoifhli_release's
`data/processed_data/rest_object_geo/` schema.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import trimesh


def load_as_single_trimesh(mesh_path: Path) -> trimesh.Trimesh:
    """Load a mesh file and flatten any Scene into a single Trimesh."""
    loaded = trimesh.load(str(mesh_path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        meshes = [
            g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)
        ]
        if not meshes:
            raise ValueError(f"No valid geometry found in {mesh_path}")
        loaded = trimesh.util.concatenate(meshes)
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise ValueError(f"Empty or invalid mesh: {mesh_path}")
    return loaded


def clean_with_pymeshlab(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Optional PyMeshLab cleanup if pymeshlab is installed."""
    try:
        import pymeshlab  # type: ignore
    except ImportError:
        return mesh

    ms = pymeshlab.MeshSet()
    ms.add_mesh(
        pymeshlab.Mesh(
            vertex_matrix=np.asarray(mesh.vertices, dtype=np.float64),
            face_matrix=np.asarray(mesh.faces, dtype=np.int32),
        )
    )
    ms.meshing_remove_duplicate_vertices()
    ms.meshing_remove_duplicate_faces()
    ms.meshing_remove_null_faces()
    ms.meshing_repair_non_manifold_edges()
    ms.meshing_repair_non_manifold_vertices()
    ms.meshing_close_holes(maxholesize=100)
    m = ms.current_mesh()
    return trimesh.Trimesh(vertices=m.vertex_matrix(), faces=m.face_matrix(), process=True)


def ensure_watertight(mesh: trimesh.Trimesh, voxel_resolution: int = 64) -> trimesh.Trimesh:
    """Repair winding/holes and fall back to voxel remeshing if still open."""
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    mesh.merge_vertices()

    mesh = clean_with_pymeshlab(mesh)

    trimesh.repair.fix_inversion(mesh)
    trimesh.repair.fix_winding(mesh)
    trimesh.repair.fix_normals(mesh)
    trimesh.repair.fill_holes(mesh)

    if mesh.is_watertight:
        return mesh

    # Voxel-remeshing fallback guarantees watertight manifold output for TorchSDF
    max_extent = float(np.max(mesh.extents))
    if max_extent <= 1e-6:
        raise ValueError("Degenerate mesh with zero extent.")
    pitch = max_extent / float(voxel_resolution)
    vox = mesh.voxelized(pitch=pitch).fill()
    remeshed = vox.marching_cubes
    remeshed.update_faces(remeshed.nondegenerate_faces())
    remeshed.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(remeshed)
    if not remeshed.is_watertight:
        remeshed = mesh.convex_hull
    return remeshed


def align_y_up_to_z_up(mesh: trimesh.Trimesh, scale_factor: float = 1.0) -> Tuple[trimesh.Trimesh, np.ndarray, float]:
    """Rotate Y-up (PartCrafter) to Z-up (hoifhli_release), center at CoM, return world center & floor height."""
    verts = np.asarray(mesh.vertices, dtype=np.float64) * scale_factor
    # Rotate +90 deg around X: (x, y, z) -> (x, -z, y)
    rot_x90 = np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    verts_zup = verts @ rot_x90.T

    bounds_min = verts_zup.min(axis=0)
    # Shift so object sits cleanly on Z=0 floor before recording world CoM
    verts_zup[:, 2] -= bounds_min[2]
    world_com = verts_zup.mean(axis=0)
    static_height_floor = float(world_com[2])

    # hoifhli_release rest_object_geo/*.ply stores vertices centered at CoM
    rest_verts = verts_zup - world_com
    aligned = trimesh.Trimesh(
        vertices=rest_verts,
        faces=np.asarray(mesh.faces, dtype=np.int64),
        process=False,
    )
    return aligned, world_com, static_height_floor


def write_rest_object_files(
    obj_name: str,
    mesh: trimesh.Trimesh,
    world_com: np.ndarray,
    clean_dir: Path,
    rest_geo_dir: Path,
) -> Tuple[Path, Path]:
    """Export ASCII PLY to clean_dir and hoifhli_release/data/processed_data/rest_object_geo/."""
    clean_dir.mkdir(parents=True, exist_ok=True)
    rest_geo_dir.mkdir(parents=True, exist_ok=True)

    ply_bytes = trimesh.exchange.ply.export_ply(mesh, encoding="ascii")
    clean_ply = clean_dir / f"{obj_name}.ply"
    rest_ply = rest_geo_dir / f"{obj_name}.ply"
    clean_ply.write_bytes(ply_bytes)
    rest_ply.write_bytes(ply_bytes)

    grasp_obj_dir = rest_geo_dir.parent.parent.parent / "grasp_generation" / "objects"
    grasp_obj_dir.mkdir(parents=True, exist_ok=True)
    mesh.export(str(grasp_obj_dir / f"{obj_name}.obj"))

    # Match exact schema of data/processed_data/rest_object_geo/<name>.json
    meta_json = {
        "rest_pose_ori_obj_rot": np.eye(3, dtype=float).tolist(),
        "rest_pose_ori_com_pos": [world_com.tolist()],
        "obj_trans_to_com_pos": [[0.0, 0.0, 0.0]],
    }
    (rest_geo_dir / f"{obj_name}.json").write_text(
        json.dumps(meta_json), encoding="utf-8"
    )
    return clean_ply, rest_ply


def preprocess_directory(
    raw_dir: Path,
    clean_dir: Path,
    hoifhli_dir: Path,
    scale_factor: float = 1.0,
    voxel_resolution: int = 64,
    auto_metric_scale: bool = False,
) -> Dict[str, Any]:
    """Process all segmented meshes in raw_dir and write clean_manifest.json."""
    rest_geo_dir = hoifhli_dir / "data" / "processed_data" / "rest_object_geo"
    raw_manifest_path = raw_dir / "scene_manifest.json"

    entries: List[Dict[str, Any]] = []
    if raw_manifest_path.exists():
        raw_manifest = json.loads(raw_manifest_path.read_text(encoding="utf-8"))
        for obj in raw_manifest.get("objects", []):
            src = Path(obj.get("glb_path") or obj.get("obj_path"))
            if not src.exists():
                src = raw_dir / src.name
            entries.append({"name": obj["name"], "label": obj.get("label", obj["name"]), "path": src})
    else:
        for p in sorted(raw_dir.glob("*")):
            if p.suffix.lower() in {".glb", ".obj", ".ply"} and "composite" not in p.stem:
                entries.append({"name": p.stem, "label": p.stem, "path": p})

    if not entries:
        raise FileNotFoundError(f"No segmented meshes found in {raw_dir}")

    raw_items: List[Tuple[Dict[str, Any], trimesh.Trimesh]] = []
    for item in entries:
        raw_mesh = load_as_single_trimesh(item["path"])
        wt_mesh = ensure_watertight(raw_mesh, voxel_resolution=voxel_resolution)
        raw_items.append((item, wt_mesh))

    eff_scale = float(scale_factor)
    if auto_metric_scale and raw_items:
        # PartCrafter Y-up height maps to Y extents in raw coords; check raw Y height
        max_h = max(float(m.extents[1]) for _, m in raw_items)
        if 0.05 < max_h < 0.95:
            eff_scale = max(1.2, min(3.2, 1.15 / max_h))
            print(f"[Preprocess] Auto metric scale_factor={eff_scale:.2f} (raw max height={max_h:.3f})")

    cleaned_objects: List[Dict[str, Any]] = []
    for item, wt_mesh in raw_items:
        obj_name = item["name"]
        aligned_mesh, world_com, static_height = align_y_up_to_z_up(
            wt_mesh, scale_factor=eff_scale
        )
        clean_ply, rest_ply = write_rest_object_files(
            obj_name, aligned_mesh, world_com, clean_dir, rest_geo_dir
        )

        bounds = np.asarray(aligned_mesh.bounds, dtype=float)
        extents = bounds[1] - bounds[0]
        cleaned_objects.append(
            {
                "name": obj_name,
                "label": item["label"],
                "clean_ply": str(clean_ply),
                "rest_geo_ply": str(rest_ply),
                "is_watertight": bool(aligned_mesh.is_watertight),
                "num_vertices": int(len(aligned_mesh.vertices)),
                "num_faces": int(len(aligned_mesh.faces)),
                "extents_m": extents.tolist(),
                "world_com_m": world_com.tolist(),
                "static_height_floor": static_height,
            }
        )
        print(
            f"[Preprocess] {obj_name}: watertight={aligned_mesh.is_watertight}, "
            f"extents={np.round(extents, 3).tolist()} m, floor_h={static_height:.3f} m"
        )

    clean_manifest = {"objects": cleaned_objects}
    (clean_dir / "clean_manifest.json").write_text(
        json.dumps(clean_manifest, indent=2), encoding="utf-8"
    )
    return clean_manifest


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Stage 2: Mesh Preprocessor")
    parser.add_argument("--raw_dir", type=str, default=str(root / "workspace" / "raw_meshes"))
    parser.add_argument("--clean_dir", type=str, default=str(root / "workspace" / "clean_meshes"))
    parser.add_argument("--hoifhli_dir", type=str, default=str(root / "hoifhli_release"))
    parser.add_argument("--scale_factor", type=float, default=1.0)
    parser.add_argument("--voxel_resolution", type=int, default=64)
    parser.add_argument("--auto_metric_scale", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    preprocess_directory(
        raw_dir=Path(args.raw_dir),
        clean_dir=Path(args.clean_dir),
        hoifhli_dir=Path(args.hoifhli_dir),
        scale_factor=args.scale_factor,
        voxel_resolution=args.voxel_resolution,
        auto_metric_scale=args.auto_metric_scale,
    )


if __name__ == "__main__":
    main()
