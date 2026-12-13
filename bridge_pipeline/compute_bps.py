"""Stage 3: Compute Basis Point Set (BPS) encodings for cleaned meshes.

Matches hoifhli_release/manip/data/cano_traj_dataset.py::compute_object_geo_bps:
- Loads `hoifhli_release/bps.pt` (key `'obj'`, shape `(1, 1024, 3)`).
- Encodes `deltas` against centered rest-pose vertices.
- Saves `(1, 1024, 3)` float32 `.npy` to `rest_object_geo/<name>.npy` and
  `(1, 1, 1024, 3)` float32 `.pt` to `workspace/bps/<name>_bps.pt`.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import trimesh


def compute_bps_deltas(
    verts: torch.Tensor,
    obj_bps: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Compute (1, 1024, 3) BPS delta vectors using bps_torch or exact torch.cdist fallback."""
    x = verts.unsqueeze(0).to(device=device, dtype=torch.float32)  # (1, Nv, 3)
    basis = obj_bps.to(device=device, dtype=torch.float32)  # (1, 1024, 3)

    try:
        from bps_torch.bps import bps_torch  # type: ignore

        encoder = bps_torch(custom_basis=basis)
        deltas = encoder.encode(
            x=x,
            feature_type=["deltas"],
            custom_basis=basis,
        )["deltas"]
        return deltas.detach().cpu().to(torch.float32)
    except ImportError:
        # Exact nearest-neighbor delta: x_nearest - basis
        # Chunked over basis points to keep memory tiny on 8GB VRAM
        chunks: List[torch.Tensor] = []
        for b_chunk in torch.split(basis, 256, dim=1):
            dists = torch.cdist(b_chunk, x)  # (1, C, Nv)
            nn_idx = dists.argmin(dim=-1)  # (1, C)
            nn_pts = torch.gather(
                x, 1, nn_idx.unsqueeze(-1).expand(-1, -1, 3)
            )
            chunks.append(nn_pts - b_chunk)
        return torch.cat(chunks, dim=1).detach().cpu().to(torch.float32)


def process_all_bps(
    clean_dir: Path,
    bps_out_dir: Path,
    hoifhli_dir: Path,
    device_str: str = "cuda",
) -> Dict[str, str]:
    """Compute and save BPS encodings for all meshes in clean_manifest.json."""
    bps_pt_path = hoifhli_dir / "bps.pt"
    if not bps_pt_path.exists():
        raise FileNotFoundError(f"Missing {bps_pt_path}")

    bps_data = torch.load(str(bps_pt_path), map_location="cpu", weights_only=False)
    obj_bps = bps_data["obj"]  # (1, 1024, 3)

    manifest_path = clean_dir / "clean_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}; run mesh_preprocessor.py first.")

    clean_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rest_geo_dir = hoifhli_dir / "data" / "processed_data" / "rest_object_geo"
    rest_geo_dir.mkdir(parents=True, exist_ok=True)
    bps_out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    outputs: Dict[str, str] = {}

    for obj in clean_manifest["objects"]:
        name = obj["name"]
        mesh = trimesh.load(obj["clean_ply"], process=False)
        verts = torch.from_numpy(np.asarray(mesh.vertices, dtype=np.float32))
        deltas = compute_bps_deltas(verts, obj_bps, device=device)  # (1, 1024, 3)

        npy_path = rest_geo_dir / f"{name}.npy"
        np.save(str(npy_path), deltas.numpy())

        pt_path = bps_out_dir / f"{name}_bps.pt"
        torch.save(deltas.unsqueeze(0), str(pt_path))  # (1, 1, 1024, 3)
        outputs[name] = str(pt_path)
        print(f"[BPS] {name}: saved {npy_path.name} {tuple(deltas.shape)} & {pt_path.name}")

    return outputs


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Stage 3: Compute BPS Encodings")
    parser.add_argument("--clean_dir", type=str, default=str(root / "workspace" / "clean_meshes"))
    parser.add_argument("--bps_dir", type=str, default=str(root / "workspace" / "bps"))
    parser.add_argument("--hoifhli_dir", type=str, default=str(root / "hoifhli_release"))
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    process_all_bps(
        clean_dir=Path(args.clean_dir),
        bps_out_dir=Path(args.bps_dir),
        hoifhli_dir=Path(args.hoifhli_dir),
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
