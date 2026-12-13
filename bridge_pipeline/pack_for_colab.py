"""Package the minimal clean project + weights bundle (~2.25 GB) for Google Drive / Colab.

Excludes bloated legacy `hoifhli_release/results/` (~thousands of PLYs),
`.git` objects, and large `PartCrafter/pretrained_weights` (8 GB) unless
`--include_partcrafter` is passed. Includes pre-rendered showcase MP4s & `.blend`s.

Usage:
  python bridge_pipeline/pack_for_colab.py
"""

import argparse
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def _copy_filtered(src: Path, dst: Path, ignore_names=()) -> int:
    count = 0
    ignore_set = set(ignore_names)
    for item in src.rglob("*"):
        rel = item.relative_to(src)
        if any(part in ignore_set for part in rel.parts):
            continue
        target = dst / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif item.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)
            count += 1
    return count


def build_bundle(out_dir: Path, include_partcrafter: bool = False) -> None:
    if out_dir.exists():
        print(f"[Pack] Refreshing existing {out_dir} ...")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. bridge_pipeline scripts
    n1 = _copy_filtered(
        ROOT / "bridge_pipeline",
        out_dir / "bridge_pipeline",
        ignore_names=("__pycache__", ".pytest_cache"),
    )
    print(f"[Pack] Copied {n1} files from bridge_pipeline/")

    # 2. hoifhli_release code + checkpoints + smpl_all_models (skip bulky results/ & visualizer_results/)
    n2 = _copy_filtered(
        ROOT / "hoifhli_release",
        out_dir / "hoifhli_release",
        ignore_names=("results", "visualizer_results", "__pycache__", ".git"),
    )
    print(f"[Pack] Copied {n2} files from hoifhli_release/ (excluded results/ & visualizer_results/)")

    # 3. Copy lightweight PartCrafter code (~2MB; skips 8GB pretrained_weights unless --include_partcrafter)
    pc_dir = ROOT / "PartCrafter"
    if pc_dir.exists():
        ignore = ("__pycache__", ".git", "results")
        if not include_partcrafter:
            ignore = ignore + ("pretrained_weights", "assets")
        n3 = _copy_filtered(
            pc_dir,
            out_dir / "PartCrafter",
            ignore_names=ignore,
        )
        print(f"[Pack] Copied {n3} files from PartCrafter/ (include_weights={include_partcrafter})")

    # 4. Colab notebook
    nb = ROOT / "colab_demo.ipynb"
    if nb.exists():
        shutil.copy2(nb, out_dir / "colab_demo.ipynb")

    # 5. Pre-rendered showcase videos + .blend + smplx_outfit_zones.npy
    for ws_name in ("workspace", "workspace_bedroom"):
        src_ws = ROOT / ws_name
        if not src_ws.exists():
            continue
        dst_ws = out_dir / ws_name
        (dst_ws / "outputs").mkdir(parents=True, exist_ok=True)
        for rel_file in (
            "smplx_outfit_zones.npy",
            "outputs/preview.mp4",
            "outputs/scene_animation.blend",
            "outputs/physics_refiner_report.json",
        ):
            sf = src_ws / rel_file
            if sf.exists():
                df = dst_ws / rel_file
                df.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(sf, df)

    total_bytes = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file())
    print(f"[Pack] Bundle ready at {out_dir} (total: {total_bytes / (1024 ** 3):.2f} GB)")
    print("[Pack] Next: Upload that folder to Google Drive as MyDrive/hoifhli_demo and open colab_demo.ipynb in Colab.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create clean Google Drive / Colab bundle")
    parser.add_argument("--out_dir", type=str, default=str(ROOT / "colab_bundle"))
    parser.add_argument("--include_partcrafter", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_bundle(Path(args.out_dir), include_partcrafter=args.include_partcrafter)
