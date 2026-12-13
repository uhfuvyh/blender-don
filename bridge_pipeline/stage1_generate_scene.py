"""Stage 1: Text-to-Image -> PartCrafter-Scene segmented 3D mesh generation.

Respects an 8GB VRAM ceiling by running Text-to-Image and PartCrafter-Scene
sequentially and explicitly releasing CUDA memory between models.
"""

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch


def release_vram(*objs: Any) -> None:
    """Delete model references and flush CUDA cache."""
    for obj in objs:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def log_vram(tag: str) -> None:
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / (1024 ** 2)
        reserved = torch.cuda.memory_reserved() / (1024 ** 2)
        print(f"[VRAM][{tag}] allocated={alloc:.1f} MB, reserved={reserved:.1f} MB")


def run_text_to_image(
    prompt: str,
    out_image_path: Path,
    t2i_model: str = "stabilityai/sd-turbo",
    seed: int = 0,
    device: str = "cuda",
) -> Path:
    """Generate an input RGB image from a text prompt under 8GB VRAM."""
    from diffusers import AutoPipelineForText2Image

    print(f"[Stage 1a] Loading Text-to-Image model: {t2i_model}")
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    try:
        pipe = AutoPipelineForText2Image.from_pretrained(
            t2i_model,
            torch_dtype=dtype,
            local_files_only=True,
        )
    except Exception:
        pipe = AutoPipelineForText2Image.from_pretrained(
            t2i_model,
            torch_dtype=dtype,
        )
    if device.startswith("cuda"):
        pipe.enable_model_cpu_offload()
        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()

    generator = torch.Generator(device="cpu").manual_seed(seed)
    steps = 4 if "turbo" in t2i_model.lower() else 25
    guidance = 0.0 if "turbo" in t2i_model.lower() else 7.5
    styled_prompt = (
        f"{prompt}, clean 3D studio render, isometric view, plain white background"
    )
    image = pipe(
        prompt=styled_prompt,
        num_inference_steps=steps,
        guidance_scale=guidance,
        generator=generator,
    ).images[0]

    out_image_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_image_path)
    print(f"[Stage 1a] Saved generated image to {out_image_path}")

    log_vram("after_t2i")
    release_vram(pipe)
    log_vram("after_t2i_cleanup")
    return out_image_path


def run_partcrafter_scene(
    image_path: Path,
    output_dir: Path,
    partcrafter_dir: Path,
    num_parts: int = 4,
    num_tokens: int = 1024,
    num_inference_steps: int = 50,
    guidance_scale: float = 7.0,
    seed: int = 0,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Run PartCrafter-Scene on an image and export segmented meshes + manifest."""
    if str(partcrafter_dir) not in sys.path:
        sys.path.insert(0, str(partcrafter_dir))

    from accelerate.utils import set_seed
    from PIL import Image
    from src.pipelines.pipeline_partcrafter import PartCrafterPipeline
    from src.utils.data_utils import get_colored_mesh_composition

    weights_dir = partcrafter_dir / "pretrained_weights" / "PartCrafter-Scene"
    if not weights_dir.exists() or not any(weights_dir.iterdir()):
        from huggingface_hub import snapshot_download

        weights_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Stage 1b] Downloading wgsxm/PartCrafter-Scene to {weights_dir} ...")
        snapshot_download(repo_id="wgsxm/PartCrafter-Scene", local_dir=str(weights_dir))

    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    print(f"[Stage 1b] Loading PartCrafter-Scene from {weights_dir}")
    pipe = PartCrafterPipeline.from_pretrained(str(weights_dir)).to(device, dtype)
    set_seed(seed)

    img = Image.open(image_path).convert("RGB")
    with torch.no_grad():
        outputs = pipe(
            image=[img] * num_parts,
            attention_kwargs={"num_parts": num_parts},
            num_tokens=num_tokens,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            max_num_expanded_coords=int(1e9),
            use_flash_decoder=False,
        ).meshes

    output_dir.mkdir(parents=True, exist_ok=True)
    objects_meta: List[Dict[str, Any]] = []
    for idx, mesh in enumerate(outputs):
        part_name = f"scene_obj_{idx:02d}"
        glb_path = output_dir / f"{part_name}.glb"
        obj_path = output_dir / f"{part_name}.obj"
        mesh.export(str(glb_path))
        mesh.export(str(obj_path))

        bounds = np.asarray(mesh.bounds, dtype=float)
        center = bounds.mean(axis=0)
        extents = bounds[1] - bounds[0]
        objects_meta.append(
            {
                "name": part_name,
                "label": f"object_{idx:02d}",
                "glb_path": str(glb_path),
                "obj_path": str(obj_path),
                "raw_bounds_min": bounds[0].tolist(),
                "raw_bounds_max": bounds[1].tolist(),
                "raw_center": center.tolist(),
                "raw_extents": extents.tolist(),
            }
        )

    composite = get_colored_mesh_composition(outputs)
    composite_path = output_dir / "composite_scene.glb"
    composite.export(str(composite_path))

    manifest = {
        "image_path": str(image_path),
        "num_parts": len(outputs),
        "composite_path": str(composite_path),
        "objects": objects_meta,
    }
    manifest_path = output_dir / "scene_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Stage 1b] Exported {len(outputs)} segmented meshes to {output_dir}")

    log_vram("after_partcrafter")
    release_vram(pipe, outputs, composite)
    log_vram("after_partcrafter_cleanup")
    return manifest


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Stage 1: T2I -> PartCrafter-Scene")
    parser.add_argument("--scene_prompt", type=str, default="")
    parser.add_argument("--image_path", type=str, default=None)
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(root / "workspace" / "raw_meshes"),
    )
    parser.add_argument(
        "--partcrafter_dir",
        type=str,
        default=str(root / "PartCrafter"),
    )
    parser.add_argument("--t2i_model", type=str, default="stabilityai/sd-turbo")
    parser.add_argument("--num_parts", type=int, default=4)
    parser.add_argument("--num_tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.image_path:
        img_path = Path(args.image_path)
    else:
        if not args.scene_prompt.strip():
            raise ValueError("Provide either --image_path or --scene_prompt.")
        img_path = run_text_to_image(
            prompt=args.scene_prompt,
            out_image_path=out_dir / "generated_scene.png",
            t2i_model=args.t2i_model,
            seed=args.seed,
            device=args.device,
        )

    run_partcrafter_scene(
        image_path=img_path,
        output_dir=out_dir,
        partcrafter_dir=Path(args.partcrafter_dir),
        num_parts=args.num_parts,
        num_tokens=args.num_tokens,
        seed=args.seed,
        device=args.device,
    )


if __name__ == "__main__":
    main()
