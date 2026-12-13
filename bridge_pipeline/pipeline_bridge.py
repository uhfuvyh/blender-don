"""Master CLI orchestrator for Text-to-Image -> PartCrafter -> hoifhli_release -> Blender.

Executes each stage sequentially in isolated subprocesses to strictly stay
under an 8GB VRAM ceiling. Supports `--skip_stage1` to iterate rapidly on
mesh preprocessing, BPS, planning, and motion synthesis.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import List


def run_step(name: str, cmd: List[str], cwd: Path) -> None:
    """Execute a pipeline stage in an isolated subprocess and report timing."""
    print(f"\n==================== {name} ====================")
    print("CMD:", " ".join(cmd))
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(cwd), check=False)
    elapsed = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"{name} failed with exit code {proc.returncode} after {elapsed:.1f}s")
    print(f"=== {name} completed in {elapsed:.1f}s ===")


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="End-to-End PartCrafter -> hoifhli_release -> Blender Pipeline"
    )
    parser.add_argument("--scene", type=str, required=True, help="Scene text prompt")
    parser.add_argument("--instruction", type=str, required=True, help="Human-object interaction instruction")
    parser.add_argument("--image_path", type=str, default=None, help="Optional pre-generated scene image")
    parser.add_argument("--num_parts", type=int, default=4)
    parser.add_argument("--num_tokens", type=int, default=1024)
    parser.add_argument("--scale_factor", type=float, default=1.0)
    parser.add_argument("--skip_stage1", action="store_true", help="Reuse existing workspace/raw_meshes/")
    parser.add_argument("--use_physics", action="store_true", help="Run IsaacGym physics tracking if available")
    parser.add_argument("--workspace", type=str, default=str(root / "workspace"))
    parser.add_argument("--partcrafter_python", type=str, default=sys.executable)
    parser.add_argument("--hoifhli_python", type=str, default=sys.executable)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bridge_dir = Path(__file__).resolve().parent
    root_dir = bridge_dir.parent
    ws = Path(args.workspace)

    raw_dir = ws / "raw_meshes"
    clean_dir = ws / "clean_meshes"
    bps_dir = ws / "bps"
    outputs_dir = ws / "outputs"
    plan_path = ws / "scene_plan.json"
    partcrafter_dir = root_dir / "PartCrafter"
    hoifhli_dir = root_dir / "hoifhli_release"

    for d in (raw_dir, clean_dir, bps_dir, outputs_dir):
        d.mkdir(parents=True, exist_ok=True)

    if not args.skip_stage1:
        s1_cmd = [
            args.partcrafter_python,
            str(bridge_dir / "stage1_generate_scene.py"),
            "--scene_prompt",
            args.scene,
            "--output_dir",
            str(raw_dir),
            "--partcrafter_dir",
            str(partcrafter_dir),
            "--num_parts",
            str(args.num_parts),
            "--num_tokens",
            str(args.num_tokens),
        ]
        if args.image_path:
            s1_cmd.extend(["--image_path", args.image_path])
        run_step("Stage 1: T2I -> PartCrafter-Scene", s1_cmd, root_dir)
    else:
        print("\n[Pipeline] --skip_stage1 enabled; reusing meshes in", raw_dir)

    run_step(
        "Stage 2: Mesh Preprocessor",
        [
            args.hoifhli_python,
            str(bridge_dir / "mesh_preprocessor.py"),
            "--raw_dir",
            str(raw_dir),
            "--clean_dir",
            str(clean_dir),
            "--hoifhli_dir",
            str(hoifhli_dir),
            "--scale_factor",
            str(args.scale_factor),
        ],
        root_dir,
    )

    run_step(
        "Stage 3: Compute BPS Encodings",
        [
            args.hoifhli_python,
            str(bridge_dir / "compute_bps.py"),
            "--clean_dir",
            str(clean_dir),
            "--bps_dir",
            str(bps_dir),
            "--hoifhli_dir",
            str(hoifhli_dir),
        ],
        root_dir,
    )

    run_step(
        "Stage 4: Scene Planner & PKL Registration",
        [
            args.hoifhli_python,
            str(bridge_dir / "scene_planner.py"),
            "--task_instruction",
            args.instruction,
            "--clean_dir",
            str(clean_dir),
            "--bps_dir",
            str(bps_dir),
            "--hoifhli_dir",
            str(hoifhli_dir),
            "--plan_out",
            str(plan_path),
        ],
        root_dir,
    )

    s5_cmd = [
        args.hoifhli_python,
        str(bridge_dir / "run_hoifhli.py"),
        "--hoifhli_dir",
        str(hoifhli_dir),
        "--clean_dir",
        str(clean_dir),
        "--plan_path",
        str(plan_path),
        "--output_dir",
        str(outputs_dir),
        "--python_exe",
        args.hoifhli_python,
    ]
    if args.use_physics:
        s5_cmd.append("--use_physics")
    run_step("Stage 5: hoifhli_release Motion Synthesis", s5_cmd, root_dir)

    print("\n=== Pipeline Complete ===")
    print(f"Outputs saved to: {outputs_dir}")
    print(
        f'To import/render in Blender, run:\n  blender --background --python "{bridge_dir / "blender_import.py"}" -- --workspace "{ws}" --render_mp4'
    )


if __name__ == "__main__":
    main()
