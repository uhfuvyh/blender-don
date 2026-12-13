"""Gradio Web Interface for 3D Human-Object Interaction Scene Generation.

Works locally on Windows (`http://127.0.0.1:7860`) and on Google Colab with a
public share URL (`python bridge_pipeline/web_app.py --share`).

Fixes over v1:
- Uploading a photo into `Room Photo` automatically selects Photo Image-to-3D mode
  so uploaded images are never silently ignored.
- Clear Motion Model controls: Planner Instruction, Motion Action Verb (`pull`/`lift`/`push`),
  Direct `hoifhli_release` CLIP Motion Prompt override, Target Side (`left`/`right`/`front`/`back`),
  and optional Gemini API Key.
- Live line-by-line streaming progress logs and unique per-run workspace outputs so stale
  videos are never returned.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Generator, List, Optional, Tuple

# Guard against Colab/Jupyter inherited MPLBACKEND when running inside isolated conda env
if "inline" in os.environ.get("MPLBACKEND", "").lower():
    os.environ["MPLBACKEND"] = "Agg"

import gradio as gr


ROOT = Path(__file__).resolve().parent.parent


def find_blender_exe(explicit: Optional[str] = None) -> Optional[str]:
    """Locate Blender binary across Windows local install and Linux/Colab PATH."""
    candidates = [
        explicit,
        os.environ.get("BLENDER_BIN"),
        r"E:\Blender4.2\blender.exe",
        shutil.which("blender"),
        "/usr/local/bin/blender",
        "/usr/bin/blender",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return str(c)
    return None


def _stream_step(cmd: list, env: Optional[dict] = None) -> Generator[Tuple[str, Optional[int]], None, None]:
    """Stream stdout+stderr lines live from a subprocess, yielding final returncode when finished."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        errors="replace",
    )
    assert proc.stdout is not None
    for raw_line in iter(proc.stdout.readline, ""):
        line = raw_line.rstrip()
        if line:
            yield (line, None)
    proc.wait()
    yield ("", proc.returncode)


def _format_report(report_path: Path) -> str:
    if not report_path.exists():
        return "No physics report found yet."
    rows = json.loads(report_path.read_text(encoding="utf-8"))
    lines = ["Segment | Target | Frames | min_sdf (pre -> post) | palm_err (pre -> post)"]
    lines.append("--- | --- | ---: | --- | ---")
    for r in rows:
        lines.append(
            f"oidx_{r['oidx']} | {r['target']} | {r['frames']} | "
            f"{r['pre_min_sdf_m']:+.3f}m -> {r['post_min_sdf_m']:+.3f}m | "
            f"{r['pre_max_palm_err_m']:.3f}m -> {r['post_max_palm_err_m']:.3f}m"
        )
    return "\n".join(lines)


def _find_showcase_video(folder_name: str) -> Tuple[Optional[str], str]:
    p = ROOT / folder_name / "outputs" / "preview.mp4"
    rep = ROOT / folder_name / "outputs" / "physics_refiner_report.json"
    vid = str(p) if p.exists() else None
    return vid, _format_report(rep)


def _auto_switch_to_photo(img_path: Optional[str], current_mode: str) -> str:
    if img_path:
        return "Upload Photo (Image -> 3D)"
    return current_mode


def run_live_pipeline(
    source_mode: str,
    input_image: Optional[str],
    scene_prompt: str,
    num_parts: int,
    instruction: str,
    action_style: str,
    motion_prompt: str,
    target_side: str,
    speed_mode: str,
    ddim_steps: int,
    gemini_api_key: str,
    blender_path_in: str,
) -> Generator[Tuple[str, Optional[str], Optional[str], str], None, None]:
    """Run all pipeline stages sequentially, yielding live logs and fresh output video."""
    t_total0 = time.time()
    logs: List[str] = []

    def emit(vid: Optional[str] = None, blend: Optional[str] = None, rep: str = ""):
        # Keep the last 120 log lines so UI updates stay snappy
        return ("\n".join(logs[-120:]), vid, blend, rep)

    # Clear old video immediately when starting a new run
    logs.append("[Init] Clearing previous preview and preparing run...")
    yield emit(None, None, "")

    blender_exe = find_blender_exe(blender_path_in.strip() or None)
    if not blender_exe:
        logs.append("[ERROR] Blender executable not found. Provide Blender path or install Blender.")
        yield emit()
        return

    use_photo = source_mode == "Upload Photo (Image -> 3D)"
    use_text = source_mode == "Text Prompt (Image -> 3D)"
    use_bedroom = source_mode == "Preset: Luxury Bedroom"
    use_partcrafter = use_photo or use_text

    # Safety check: if user uploaded a photo and left Preset selected by accident, still honor photo if requested, else error clearly
    if use_photo and not input_image:
        logs.append("[ERROR] Mode is 'Upload Photo (Image -> 3D)' but no Room Photo is uploaded.")
        yield emit()
        return
    if use_text and not scene_prompt.strip():
        logs.append("[ERROR] Mode is 'Text Prompt (Image -> 3D)' but Scene Prompt is empty.")
        yield emit()
        return

    fast_mode = "Fast" in speed_mode
    run_stamp = time.strftime("%H%M%S")
    tag = "photo3d" if use_photo else ("txt3d" if use_text else ("bedroom" if use_bedroom else "dining"))
    ws = ROOT / f"workspace_web_{tag}_{run_stamp}"
    raw_dir = ws / "raw_meshes"
    clean_dir = ws / "clean_meshes"
    bps_dir = ws / "bps"
    plan_path = ws / "scene_plan.json"
    out_dir = ws / "outputs"
    vis_wdir = f"web_{tag}_{run_stamp}"

    ws.mkdir(parents=True, exist_ok=True)
    outfit_src = ROOT / "workspace" / "smplx_outfit_zones.npy"
    if not outfit_src.exists():
        outfit_src = ROOT / "workspace_bedroom" / "smplx_outfit_zones.npy"
    if outfit_src.exists():
        shutil.copy2(outfit_src, ws / "smplx_outfit_zones.npy")

    env = os.environ.copy()
    if gemini_api_key.strip():
        env["GEMINI_API_KEY"] = gemini_api_key.strip()

    py = sys.executable
    logs.append(
        f"[Config] Source={source_mode} | Side={target_side} | Action={action_style} | "
        f"Speed={'DDIM-' + str(int(ddim_steps)) if fast_mode else 'Full 1000-step'}"
    )
    yield emit()

    def _run_and_stream(step_label: str, cmd: list) -> Generator[Tuple[int, str], None, None]:
        t0 = time.time()
        logs.append(f"=== {step_label} ===")
        yield (0, "")
        last_ui = time.time()
        rc_final = 0
        for line, rc in _stream_step(cmd, env=env):
            if rc is not None:
                rc_final = rc
            elif line:
                # Skip noisy tqdm carriage updates unless significant
                if "%" not in line or "100%" in line or time.time() - last_ui >= 1.5:
                    logs.append(line)
                if time.time() - last_ui >= 1.5:
                    last_ui = time.time()
                    yield (-999, "")
        logs.append(f"=== {step_label} finished in {time.time() - t0:.1f}s (rc={rc_final}) ===")
        yield (rc_final, "")

    # Stage 1 + 2: Generate or Build Clean Watertight 3D Scene
    if use_partcrafter:
        s1_cmd = [
            py, "-u",
            str(ROOT / "bridge_pipeline" / "stage1_generate_scene.py"),
            "--output_dir", str(raw_dir),
            "--partcrafter_dir", str(ROOT / "PartCrafter"),
            "--num_parts", str(int(num_parts)),
            "--scene_prompt", scene_prompt.strip() or "cozy room with furniture",
        ]
        if use_photo and input_image:
            # Copy uploaded file into workspace so relative paths remain clean
            img_ext = Path(input_image).suffix or ".png"
            saved_img = ws / f"input_photo{img_ext}"
            shutil.copy2(input_image, saved_img)
            s1_cmd.extend(["--image_path", str(saved_img)])

        rc = 0
        for code, _ in _run_and_stream("Stage 1: PartCrafter Image -> 3D Segmented Meshes", s1_cmd):
            if code == -999:
                yield emit()
            else:
                rc = code
        yield emit()
        if rc != 0:
            return

        for code, _ in _run_and_stream("Stage 2: Mesh Repair & Auto Metric Scaling", [
            py, "-u",
            str(ROOT / "bridge_pipeline" / "mesh_preprocessor.py"),
            "--raw_dir", str(raw_dir),
            "--clean_dir", str(clean_dir),
            "--hoifhli_dir", str(ROOT / "hoifhli_release"),
            "--auto_metric_scale",
        ]):
            if code == -999:
                yield emit()
            else:
                rc = code
        yield emit()
        if rc != 0:
            return
    else:
        mesh_script = "build_bedroom_meshes.py" if use_bedroom else "build_dining_meshes.py"
        rc = 0
        for code, _ in _run_and_stream("Stage 1-2: Build Watertight 3D Room Furniture", [
            py, "-u",
            str(ROOT / "bridge_pipeline" / mesh_script),
            "--clean_dir", str(clean_dir),
            "--hoifhli_dir", str(ROOT / "hoifhli_release"),
        ]):
            if code == -999:
                yield emit()
            else:
                rc = code
        yield emit()
        if rc != 0:
            return

    # Stage 3: BPS Encoding
    rc = 0
    for code, _ in _run_and_stream("Stage 3: Compute Basis Point Set (BPS)", [
        py, "-u",
        str(ROOT / "bridge_pipeline" / "compute_bps.py"),
        "--clean_dir", str(clean_dir),
        "--bps_dir", str(bps_dir),
        "--hoifhli_dir", str(ROOT / "hoifhli_release"),
    ]):
        if code == -999:
            yield emit()
        else:
            rc = code
    yield emit()
    if rc != 0:
        return

    # Stage 4: Planner + Motion Prompt
    plan_cmd = [
        py, "-u",
        str(ROOT / "bridge_pipeline" / "scene_planner.py"),
        "--task_instruction", instruction.strip() or "Move all the movable objects to one side",
        "--clean_dir", str(clean_dir),
        "--bps_dir", str(bps_dir),
        "--hoifhli_dir", str(ROOT / "hoifhli_release"),
        "--plan_out", str(plan_path),
        "--target_side", target_side,
        "--action_style", action_style,
    ]
    if motion_prompt.strip():
        plan_cmd.extend(["--motion_prompt", motion_prompt.strip()])
    if use_bedroom:
        plan_cmd.extend(["--lineup_margin", "0.74", "--back_wall_y", "2.25"])

    for code, _ in _run_and_stream("Stage 4: High-Level Task Planner & A* Pathing", plan_cmd):
        if code == -999:
            yield emit()
        else:
            rc = code
    if rc == 0 and plan_path.exists():
        plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
        for idx_s, st in enumerate(plan_data.get("steps", [])):
            logs.append(f"  Step {idx_s + 1}: {st['execution_text']} -> {st['goal_position_m'][:2]}")
    yield emit()
    if rc != 0:
        return

    # Stage 5: Motion Diffusion (hoifhli_release)
    hoif_cmd = [
        py, "-u",
        str(ROOT / "bridge_pipeline" / "run_hoifhli.py"),
        "--hoifhli_dir", str(ROOT / "hoifhli_release"),
        "--clean_dir", str(clean_dir),
        "--plan_path", str(plan_path),
        "--output_dir", str(out_dir),
        "--vis_wdir", vis_wdir,
    ]
    if fast_mode:
        hoif_cmd.extend(["--fast", "--ddim_steps", str(int(ddim_steps))])
    else:
        hoif_cmd.extend(["--grasp_iter", "1000"])

    for code, _ in _run_and_stream("Stage 5: Diffusion Motion Synthesis (hoifhli_release)", hoif_cmd):
        if code == -999:
            yield emit()
        else:
            rc = code
    yield emit()
    if rc != 0:
        return

    # Stage 5.5: Physics & Contact Refiner
    phys_iters = "55" if fast_mode else "90"
    for code, _ in _run_and_stream("Stage 5.5: TorchSDF Physics & Contact Refiner", [
        py, "-u",
        str(ROOT / "bridge_pipeline" / "physics_postprocess.py"),
        "--hoifhli_dir", str(ROOT / "hoifhli_release"),
        "--outputs_dir", str(out_dir),
        "--clean_dir", str(clean_dir),
        "--n_iters", phys_iters,
        "--lr", "0.015",
    ]):
        if code == -999:
            yield emit()
        else:
            rc = code
    yield emit()
    if rc != 0:
        return

    # Stage 6: Blender Render
    bl_cmd = [
        blender_exe, "--background",
        "--python", str(ROOT / "bridge_pipeline" / "blender_import.py"),
        "--",
        "--workspace", str(ws),
        "--scene_preset", "bedroom" if use_bedroom else "coastal",
        "--render_mp4",
    ]
    if fast_mode:
        bl_cmd.append("--fast_preview")
    if os.name != "nt" and not os.environ.get("DISPLAY") and shutil.which("xvfb-run"):
        bl_cmd = ["xvfb-run", "-a"] + bl_cmd

    for code, _ in _run_and_stream("Stage 6: Blender 3D Look-Dev & MP4 Render", bl_cmd):
        if code == -999:
            yield emit()
        else:
            rc = code

    mp4_path = out_dir / "preview.mp4"
    blend_path = out_dir / "scene_animation.blend"
    rep_md = _format_report(out_dir / "physics_refiner_report.json")
    logs.append(f"[COMPLETE] Total time: {time.time() - t_total0:.1f}s")
    if rc != 0 or not mp4_path.exists():
        logs.append("[ERROR] Blender did not produce preview.mp4.")
        yield emit(None, None, rep_md)
        return

    yield emit(
        str(mp4_path),
        str(blend_path) if blend_path.exists() else None,
        rep_md,
    )


def build_ui(default_blender: Optional[str] = None) -> gr.Blocks:
    """Create the Gradio Blocks application."""
    bed_vid, bed_rep = _find_showcase_video("workspace_bedroom")
    dine_vid, dine_rep = _find_showcase_video("workspace")

    with gr.Blocks(title="3D Scene-to-HOI Studio") as demo:
        gr.Markdown(
            "# 3D Scene Rearrangement & Human-Object Interaction Studio\n"
            "Upload any room image (or choose a preset) -> **PartCrafter 3D** -> "
            "**BPS + Planner** -> **`hoifhli` Motion Diffusion** -> **Physics Refiner** -> **Blender Video**."
        )

        with gr.Tabs():
            with gr.Tab("Live Generator"):
                with gr.Row():
                    with gr.Column(scale=1):
                        source_mode = gr.Radio(
                            choices=[
                                "Upload Photo (Image -> 3D)",
                                "Text Prompt (Image -> 3D)",
                                "Preset: Luxury Bedroom",
                                "Preset: Coastal Dining Room",
                            ],
                            value="Upload Photo (Image -> 3D)",
                            label="1. Choose 3D Scene Source",
                        )
                        input_image = gr.Image(
                            type="filepath",
                            label="Room Photo (uploading auto-selects 'Upload Photo -> 3D')",
                        )
                        scene_prompt = gr.Textbox(
                            value="modern dining room with wooden table and 4 chairs",
                            label="Image Generation Prompt (for 'Text Prompt -> 3D' mode)",
                            lines=1,
                        )
                        num_parts = gr.Slider(
                            minimum=2,
                            maximum=6,
                            step=1,
                            value=4,
                            label="PartCrafter Object Count (2–6 segmented objects)",
                        )

                        gr.Markdown("### 2. Motion & Rearrangement Prompts")
                        instruction = gr.Textbox(
                            value="Roam around and move all the objects to one side",
                            label="High-Level Rearrangement Instruction (Planner / LLM)",
                            lines=2,
                        )
                        action_style = gr.Radio(
                            choices=["auto", "pull", "lift", "push"],
                            value="auto",
                            label="Motion Action Style (`hoifhli` verb)",
                        )
                        motion_prompt = gr.Textbox(
                            value="",
                            placeholder="Optional direct prompt sent to hoifhli CLIP encoder, e.g. 'Lift the {obj}, move the {obj}, and put down the {obj}. Return to standing pose.'",
                            label="Direct Motion Model Prompt Override (fed directly to hoifhli diffusion)",
                            lines=2,
                        )
                        target_side = gr.Radio(
                            choices=["left", "right", "front", "back"],
                            value="left",
                            label="Target Placement Side",
                        )
                        speed_mode = gr.Radio(
                            choices=[
                                "Fast Demo (DDIM + Preview)",
                                "High Quality (Full 1000-step DDPM + 720p)",
                            ],
                            value="Fast Demo (DDIM + Preview)",
                            label="Speed vs Quality",
                        )
                        ddim_steps = gr.Slider(
                            minimum=30,
                            maximum=200,
                            step=10,
                            value=60,
                            label="DDIM Steps (Fast Mode)",
                        )
                        with gr.Accordion("Advanced Settings (Optional API Key & Blender Path)", open=False):
                            gemini_api_key = gr.Textbox(
                                value="",
                                type="password",
                                label="Gemini API Key (optional, for LLM spatial reasoning)",
                            )
                            blender_path_in = gr.Textbox(
                                value=default_blender or "",
                                label="Blender Binary Path (auto-detected if blank)",
                            )

                        run_btn = gr.Button("Generate 3D Interaction Video", variant="primary")

                    with gr.Column(scale=1):
                        video_out = gr.Video(label="Rendered 3D Animation")
                        blend_out = gr.File(label="Download Blender Scene (.blend)")
                        report_out = gr.Markdown(label="Physics & Contact Metrics")
                        logs_out = gr.Textbox(label="Live Pipeline Progress", lines=18, max_lines=25)

                input_image.upload(
                    fn=_auto_switch_to_photo,
                    inputs=[input_image, source_mode],
                    outputs=[source_mode],
                )

                run_btn.click(
                    fn=run_live_pipeline,
                    inputs=[
                        source_mode,
                        input_image,
                        scene_prompt,
                        num_parts,
                        instruction,
                        action_style,
                        motion_prompt,
                        target_side,
                        speed_mode,
                        ddim_steps,
                        gemini_api_key,
                        blender_path_in,
                    ],
                    outputs=[logs_out, video_out, blend_out, report_out],
                )

            with gr.Tab("Showcase Gallery (Pre-Rendered)"):
                gr.Markdown("### Full-Quality Rendered Results (Ready for Instant Playback)")
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### Luxury Bedroom — Move Both Tables to Left Side")
                        gr.Video(value=bed_vid, label="Bedroom Result")
                        gr.Markdown(bed_rep)
                    with gr.Column():
                        gr.Markdown("#### Coastal Dining Room — Move All 4 Chairs to One Side")
                        gr.Video(value=dine_vid, label="Dining Result")
                        gr.Markdown(dine_rep)

    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gradio Web UI for 3D HOI Pipeline")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create public *.gradio.live URL (for Colab)")
    parser.add_argument("--blender_exe", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    detected = find_blender_exe(args.blender_exe)
    app = build_ui(default_blender=detected)
    app.launch(server_name=args.host, server_port=args.port, share=args.share)
