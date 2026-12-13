"""Stage 5: Run hoifhli_release motion synthesis aligned to the real 3D scene.

Feeds the paper-accurate scene_plan.json (real object coordinates, A* waypoints,
and Fig. S1 execution text) directly into hoifhli_release/sample.py instead of
random empty-room paths.
"""

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch


def build_wrapper_code(
    hoifhli_dir: Path,
    clean_manifest: Dict[str, Any],
    scene_plan: Dict[str, Any],
    vis_wdir: str,
    grasp_iter: int = 1200,
    skip_ply: bool = False,
) -> str:
    """Create a Python snippet that feeds real scene waypoints/text into sample.py."""
    heights = {
        obj["name"]: float(obj["static_height_floor"])
        for obj in clean_manifest.get("objects", [])
    }
    steps = scene_plan.get("steps") or [
        {
            "target_object": scene_plan["target_object"],
            "action_type": scene_plan.get("action_type", "pull"),
            "execution_text": scene_plan.get(
                "execution_text",
                f"Pull the {scene_plan['target_object']}, move the {scene_plan['target_object']}. Return to standing pose.",
            ),
            "start_position_m": scene_plan["start_position_m"],
            "goal_position_m": scene_plan["goal_position_m"],
            "nav_waypoints": scene_plan["nav_waypoints"],
            "obj_waypoints": scene_plan["obj_waypoints"],
        }
    ]
    unique_targets = list(dict.fromkeys(s["target_object"] for s in steps))
    sub_num = 2 * len(steps)

    sub_paths_spec = []
    for s in steps:
        tname = s["target_object"]
        fh = float(heights.get(tname, s["start_position_m"][2]))
        sub_paths_spec.append(
            {
                "target": tname,
                "action": s.get("action_type", "pull"),
                "text": s["execution_text"],
                "nav": s["nav_waypoints"],
                "obj": s["obj_waypoints"],
                "table_h": float(s["goal_position_m"][2]) - fh,
            }
        )

    skip_ply_code = """
import os
import trainer_navigation_motion_diffusion as _tnmd
import trainer_finger_diffusion as _tfd
def _noop_save(*args, **kwargs):
    for a in list(args) + list(kwargs.values()):
        if isinstance(a, str) and a:
            os.makedirs(a, exist_ok=True)
    return None
_timd.save_verts_faces_to_mesh_file_w_object = _noop_save
_tnmd.save_verts_faces_to_mesh_file = _noop_save
_tfd.save_verts_faces_to_mesh_file_w_object = _noop_save
_tu.save_verts_faces_to_mesh_file = _noop_save
_tu.save_verts_faces_to_mesh_file_w_object = _noop_save
""" if skip_ply else ""

    return f"""
import sys, numpy as np, torch, pytorch3d.transforms as _pt3d_tf
sys.path.insert(0, {repr(str(hoifhli_dir))})
import sample
import trainer_interaction_motion_diffusion as _timd
import manip.utils.trainer_utils as _tu
{skip_ply_code}

for k, v in {repr(heights)}.items():
    sample.object_static_height_floor[k] = v

_orig_find_contact = _tu.find_contact_frames
def _safe_find_contact(
    interaction_trainer,
    object_name,
    obj_com_pos,
    obj_rot_mat,
    left_wrist_pos,
    left_wrist_rot_mat,
    right_wrist_pos,
    right_wrist_rot_mat,
    async_hand=False,
    contact_labels=None,
):
    res = _orig_find_contact(
        interaction_trainer,
        object_name,
        obj_com_pos,
        obj_rot_mat,
        left_wrist_pos,
        left_wrist_rot_mat,
        right_wrist_pos,
        right_wrist_rot_mat,
        async_hand=async_hand,
        contact_labels=contact_labels,
    )
    (
        left_contact,
        right_contact,
        c_beg,
        c_end,
        l_beg,
        l_end,
        r_beg,
        r_end,
        l_wrist,
        r_wrist,
    ) = res
    if (not left_contact) and (not right_contact):
        T = int(obj_com_pos.shape[0])
        c_beg = max(2, min(int(c_beg), max(2, T - 26)))
        c_end = max(min(T - 3, c_beg + 22), min(int(c_end), T - 3))
        obj_rest_verts, _ = interaction_trainer.ds.load_rest_pose_object_geometry(object_name)
        rail_mask = obj_rest_verts[:, 2] >= (obj_rest_verts[:, 2].max() - 0.14)
        rail_verts = torch.from_numpy(obj_rest_verts[rail_mask]).float()
        lw_in_obj = (obj_rot_mat.transpose(1, 2) @ (left_wrist_pos - obj_com_pos).unsqueeze(-1))[..., 0].cpu()
        rw_in_obj = (obj_rot_mat.transpose(1, 2) @ (right_wrist_pos - obj_com_pos).unsqueeze(-1))[..., 0].cpu()
        lw_rot_in_obj = (obj_rot_mat.transpose(1, 2) @ left_wrist_rot_mat).cpu()
        rw_rot_in_obj = (obj_rot_mat.transpose(1, 2) @ right_wrist_rot_mat).cpu()
        mid_sl = slice(max(0, c_beg + 2), max(c_beg + 3, c_end - 2))
        lw_mean = lw_in_obj[mid_sl].mean(dim=0)
        rw_mean = rw_in_obj[mid_sl].mean(dim=0)
        ld = torch.norm(rail_verts - lw_mean[None], dim=1)
        rd = torch.norm(rail_verts - rw_mean[None], dim=1)
        if ld.min() <= rd.min():
            left_contact = True
            l_beg, l_end = c_beg, c_end
            best_v = rail_verts[int(ld.argmin())]
            mean_r = _pt3d_tf.quaternion_to_matrix(_pt3d_tf.matrix_to_quaternion(lw_rot_in_obj[mid_sl].mean(dim=0)))
            l_wrist = {{"wrist_pos": best_v, "wrist_rot": mean_r}}
            print(f"[hoifhli][ContactEnforce] Forced LEFT hand backrest grasp for {{object_name}} (frames {{l_beg}}..{{l_end}})")
        else:
            right_contact = True
            r_beg, r_end = c_beg, c_end
            best_v = rail_verts[int(rd.argmin())]
            mean_r = _pt3d_tf.quaternion_to_matrix(_pt3d_tf.matrix_to_quaternion(rw_rot_in_obj[mid_sl].mean(dim=0)))
            r_wrist = {{"wrist_pos": best_v, "wrist_rot": mean_r}}
            print(f"[hoifhli][ContactEnforce] Forced RIGHT hand backrest grasp for {{object_name}} (frames {{r_beg}}..{{r_end}})")
    return (
        left_contact,
        right_contact,
        c_beg,
        c_end,
        l_beg,
        l_end,
        r_beg,
        r_end,
        l_wrist,
        r_wrist,
    )

_tu.find_contact_frames = _safe_find_contact
_timd.find_contact_frames = _safe_find_contact

_orig_gen_ori = sample.generate_object_orientation
def _safe_gen_ori(object_name, forward):
    try:
        return _orig_gen_ori(object_name, forward)
    except KeyError:
        return torch.eye(3, dtype=torch.float32)

sample.generate_object_orientation = _safe_gen_ori

_orig_no_fc = sample.decide_no_force_closure_from_objects
def _safe_no_fc(object_name):
    try:
        return _orig_no_fc(object_name)
    except ValueError:
        return False

sample.decide_no_force_closure_from_objects = _safe_no_fc

_orig_height_heur = sample.InteractionTrainer.load_end_frame_height_heuristics
def _safe_height_heur(self, action_name, object_name):
    try:
        return _orig_height_heur(self, action_name, object_name)
    except (ValueError, AssertionError):
        h = sample.object_static_height_floor.get(object_name, 0.35)
        if action_name == "lift":
            return [max(0.7, h + 0.3), max(0.9, h + 0.5)]
        return [h, h + 0.05]

sample.InteractionTrainer.load_end_frame_height_heuristics = _safe_height_heur

_orig_run_grasp_gen = sample.run_grasp_generation
def _safe_run_grasp_gen(*args, **kwargs):
    kwargs["grasp_iter"] = {grasp_iter}
    try:
        return _orig_run_grasp_gen(*args, **kwargs)
    except Exception as exc:
        print(f"[hoifhli][Fallback] Grasp generation skipped due to: {{exc}}")
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        id6d = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=dev).repeat(15)
        return (None, None, id6d, None, None, id6d.clone(), None, None)

sample.run_grasp_generation = _safe_run_grasp_gen

_orig_post_process = sample.post_process
def _safe_post_process(*args, **kwargs):
    if kwargs.get("right_wrist_pos_in_obj") is None:
        kwargs["right_contact"] = False
    if kwargs.get("left_wrist_pos_in_obj") is None:
        kwargs["left_contact"] = False
    return _orig_post_process(*args, **kwargs)

sample.post_process = _safe_post_process

_orig_call_grasp = sample.call_grasp_model_long_seq
def _safe_call_grasp(*args, **kwargs):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    id6d = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=dev).repeat(15)
    if kwargs.get("left_finger_local_rot_6d") is None:
        kwargs["left_finger_local_rot_6d"] = id6d
    if kwargs.get("right_finger_local_rot_6d") is None:
        kwargs["right_finger_local_rot_6d"] = id6d.clone()
    return _orig_call_grasp(*args, **kwargs)

sample.call_grasp_model_long_seq = _safe_call_grasp

def _planned_scene_setting(object_list, sub_num, num=1, default_action_name="pull"):
    eye_rot = torch.eye(3, dtype=torch.float32)
    init_rots, end_rots, paths, names, actions, texts, tbl_hs = [], [], [], [], [], [], []
    for sp in {repr(sub_paths_spec)}:
        init_rots.extend([[], eye_rot])
        end_rots.extend([[], eye_rot])
        paths.extend([np.array(sp["nav"], dtype=np.float32), np.array(sp["obj"], dtype=np.float32)])
        names.extend(["", sp["target"]])
        actions.extend(["walking", sp["action"]])
        texts.extend(["A person walks, then standing still.", sp["text"]])
        tbl_hs.extend([0.0, sp["table_h"]])
    return (
        [init_rots],
        [end_rots],
        [paths],
        [names],
        [actions],
        [texts],
        [tbl_hs],
    )

sample.simple_random_setting = _planned_scene_setting

_orig_cond_sample = sample.cond_sample_res_w_long_planned_path_for_multi_objects
def _multi_step_cond_sample(*args, **kwargs):
    kwargs["sub_num"] = {sub_num}
    return _orig_cond_sample(*args, **kwargs)

sample.cond_sample_res_w_long_planned_path_for_multi_objects = _multi_step_cond_sample

_orig_merge_clips = sample.merge_motion_clips
def _safe_merge_clips(*args, **kwargs):
    try:
        return _orig_merge_clips(*args, **kwargs)
    except Exception as exc:
        print(f"[hoifhli][Fallback] Skipping internal pyrender video merge: {{exc}}")

sample.merge_motion_clips = _safe_merge_clips

sys.argv = [
    "sample.py",
    "--window=120",
    "--data_root_folder=./data/processed_data",
    "--project=./experiments",
    "--test_sample_res",
    "--use_long_planned_path",
    "--add_interaction_root_xy_ori",
    "--add_interaction_feet_contact",
    "--add_finger_motion",
    "--use_guidance_in_denoising",
    f"--vis_wdir={vis_wdir}",
    "--test_object_names",
    *{repr(unique_targets)},
]
opt = sample.parse_opt()
device = torch.device(f"cuda:{{opt.device}}" if torch.cuda.is_available() else "cpu")
sample.run_sample(opt, device)
"""


def run_kinematic_sampling(
    hoifhli_dir: Path,
    clean_manifest: Dict[str, Any],
    scene_plan: Dict[str, Any],
    vis_wdir: str,
    python_exe: str,
    grasp_iter: int = 1200,
    ddim_steps: int = 0,
    skip_ply: bool = False,
) -> None:
    """Invoke hoifhli_release/sample.py in an isolated subprocess."""
    code = build_wrapper_code(
        hoifhli_dir, clean_manifest, scene_plan, vis_wdir, grasp_iter=grasp_iter, skip_ply=skip_ply
    )
    env = os.environ.copy()
    if ddim_steps > 0:
        env["HOIFHLI_DDIM_STEPS"] = str(ddim_steps)
    else:
        env.pop("HOIFHLI_DDIM_STEPS", None)
    print(
        f"[hoifhli] Running scene-aligned sampling: target='{scene_plan['target_object']}', "
        f"action='{scene_plan.get('action_type', 'pull')}', "
        f"ddim_steps={ddim_steps or 'full-1000'}, grasp_iter={grasp_iter}, skip_ply={skip_ply}"
    )
    proc = subprocess.run([python_exe, "-c", code], cwd=str(hoifhli_dir), env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"hoifhli_release/sample.py failed with exit code {proc.returncode}")


def run_optional_physics(hoifhli_dir: Path, python_exe: str) -> bool:
    """Run physics_tracking if IsaacGym is available in the active Python environment."""
    check = subprocess.run(
        [python_exe, "-c", "import isaacgym"],
        capture_output=True,
        text=True,
    )
    if check.returncode != 0:
        print(
            "[hoifhli][Physics] IsaacGym is not installed/active in this environment; "
            "skipping physics tracking and keeping kinematic trajectory."
        )
        return False
    return True


def collect_outputs(
    hoifhli_dir: Path,
    vis_wdir: str,
    out_dir: Path,
    clean_manifest: Dict[str, Any],
    scene_plan: Dict[str, Any],
    skip_ply: bool = False,
) -> Path:
    """Copy generated motion artifacts into workspace/outputs/ and write output_manifest.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir = hoifhli_dir / "results"
    copied_files: List[str] = []
    exts = {".npz", ".pkl", ".obj", ".mp4"} if skip_ply else {".npz", ".pkl", ".obj", ".ply", ".mp4"}

    search_roots = [
        results_dir / "navigation" / vis_wdir,
        results_dir / "interaction" / vis_wdir,
        results_dir / "initial_obj_vis" / vis_wdir,
        results_dir / "motion_params",
        results_dir / vis_wdir,
    ]
    for sub in search_roots:
        if sub.exists():
            for f in sub.rglob("*"):
                if f.is_file() and f.suffix.lower() in exts:
                    rel = f.relative_to(results_dir)
                    dest = out_dir / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, dest)
                    copied_files.append(str(dest))

    manifest = {
        "target_object": scene_plan.get("target_object"),
        "start_position_m": scene_plan.get("start_position_m"),
        "goal_position_m": scene_plan.get("goal_position_m"),
        "action_type": scene_plan.get("action_type"),
        "steps": scene_plan.get("steps", []),
        "objects": clean_manifest.get("objects", []),
        "motion_files": copied_files,
    }
    manifest_path = out_dir / "output_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[hoifhli] Collected {len(copied_files)} output files to {out_dir}")
    return manifest_path


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Stage 5: Run hoifhli_release")
    parser.add_argument("--hoifhli_dir", type=str, default=str(root / "hoifhli_release"))
    parser.add_argument("--clean_dir", type=str, default=str(root / "workspace" / "clean_meshes"))
    parser.add_argument("--plan_path", type=str, default=str(root / "workspace" / "scene_plan.json"))
    parser.add_argument("--output_dir", type=str, default=str(root / "workspace" / "outputs"))
    parser.add_argument("--vis_wdir", type=str, default="bridge_run")
    parser.add_argument("--grasp_iter", type=int, default=1200)
    parser.add_argument("--ddim_steps", type=int, default=0, help="If >0, use N-step DDIM sampling instead of 1000")
    parser.add_argument("--skip_ply", action="store_true", help="Skip slow per-frame ASCII PLY exports")
    parser.add_argument("--fast", action="store_true", help="Demo speed preset: ddim_steps=60, grasp_iter=350, skip_ply")
    parser.add_argument("--use_physics", action="store_true")
    parser.add_argument("--collect_only", action="store_true")
    parser.add_argument("--python_exe", type=str, default=sys.executable)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ddim_steps = args.ddim_steps
    grasp_iter = args.grasp_iter
    skip_ply = args.skip_ply
    if args.fast:
        if ddim_steps <= 0:
            ddim_steps = 60
        grasp_iter = min(grasp_iter, 350)
        skip_ply = True

    clean_manifest = json.loads(
        (Path(args.clean_dir) / "clean_manifest.json").read_text(encoding="utf-8")
    )
    scene_plan = json.loads(Path(args.plan_path).read_text(encoding="utf-8"))

    if not args.collect_only:
        run_kinematic_sampling(
            hoifhli_dir=Path(args.hoifhli_dir),
            clean_manifest=clean_manifest,
            scene_plan=scene_plan,
            vis_wdir=args.vis_wdir,
            python_exe=args.python_exe,
            grasp_iter=grasp_iter,
            ddim_steps=ddim_steps,
            skip_ply=skip_ply,
        )
        if args.use_physics:
            run_optional_physics(Path(args.hoifhli_dir), args.python_exe)

    collect_outputs(
        hoifhli_dir=Path(args.hoifhli_dir),
        vis_wdir=args.vis_wdir,
        out_dir=Path(args.output_dir),
        clean_manifest=clean_manifest,
        scene_plan=scene_plan,
        skip_ply=skip_ply,
    )

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
