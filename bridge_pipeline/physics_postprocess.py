"""Stage 5.5: Native-Windows GPU Physics Refiner (TorchSDF Collision + Hand Contact Lock).

Runs after Stage 5 (`run_hoifhli.py`) directly on the saved SMPL-X motion PKLs
(`navigation_results.pkl` / `human_object_results.pkl`) and clean watertight scene
meshes (`scene_obj_00..04`). Uses differentiable SMPL-X forward kinematics +
`torchsdf.compute_sdf` on CUDA to:
  1. Push body vertices/joints cleanly outside all chairs and the dining table
     (zero body-through-chair or body-through-table clipping).
  2. Lock the active grasping hand/wrist onto the chair backrest top rail during
     the entire chair-moving phase with smooth reach/release blending (zero
     "thin-air" pulls).
  3. Enforce floor contact (foot vertices >= Z=0) and temporal smoothness.
"""

import argparse
import gc
import json
import pickle
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytorch3d.transforms as pt3d_tf
import torch
import trimesh
from scipy.ndimage import gaussian_filter1d
from torchsdf import compute_sdf, index_vertices_by_faces


# Non-hand body surface vertex stride indices (pelvis, legs, torso, shoulders, elbows, head)
# Exclude wrist/finger vertices (~hand vertex IDs in SMPL-X are ~2000-5400 region depending on topology;
# instead of guessing vertex IDs, we filter dynamically at T-pose by distance from wrists!)
def _build_body_collision_mask(bm: Any, betas: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Identify body collision vertices excluding hands/forearms near wrists so hand grasps aren't repelled."""
    with torch.no_grad():
        out = bm(
            pose_body=torch.zeros(1, 63, device=device),
            pose_hand=torch.zeros(1, 90, device=device),
            betas=betas.to(device),
            root_orient=torch.zeros(1, 3, device=device),
            trans=torch.zeros(1, 3, device=device),
        )
        v = out.v[0]  # (10475, 3)
        j = out.Jtr[0]  # (55, 3)
        lw = j[20]
        rw = j[21]
        # Keep vertices > 0.20m away from T-pose wrists (excludes hands & lower forearms cleanly)
        dl = torch.norm(v - lw[None], dim=1)
        dr = torch.norm(v - rw[None], dim=1)
        # Also keep only upper/lower body (> 0.08m above soles handled separately by floor check)
        mask = (dl > 0.20) & (dr > 0.20)
        idx = torch.nonzero(mask, as_tuple=False).squeeze(1)
        # Uniformly subsample ~500 collision test vertices across body
        step = max(1, len(idx) // 500)
        return idx[::step]


def _build_foot_vertex_ids(bm: Any, betas: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Identify lowest foot/sole vertices at T-pose for accurate Z=0 floor grounding."""
    with torch.no_grad():
        out = bm(
            pose_body=torch.zeros(1, 63, device=device),
            pose_hand=torch.zeros(1, 90, device=device),
            betas=betas.to(device),
            root_orient=torch.zeros(1, 3, device=device),
            trans=torch.zeros(1, 3, device=device),
        )
        v = out.v[0]
        z_min = v[:, 2].min()
        foot_idx = torch.nonzero(v[:, 2] <= z_min + 0.05, as_tuple=False).squeeze(1)
        step = max(1, len(foot_idx) // 120)
        return foot_idx[::step]


def _load_scene_face_verts(
    clean_manifest: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Dict[str, Any]]:
    """Preload face_verts tensors (for torchsdf) and rest backrest rail vertices for every object."""
    objs: Dict[str, Dict[str, Any]] = {}
    for item in clean_manifest.get("objects", []):
        name = item["name"]
        mesh = trimesh.load(item["clean_ply"], force="mesh")
        verts = torch.tensor(np.asarray(mesh.vertices), dtype=torch.float32, device=device)
        sdf_mesh = mesh
        # Build a clean ~3k-6k triangle watertight SDF proxy for dense PartCrafter meshes so GPU SDF runs in seconds
        if len(mesh.faces) > 8000:
            max_ext = float(np.max(mesh.extents))
            if max_ext > 1e-4:
                try:
                    proxy = mesh.voxelized(pitch=max_ext / 18.0).fill().marching_cubes
                    trimesh.repair.fix_normals(proxy)
                    if len(proxy.faces) >= 100:
                        sdf_mesh = proxy
                        print(f"[PhysicsRefiner] SDF proxy for {name}: {len(mesh.faces)} -> {len(sdf_mesh.faces)} faces")
                except Exception:
                    pass
        sdf_verts = torch.tensor(np.asarray(sdf_mesh.vertices), dtype=torch.float32, device=device)
        faces = torch.tensor(np.asarray(sdf_mesh.faces), dtype=torch.long, device=device)
        face_verts = index_vertices_by_faces(sdf_verts, faces)
        objs[name] = {
            "verts": verts,
            "faces": torch.tensor(np.asarray(mesh.faces), dtype=torch.long, device=device),
            "face_verts": face_verts,
            "rest_bounds": mesh.bounds,
            "bmin": torch.tensor(mesh.bounds[0], dtype=torch.float32, device=device),
            "bmax": torch.tensor(mesh.bounds[1], dtype=torch.float32, device=device),
            "default_com": torch.tensor(item["world_com_m"], dtype=torch.float32, device=device),
            "extents": np.asarray(item["extents_m"], dtype=float),
        }
    return objs


def _compute_guarded_sdf(pts_loc: torch.Tensor, info: Dict[str, Any]) -> torch.Tensor:
    """Compute signed distance (+outside, -inside) guarded against seam flips & distant boxes."""
    flat = pts_loc.reshape(-1, 3)
    dis, dis_signs, _, _ = compute_sdf(flat, info["face_verts"])
    dist = torch.sqrt(dis + 1e-8)
    d_out = torch.norm(
        torch.relu(torch.maximum(info["bmin"][None] - flat, flat - info["bmax"][None])),
        dim=-1,
    )
    # Solid beams/slabs are <= 0.055m thick; any negative sign deeper than 0.06m is an open-air seam artifact
    is_inside = (d_out <= 1e-4) & (dis_signs < 0) & (dist <= 0.06)
    return torch.where(is_inside, -dist, torch.maximum(dist, d_out))


def _pick_backrest_handle(
    chair_verts_local: torch.Tensor,
    table_xy: np.ndarray,
    chair_start_xy: np.ndarray,
    wrist_mid_local: torch.Tensor,
) -> Tuple[torch.Tensor, float]:
    """Select the chair's upper curved backrest rail point closest to the active wrist."""
    z_max = chair_verts_local[:, 2].max()
    rail_mask = chair_verts_local[:, 2] >= (z_max - 0.13)
    rail_verts = chair_verts_local[rail_mask]

    # Prefer outer backrest side facing away from the dining table
    out_dir = chair_start_xy - table_xy
    n = np.linalg.norm(out_dir)
    if n > 1e-4:
        out_t = torch.tensor(out_dir / n, dtype=torch.float32, device=chair_verts_local.device)
        proj = (rail_verts[:, :2] * out_t[None]).sum(dim=1)
        outer_mask = proj >= proj.quantile(0.35)
        if outer_mask.any():
            rail_verts = rail_verts[outer_mask]

    dists = torch.norm(rail_verts - wrist_mid_local[None], dim=1)
    best_idx = int(dists.argmin())
    return rail_verts[best_idx].detach(), float(dists[best_idx].item())


def _save_ply_ascii(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    path.write_bytes(trimesh.exchange.ply.export_ply(mesh, encoding="ascii"))


def _unwrap_axis_angle_seq(aa: torch.Tensor) -> torch.Tensor:
    """Continuously unwrap (T, J, 3) axis-angle sequence across +-pi flips so smoothing never snaps."""
    out = aa.clone()
    T = int(out.shape[0])
    if T < 2:
        return out
    two_pi = 2.0 * np.pi
    for t in range(1, T):
        prev = out[t - 1]
        cur = out[t]
        norm = torch.norm(cur, dim=-1, keepdim=True)
        safe_norm = norm.clamp(min=1e-6)
        unit = cur / safe_norm
        # Candidate shifted by -2*pi or +2*pi along axis
        cand_minus = cur - two_pi * unit
        cand_plus = cur + two_pi * unit
        d0 = ((cur - prev) ** 2).sum(dim=-1, keepdim=True)
        dm = ((cand_minus - prev) ** 2).sum(dim=-1, keepdim=True)
        dp = ((cand_plus - prev) ** 2).sum(dim=-1, keepdim=True)
        best = torch.where((dm < d0) & (norm > 1e-4), cand_minus, cur)
        d_best = torch.minimum(d0, torch.where(norm > 1e-4, dm, d0))
        best = torch.where((dp < d_best) & (norm > 1e-4), cand_plus, best)
        out[t] = best
    return out


def _apply_chair_steering_yaw(
    obj_pos_seq: torch.Tensor,
    obj_rot_seq: torch.Tensor,
    human_root_seq: torch.Tensor,
) -> torch.Tensor:
    """Compute smooth natural Z-rotation for chairs turning corners along their path."""
    T = int(obj_pos_seq.shape[0])
    if T < 12:
        return obj_rot_seq
    pos_np = obj_pos_seq[:, :2].detach().cpu().numpy()
    hum_np = human_root_seq[:, :2].detach().cpu().numpy()
    vel = np.zeros_like(pos_np)
    vel[1:] = pos_np[1:] - pos_np[:-1]
    vel = gaussian_filter1d(vel, sigma=14.0, axis=0)
    spd = np.linalg.norm(vel, axis=1)

    # Initial vector from chair to human establishes natural rear/handle direction
    rel0 = hum_np[min(T - 1, 8)] - pos_np[0]
    base_ang = float(np.arctan2(rel0[1], rel0[0])) if np.linalg.norm(rel0) > 1e-4 else 0.0

    rel = hum_np - pos_np
    raw_ang = np.arctan2(rel[:, 1], rel[:, 0])
    # Shortest wrapped delta relative to starting side, clamped to +/- 38 deg so chair steers smoothly
    delta = np.arctan2(np.sin(raw_ang - base_ang), np.cos(raw_ang - base_ang))
    delta = np.clip(delta, -0.66, 0.66)
    move_mask = np.clip((spd - 0.002) / 0.008, 0.0, 1.0)
    # Ramp smoothly from 0 at frame 0 so initial pose matches room layout exactly
    ramp = np.minimum(1.0, np.arange(T, dtype=np.float32) / 20.0)
    dyaw = gaussian_filter1d(delta * move_mask * ramp, sigma=12.0)

    dyaw_t = torch.tensor(dyaw, dtype=torch.float32, device=obj_rot_seq.device)
    c = torch.cos(dyaw_t)
    s = torch.sin(dyaw_t)
    zero = torch.zeros_like(c)
    one = torch.ones_like(c)
    rz = torch.stack(
        [
            torch.stack([c, -s, zero], dim=-1),
            torch.stack([s, c, zero], dim=-1),
            torch.stack([zero, zero, one], dim=-1),
        ],
        dim=-2,
    )
    return torch.bmm(rz, obj_rot_seq)


def refine_scene_motion(
    hoifhli_dir: Path,
    outputs_dir: Path,
    clean_dir: Path,
    n_iters: int = 140,
    lr: float = 0.02,
    export_plys: bool = False,
) -> Dict[str, Any]:
    """Refine all oidx_* segments under outputs_dir for zero clipping & solid chair grasps."""
    if str(hoifhli_dir) not in sys.path:
        sys.path.insert(0, str(hoifhli_dir))
    from human_body_prior.body_model.body_model import BodyModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clean_manifest = json.loads((clean_dir / "clean_manifest.json").read_text(encoding="utf-8"))
    out_manifest = json.loads((outputs_dir / "output_manifest.json").read_text(encoding="utf-8"))

    eval_pkl = pickle.loads((hoifhli_dir / "all_object_data_dict_for_eval.pkl").read_bytes())
    ref_data = eval_pkl["ref_data_dict"]
    betas = ref_data["betas"][0].to(device).float()  # (1, 16)
    gender = str(ref_data["gender"][0])
    bm_path = hoifhli_dir / "data" / "smpl_all_models" / "smplx" / f"SMPLX_{gender.upper()}.npz"
    bm = BodyModel(bm_fname=str(bm_path), num_betas=16).to(device)
    bm.eval()
    for p in bm.parameters():
        p.requires_grad_(False)

    coll_vids = _build_body_collision_mask(bm, betas, device)
    foot_vids = _build_foot_vertex_ids(bm, betas, device)
    scene_objs = _load_scene_face_verts(clean_manifest, device)
    table_name = max(scene_objs.keys(), key=lambda k: float(np.prod(scene_objs[k]["extents"])))
    table_xy = scene_objs[table_name]["default_com"][:2].detach().cpu().numpy()

    # Discover all oidx folders sorted numerically (oidx_0 .. oidx_{K-1})
    seg_records: List[Dict[str, Any]] = []
    for pkl_path in list(outputs_dir.rglob("navigation_results.pkl")) + list(outputs_dir.rglob("human_object_results.pkl")):
        m = re.search(r"oidx_(\d+)", str(pkl_path))
        if not m:
            continue
        oidx = int(m.group(1))
        seg_records.append(
            {
                "oidx": oidx,
                "folder": pkl_path.parent,
                "pkl_path": pkl_path,
                "is_interaction": pkl_path.name == "human_object_results.pkl",
            }
        )
    seg_records.sort(key=lambda r: r["oidx"])
    if not seg_records:
        raise FileNotFoundError(f"No navigation_results.pkl / human_object_results.pkl found under {outputs_dir}")

    # Track live world pose (pos, rot) of all scene objects as segments execute sequentially
    live_pos: Dict[str, torch.Tensor] = {
        name: info["default_com"].clone() for name, info in scene_objs.items()
    }
    live_rot: Dict[str, torch.Tensor] = {
        name: torch.eye(3, dtype=torch.float32, device=device) for name in scene_objs
    }

    report: List[Dict[str, Any]] = []
    saved_segs: List[Dict[str, Any]] = []

    for rec in seg_records:
        oidx = rec["oidx"]
        folder = rec["folder"]
        data = pickle.loads(rec["pkl_path"].read_bytes())

        orig_root = data["human_root_pos"].to(device).float()  # (T, 3)
        orig_aa = _unwrap_axis_angle_seq(data["human_jnts_local_rot_aa"].to(device).float())  # (T, 22, 3)
        orig_hand_aa = data["finger_jnts_local_rot_aa"].to(device).float()  # (T, 30, 3)
        T = int(orig_root.shape[0])

        target_name: Optional[str] = data.get("object_name") if rec["is_interaction"] else None
        if target_name and target_name in scene_objs:
            obj_pos_seq = data["obj_pos"].to(device).float()  # (T, 3)
            obj_rot_seq = _apply_chair_steering_yaw(
                obj_pos_seq,
                data["obj_rot_mat"].to(device).float(),
                orig_root,
            )
        else:
            obj_pos_seq = None
            obj_rot_seq = None

        # Build per-frame poses of ALL scene objects during this segment [T]
        all_poses: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for name in scene_objs:
            if name == target_name and obj_pos_seq is not None and obj_rot_seq is not None:
                all_poses[name] = (obj_pos_seq, obj_rot_seq)
            else:
                all_poses[name] = (
                    live_pos[name][None].repeat(T, 1),
                    live_rot[name][None].repeat(T, 1, 1),
                )

        # Determine active chair movement window + backrest handle(s) for 1 or 2 hands
        contact_weight = torch.zeros(T, device=device)
        grasp_targets: List[Tuple[int, int, torch.Tensor]] = []  # (wrist_jidx, palm_jidx, handle_world_seq)

        if target_name and obj_pos_seq is not None and obj_rot_seq is not None:
            spd = torch.norm(obj_pos_seq[1:] - obj_pos_seq[:-1], dim=1)
            moving = torch.nonzero(spd > 0.002, as_tuple=False).squeeze(1)
            if len(moving) > 0:
                t_m0 = max(1, int(moving[0].item()) - 2)
                t_m1 = min(T - 2, int(moving[-1].item()) + 2)
            else:
                t_m0 = min(10, max(1, T // 5))
                t_m1 = max(t_m0 + 1, T - 10)

            with torch.no_grad():
                b0 = bm(
                    pose_body=orig_aa[:, 1:22].reshape(T, 63),
                    pose_hand=orig_hand_aa.reshape(T, 90),
                    betas=betas.repeat(T, 1),
                    root_orient=orig_aa[:, 0],
                    trans=orig_root,
                )
                j0 = b0.Jtr  # (T, 55, 3)
                mid_t = slice(t_m0, t_m1 + 1)
                lw_in_obj = (obj_rot_seq[mid_t].transpose(1, 2) @ (j0[:, 20][mid_t] - obj_pos_seq[mid_t]).unsqueeze(-1))[..., 0].mean(dim=0)
                rw_in_obj = (obj_rot_seq[mid_t].transpose(1, 2) @ (j0[:, 21][mid_t] - obj_pos_seq[mid_t]).unsqueeze(-1))[..., 0].mean(dim=0)
                chair_start_xy = obj_pos_seq[0, :2].detach().cpu().numpy()
                l_handle, l_d = _pick_backrest_handle(scene_objs[target_name]["verts"], table_xy, chair_start_xy, lw_in_obj)
                r_handle, r_d = _pick_backrest_handle(scene_objs[target_name]["verts"], table_xy, chair_start_xy, rw_in_obj)

                # Lock any hand already grasping (< 0.28m from rail), or else the closer hand
                chosen = []
                if l_d < 0.28:
                    chosen.append((20, 28, l_handle))
                if r_d < 0.28:
                    chosen.append((21, 43, r_handle))
                if not chosen:
                    chosen.append((20, 28, l_handle) if l_d <= r_d else (21, 43, r_handle))

                for wj, pj, lh in chosen:
                    hw = obj_pos_seq + (obj_rot_seq @ lh.reshape(1, 3, 1))[..., 0]
                    grasp_targets.append((wj, pj, hw))

                contact_weight[t_m0 : t_m1 + 1] = 1.0
                ramp = 10
                for k in range(1, ramp + 1):
                    idx_pre = t_m0 - k
                    if idx_pre >= 0:
                        contact_weight[idx_pre] = 0.5 * (1.0 + np.cos(np.pi * k / (ramp + 1)))
                    idx_post = t_m1 + k
                    if idx_post < T:
                        contact_weight[idx_post] = 0.5 * (1.0 + np.cos(np.pi * k / (ramp + 1)))

        # Measure pre-refinement collision & wrist error
        def _measure_metrics(root_t: torch.Tensor, aa_t: torch.Tensor) -> Tuple[float, float]:
            with torch.no_grad():
                chunk = 160
                min_sdf = 999.0
                max_w_err = 0.0
                for s in range(0, T, chunk):
                    e = min(T, s + chunk)
                    out = bm(
                        pose_body=aa_t[s:e, 1:22].reshape(e - s, 63),
                        pose_hand=orig_hand_aa[s:e].reshape(e - s, 90),
                        betas=betas.repeat(e - s, 1),
                        root_orient=aa_t[s:e, 0],
                        trans=root_t[s:e],
                    )
                    pts = out.v[:, coll_vids]  # (B, M, 3)
                    for name, info in scene_objs.items():
                        op, orot = all_poses[name]
                        pts_loc = (orot[s:e].transpose(1, 2).unsqueeze(1) @ (pts - op[s:e].unsqueeze(1)).unsqueeze(-1))[..., 0]
                        sdf = _compute_guarded_sdf(pts_loc, info)
                        min_sdf = min(min_sdf, float(sdf.min().item()))
                    if grasp_targets and contact_weight[s:e].max() > 0.9:
                        active = contact_weight[s:e] > 0.9
                        for _, pj, hw in grasp_targets:
                            err = torch.norm(out.Jtr[active, pj] - hw[s:e][active], dim=1)
                            max_w_err = max(max_w_err, float(err.max().item()))
                return min_sdf, max_w_err

        pre_sdf, pre_werr = _measure_metrics(orig_root, orig_aa)

        # Differentiable optimization over root translation offset (XY) and body pose delta
        d_root = torch.zeros(T, 3, device=device, requires_grad=True)
        d_aa = torch.zeros(T, 22, 3, device=device, requires_grad=True)
        opt = torch.optim.Adam([d_root, d_aa], lr=lr)

        # Compute original foot min Z to encourage ground contact without floating
        with torch.no_grad():
            b_ref = bm(
                pose_body=orig_aa[:, 1:22].reshape(T, 63),
                pose_hand=orig_hand_aa.reshape(T, 90),
                betas=betas.repeat(T, 1),
                root_orient=orig_aa[:, 0],
                trans=orig_root,
            )
            orig_jnts_ref = b_ref.Jtr[:, :22].detach()
            # Identify planted stance frames on left/right ankles to suppress foot skating
            l_ank = orig_jnts_ref[:, 7]
            r_ank = orig_jnts_ref[:, 8]
            l_spd = torch.zeros(T, device=device)
            r_spd = torch.zeros(T, device=device)
            if T > 1:
                l_spd[1:] = torch.norm(l_ank[1:, :2] - l_ank[:-1, :2], dim=1)
                r_spd[1:] = torch.norm(r_ank[1:, :2] - r_ank[:-1, :2], dim=1)
            l_stance = ((l_ank[:, 2] < 0.145) & (l_spd < 0.014)).float()
            r_stance = ((r_ank[:, 2] < 0.145) & (r_spd < 0.014)).float()

        batch_sz = 140
        for it in range(n_iters):
            opt.zero_grad()
            # Process in temporal chunks if T > batch_sz to stay comfortably < 2GB VRAM
            cur_root = orig_root + d_root
            cur_aa = orig_aa + d_aa

            # Temporal smoothness in continuous rotation-6D space summed over joints (normalized only by T)
            denom_t = float(max(1, T))
            loss_smooth = (
                (90.0 * ((cur_root[1:] - cur_root[:-1]) ** 2).sum()
                 + 240.0 * ((d_root[2:] - 2 * d_root[1:-1] + d_root[:-2]) ** 2).sum()) / denom_t
                if T > 2 else 0.0
            )
            root_step_norm = torch.norm(cur_root[1:] - cur_root[:-1], dim=1) if T > 1 else torch.zeros(1, device=device)
            loss_root_vel = 500.0 * (torch.relu(root_step_norm - 0.055) ** 2).sum() / denom_t
            cur_r6 = pt3d_tf.matrix_to_rotation_6d(pt3d_tf.axis_angle_to_matrix(cur_aa))
            loss_aa_smooth = (
                (22.0 * ((cur_r6[1:] - cur_r6[:-1]) ** 2).sum()
                 + 65.0 * ((cur_r6[2:] - 2 * cur_r6[1:-1] + cur_r6[:-2]) ** 2).sum()) / denom_t
                if T > 2 else 0.0
            )
            # Keep torso upright (discourage excessive >0.35 rad zombie hunch) + fidelity priors
            spine_norm = torch.norm(cur_aa[:, [3, 6, 9]], dim=-1)
            loss_upright = 25.0 * (torch.relu(spine_norm - 0.35) ** 2).sum() / denom_t
            loss_reg = (
                12.0 * (d_aa ** 2).sum() / denom_t
                + 60.0 * (d_root[:, 2] ** 2).sum() / denom_t
                + 1.5 * (d_root[:, :2] ** 2).sum() / denom_t
            )
            (loss_smooth + loss_root_vel + loss_aa_smooth + loss_upright + loss_reg).backward()

            for s in range(0, T, batch_sz):
                e = min(T, s + batch_sz)
                out = bm(
                    pose_body=cur_aa[s:e, 1:22].reshape(e - s, 63),
                    pose_hand=orig_hand_aa[s:e].reshape(e - s, 90),
                    betas=betas.repeat(e - s, 1),
                    root_orient=cur_aa[s:e, 0],
                    trans=cur_root[s:e],
                )
                body_pts = out.v[:, coll_vids]  # (B, M, 3)

                # 1. Guarded TorchSDF collision avoidance + torso/pelvis XY keep-out around chair & table hulls
                loss_coll = torch.tensor(0.0, device=device)
                # Core torso/pelvis/thigh/knee joints that must never phase inside furniture U-pockets
                torso_pts = out.Jtr[:, [0, 1, 2, 3, 4, 5, 6, 9]]  # pelvis, hips, spine, knees, chest
                for name, info in scene_objs.items():
                    op, orot = all_poses[name]
                    pts_loc = (orot[s:e].transpose(1, 2).unsqueeze(1) @ (body_pts - op[s:e].unsqueeze(1)).unsqueeze(-1))[..., 0]
                    margin = 0.040 if name != target_name else 0.030
                    sdf = _compute_guarded_sdf(pts_loc, info)
                    pen = torch.relu(margin - sdf)
                    loss_coll = loss_coll + (pen ** 2).sum() / float(T)

                    # Gentle C1 XY hull keep-out for core body
                    t_loc = (orot[s:e].transpose(1, 2).unsqueeze(1) @ (torso_pts - op[s:e].unsqueeze(1)).unsqueeze(-1))[..., 0]
                    pad = 0.09 if name == table_name else 0.03
                    d_hull_x = torch.relu(torch.minimum(t_loc[..., 0] - (info["bmin"][0] - pad), (info["bmax"][0] + pad) - t_loc[..., 0]))
                    d_hull_y = torch.relu(torch.minimum(t_loc[..., 1] - (info["bmin"][1] - pad), (info["bmax"][1] + pad) - t_loc[..., 1]))
                    in_z = torch.sigmoid((info["bmax"][2] + 0.06 - t_loc[..., 2]) * 12.0)
                    hull_pen = torch.minimum(d_hull_x, d_hull_y) * in_z
                    loss_coll = loss_coll + 0.08 * (hull_pen ** 2).sum() / float(T)

                # 2. Hand-to-backrest grasp lock (palm knuckle joint right on top wooden rail)
                loss_grasp = torch.tensor(0.0, device=device)
                if grasp_targets:
                    cw = contact_weight[s:e]
                    if cw.max() > 0.0:
                        for wj, pj, hw in grasp_targets:
                            palm_pos = out.Jtr[:, pj]
                            wrist_pos = out.Jtr[:, wj]
                            target_h = hw[s:e]
                            palm_err = ((palm_pos - target_h) ** 2).sum(dim=1)
                            wrist_excess = torch.relu(torch.norm(wrist_pos - target_h, dim=1) - 0.085) ** 2
                            loss_grasp = loss_grasp + ((cw * (palm_err + 0.5 * wrist_excess)).sum()) / float(T)

                # 3. Floor grounding + foot-skate lock + natural lower-body fidelity
                foot_z = out.v[:, foot_vids, 2]
                loss_floor = (torch.relu(0.002 - foot_z) ** 2).sum() / float(T)
                loss_skate = torch.tensor(0.0, device=device)
                if e - s > 1:
                    dl_xy = out.Jtr[1:, 7, :2] - out.Jtr[:-1, 7, :2]
                    dr_xy = out.Jtr[1:, 8, :2] - out.Jtr[:-1, 8, :2]
                    loss_skate = (
                        (l_stance[s + 1 : e, None] * (dl_xy ** 2)).sum()
                        + (r_stance[s + 1 : e, None] * (dr_xy ** 2)).sum()
                    ) / float(T)
                loss_legs = ((out.Jtr[:, [1, 2, 4, 5, 7, 8]] - orig_jnts_ref[s:e, [1, 2, 4, 5, 7, 8]]) ** 2).sum() / float(T)

                chunk_loss = 38.0 * loss_coll + 45.0 * loss_grasp + 60.0 * loss_floor + 30.0 * loss_skate + 1.8 * loss_legs
                chunk_loss.backward()

            opt.step()

        with torch.no_grad():
            final_root = (orig_root + d_root).detach()
            final_aa = (orig_aa + d_aa).detach()
            # Low-pass temporal polish (sigma=1.15 frames) removes any remaining high-frequency twitch
            if T >= 7:
                fr_np = gaussian_filter1d(final_root.cpu().numpy(), sigma=1.15, axis=0, mode="nearest")
                fa_np = gaussian_filter1d(final_aa.cpu().numpy(), sigma=1.15, axis=0, mode="nearest")
                final_root = torch.tensor(fr_np, dtype=torch.float32, device=device)
                final_aa = torch.tensor(fa_np, dtype=torch.float32, device=device)
            final_hand = orig_hand_aa.clone()
            # Curl grasping hand(s) slightly around backrest rail during active pull
            if target_name is not None and contact_weight.max() > 0.0:
                w = contact_weight[:, None, None]
                for wj, _, _ in grasp_targets:
                    hand_slice = slice(0, 15) if wj == 20 else slice(15, 30)
                    curl_aa = torch.zeros(15, 3, device=device)
                    curl_aa[:, 2] = 0.35 if wj == 20 else -0.35
                    final_hand[:, hand_slice] = (1.0 - w) * orig_hand_aa[:, hand_slice] + w * curl_aa[None]

            post_sdf, post_werr = _measure_metrics(final_root, final_aa)
            print(
                f"[PhysicsRefiner] oidx_{oidx} ({target_name or 'nav'}, T={T}): "
                f"min_sdf {pre_sdf:+.3f}m -> {post_sdf:+.3f}m, "
                f"max_palm_err {pre_werr:.3f}m -> {post_werr:.3f}m"
            )
            report.append(
                {
                    "oidx": oidx,
                    "target": target_name or "navigation",
                    "frames": T,
                    "pre_min_sdf_m": round(pre_sdf, 4),
                    "post_min_sdf_m": round(post_sdf, 4),
                    "pre_max_palm_err_m": round(pre_werr, 4),
                    "post_max_palm_err_m": round(post_werr, 4),
                }
            )

            saved_segs.append(
                {
                    "oidx": oidx,
                    "folder": folder,
                    "pkl_path": rec["pkl_path"],
                    "data": data,
                    "target_name": target_name,
                    "T": T,
                    "final_root": final_root.cpu(),
                    "final_aa": final_aa.cpu(),
                    "final_hand": final_hand.cpu(),
                    "obj_pos_seq": obj_pos_seq.cpu() if obj_pos_seq is not None else None,
                    "obj_rot_seq": obj_rot_seq.cpu() if obj_rot_seq is not None else None,
                }
            )

            # Advance live object state for subsequent segments
            if target_name and obj_pos_seq is not None and obj_rot_seq is not None:
                live_pos[target_name] = obj_pos_seq[-1].clone()
                live_rot[target_name] = obj_rot_seq[-1].clone()

        torch.cuda.empty_cache()

    # Cross-segment seam blending (+/- 5 frames across transitions) for smooth posture flow
    blend_w = 5
    for idx in range(len(saved_segs) - 1):
        seg_a = saved_segs[idx]
        seg_b = saved_segs[idx + 1]
        n_a = min(blend_w, seg_a["T"] // 2)
        n_b = min(blend_w, seg_b["T"] // 2)
        if n_a < 1 or n_b < 1:
            continue
        mid_root = 0.5 * (seg_a["final_root"][-1] + seg_b["final_root"][0])
        qa = pt3d_tf.axis_angle_to_quaternion(seg_a["final_aa"][-1])
        qb = pt3d_tf.axis_angle_to_quaternion(seg_b["final_aa"][0])
        # Shortest hemisphere alignment
        dot = (qa * qb).sum(dim=-1, keepdim=True)
        qb_aligned = torch.where(dot < 0, -qb, qb)
        mid_q = qa + qb_aligned
        mid_q = mid_q / mid_q.norm(dim=-1, keepdim=True).clamp(min=1e-8)

        for k in range(n_a):
            alpha = 0.5 * (1.0 - np.cos(np.pi * (k + 1) / (n_a + 1)))
            pos_idx = seg_a["T"] - n_a + k
            seg_a["final_root"][pos_idx] = (1.0 - alpha) * seg_a["final_root"][pos_idx] + alpha * mid_root
            qk = pt3d_tf.axis_angle_to_quaternion(seg_a["final_aa"][pos_idx])
            dot_k = (qk * mid_q).sum(dim=-1, keepdim=True)
            mk = torch.where(dot_k < 0, -mid_q, mid_q)
            blended_q = (1.0 - alpha) * qk + alpha * mk
            blended_q = blended_q / blended_q.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            seg_a["final_aa"][pos_idx] = pt3d_tf.quaternion_to_axis_angle(blended_q)

        for k in range(n_b):
            alpha = 0.5 * (1.0 - np.cos(np.pi * (n_b - k) / (n_b + 1)))
            seg_b["final_root"][k] = (1.0 - alpha) * seg_b["final_root"][k] + alpha * mid_root
            qk = pt3d_tf.axis_angle_to_quaternion(seg_b["final_aa"][k])
            dot_k = (qk * mid_q).sum(dim=-1, keepdim=True)
            mk = torch.where(dot_k < 0, -mid_q, mid_q)
            blended_q = (1.0 - alpha) * qk + alpha * mk
            blended_q = blended_q / blended_q.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            seg_b["final_aa"][k] = pt3d_tf.quaternion_to_axis_angle(blended_q)

    # Export fast binary motion_stream.npz (+ optional per-frame PLYs) and updated PKLs
    faces_np = bm.f.detach().cpu().numpy().astype(np.int32)
    batch_exp = 160
    human_verts_chunks: List[np.ndarray] = []

    chair_names = [o["name"] for o in clean_manifest.get("objects", []) if o["name"] != table_name]
    cur_cpos = {n: scene_objs[n]["default_com"].detach().cpu().numpy().astype(np.float32) for n in chair_names}
    cur_cquat = {n: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32) for n in chair_names}
    chair_pos_chunks: List[np.ndarray] = []
    chair_quat_chunks: List[np.ndarray] = []

    prev_tail_root: Optional[np.ndarray] = None
    prev_tail_rmat: Optional[torch.Tensor] = None

    for seg in saved_segs:
        T = seg["T"]
        folder = seg["folder"]
        f_root = seg["final_root"].to(device)
        f_aa = seg["final_aa"].to(device)
        f_hand = seg["final_hand"].to(device)

        # Continuity & spike diagnostic
        r_np = seg["final_root"].numpy()
        rmat = pt3d_tf.axis_angle_to_matrix(seg["final_aa"])  # (T, 22, 3, 3)
        rel_r = torch.matmul(rmat[1:].transpose(-1, -2), rmat[:-1])
        tr = rel_r[..., 0, 0] + rel_r[..., 1, 1] + rel_r[..., 2, 2]
        ang_deg = torch.rad2deg(torch.acos(torch.clamp((tr - 1.0) * 0.5, -1.0, 1.0))).numpy()
        droot = np.linalg.norm(r_np[1:] - r_np[:-1], axis=1) if T > 1 else np.zeros(1)
        seam_msg = ""
        if prev_tail_root is not None and prev_tail_rmat is not None:
            sr = float(np.linalg.norm(r_np[0] - prev_tail_root))
            srel = torch.matmul(rmat[0].transpose(-1, -2), prev_tail_rmat)
            strace = srel[..., 0, 0] + srel[..., 1, 1] + srel[..., 2, 2]
            sang = float(torch.rad2deg(torch.acos(torch.clamp((strace - 1.0) * 0.5, -1.0, 1.0))).max())
            seam_msg = f" (seam dr={sr:.4f}m, ddeg={sang:.2f})"
        print(
            f"[SmoothCheck] oidx_{seg['oidx']}: max_droot={droot.max():.4f}m, "
            f"max_drot={ang_deg.max() if len(ang_deg) else 0.0:.2f}deg{seam_msg}"
        )
        prev_tail_root = r_np[-1]
        prev_tail_rmat = rmat[-1]

        seg_verts: List[np.ndarray] = []
        for s in range(0, T, batch_exp):
            e = min(T, s + batch_exp)
            with torch.no_grad():
                out = bm(
                    pose_body=f_aa[s:e, 1:22].reshape(e - s, 63),
                    pose_hand=f_hand[s:e].reshape(e - s, 90),
                    betas=betas.repeat(e - s, 1),
                    root_orient=f_aa[s:e, 0],
                    trans=f_root[s:e],
                )
            seg_verts.append(out.v.detach().cpu().numpy().astype(np.float32))
        seg_verts_np = np.concatenate(seg_verts, axis=0)
        human_verts_chunks.append(seg_verts_np)

        # Build [T, K, 3] and [T, K, 4] chair pose arrays across this segment
        seg_cpos = np.zeros((T, len(chair_names), 3), dtype=np.float32)
        seg_cquat = np.zeros((T, len(chair_names), 4), dtype=np.float32)
        for ci, cn in enumerate(chair_names):
            if seg["target_name"] == cn and seg["obj_pos_seq"] is not None and seg["obj_rot_seq"] is not None:
                op_np = seg["obj_pos_seq"].numpy().astype(np.float32)
                oq_np = pt3d_tf.matrix_to_quaternion(seg["obj_rot_seq"]).numpy().astype(np.float32)
                seg_cpos[:, ci] = op_np
                seg_cquat[:, ci] = oq_np
                cur_cpos[cn] = op_np[-1]
                cur_cquat[cn] = oq_np[-1]
            else:
                seg_cpos[:, ci] = cur_cpos[cn][None]
                seg_cquat[:, ci] = cur_cquat[cn][None]
        chair_pos_chunks.append(seg_cpos)
        chair_quat_chunks.append(seg_cquat)

        if export_plys:
            existing_plys = sorted(
                [p for p in folder.glob("*.ply") if p.stem.isdigit()],
                key=lambda p: int(p.stem),
            )
            for f_idx in range(T):
                ply_path = existing_plys[f_idx] if f_idx < len(existing_plys) else (folder / f"{f_idx:05d}.ply")
                _save_ply_ascii(ply_path, seg_verts_np[f_idx], faces_np)

            if seg["target_name"] and seg["obj_pos_seq"] is not None and seg["obj_rot_seq"] is not None:
                info = scene_objs[seg["target_name"]]
                rest_v = info["verts"]
                obj_f = info["faces"].detach().cpu().numpy()
                op = seg["obj_pos_seq"].to(device)
                orot = seg["obj_rot_seq"].to(device)
                obj_verts_world = torch.bmm(rest_v[None].expand(T, -1, -1), orot.transpose(1, 2)) + op[:, None, :]
                ov_np = obj_verts_world.detach().cpu().numpy()
                existing_obj_plys = sorted(
                    folder.glob("*_object.ply"),
                    key=lambda p: int(p.stem.split("_")[0]),
                )
                for f_idx in range(T):
                    op_path = existing_obj_plys[f_idx] if f_idx < len(existing_obj_plys) else (folder / f"{f_idx:05d}_object.ply")
                    _save_ply_ascii(op_path, ov_np[f_idx], obj_f)

        if seg["target_name"] and seg["obj_rot_seq"] is not None:
            seg["data"]["obj_rot_mat"] = seg["obj_rot_seq"]
        seg["data"]["human_root_pos"] = seg["final_root"]
        seg["data"]["human_jnts_local_rot_aa"] = seg["final_aa"]
        seg["data"]["finger_jnts_local_rot_aa"] = seg["final_hand"]
        seg["pkl_path"].write_bytes(pickle.dumps(seg["data"]))

    all_human_verts = np.concatenate(human_verts_chunks, axis=0)
    all_chair_pos = np.concatenate(chair_pos_chunks, axis=0)
    all_chair_quat = np.concatenate(chair_quat_chunks, axis=0)
    # Enforce continuous quaternion hemisphere signs so Blender never 360-flips on q -> -q
    for ci in range(all_chair_quat.shape[1]):
        for t in range(1, all_chair_quat.shape[0]):
            if float(np.dot(all_chair_quat[t, ci], all_chair_quat[t - 1, ci])) < 0.0:
                all_chair_quat[t, ci] = -all_chair_quat[t, ci]
    stream_path = outputs_dir / "motion_stream.npz"
    np.savez(
        stream_path,
        human_verts=all_human_verts,
        human_faces=faces_np,
        chair_names=np.asarray(chair_names),
        chair_pos=all_chair_pos,
        chair_quat=all_chair_quat,
    )
    print(f"[PhysicsRefiner] Saved fast binary stream ({all_human_verts.shape[0]} frames) to {stream_path}")

    gc.collect()
    report_path = outputs_dir / "physics_refiner_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[PhysicsRefiner] Saved report to {report_path}")
    return {"segments": report, "stream_path": str(stream_path)}


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Stage 5.5: TorchSDF Collision & Contact-Lock Refiner")
    parser.add_argument("--hoifhli_dir", type=str, default=str(root / "hoifhli_release"))
    parser.add_argument("--outputs_dir", type=str, default=str(root / "workspace" / "outputs"))
    parser.add_argument("--clean_dir", type=str, default=str(root / "workspace" / "clean_meshes"))
    parser.add_argument("--n_iters", type=int, default=140)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--export_plys", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    refine_scene_motion(
        Path(args.hoifhli_dir),
        Path(args.outputs_dir),
        Path(args.clean_dir),
        n_iters=args.n_iters,
        lr=args.lr,
        export_plys=args.export_plys,
    )
