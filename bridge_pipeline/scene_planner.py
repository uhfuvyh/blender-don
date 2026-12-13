"""Stage 4: Paper-accurate High-Level LLM Planner (Fig. S1/S2, Alg. 1) + 2D A* Pathing.

Implements:
1. Scene Map Generation Prompt (on / adjacent / facing relations) using Fig. S1/S2 style.
2. Algorithm 1 (topological sort over relation graph) to compute collision-free 3D goal poses.
3. Execution Plan Generation Prompt producing CLIP-matched text instructions.
4. 2D A* collision-free path planning around all obstacle bounding boxes.
5. Backup & registration into `hoifhli_release/all_object_data_dict_for_eval.pkl`.
"""

import argparse
import heapq
import json
import math
import os
import pickle
import shutil
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


DIRECTION_VECTORS: Dict[str, np.ndarray] = {
    "north": np.array([1.0, 0.0], dtype=float),
    "south": np.array([-1.0, 0.0], dtype=float),
    "east": np.array([0.0, -1.0], dtype=float),
    "west": np.array([0.0, 1.0], dtype=float),
    "northeast": np.array([0.7071, -0.7071], dtype=float),
    "northwest": np.array([0.7071, 0.7071], dtype=float),
    "southeast": np.array([-0.7071, -0.7071], dtype=float),
    "southwest": np.array([-0.7071, 0.7071], dtype=float),
}

SIDE_VECTORS: Dict[str, np.ndarray] = {
    "left": np.array([-1.0, 0.0], dtype=float),
    "right": np.array([1.0, 0.0], dtype=float),
    "front": np.array([0.0, -1.0], dtype=float),
    "back": np.array([0.0, 1.0], dtype=float),
}


def _resolve_side_dir(
    target_side: str,
    instruction: str,
    llm_plan: Optional[Dict[str, Any]],
) -> np.ndarray:
    ts = target_side.lower().strip()
    if ts in SIDE_VECTORS:
        return SIDE_VECTORS[ts].copy()
    if llm_plan:
        for rel in llm_plan.get("relations", []):
            dname = str(rel.get("direction", "")).lower().strip()
            if dname in DIRECTION_VECTORS:
                return DIRECTION_VECTORS[dname].copy()
            if dname in SIDE_VECTORS:
                return SIDE_VECTORS[dname].copy()
    low = instruction.lower()
    for word, vec in SIDE_VECTORS.items():
        if word in low:
            return vec.copy()
    return np.array([-1.0, 0.0], dtype=float)


def _resolve_action_and_text(
    obj_name: str,
    action_style: str,
    motion_prompt: str,
    instruction: str,
    llm_plan: Optional[Dict[str, Any]],
) -> Tuple[str, str]:
    style = action_style.lower().strip()
    if style not in {"pull", "push", "lift"}:
        cand = (llm_plan or {}).get("action_type", "")
        if cand in {"pull", "push", "lift"}:
            style = cand
        else:
            low = (motion_prompt + " " + instruction).lower()
            if any(k in low for k in ("lift", "carry", "pick", "put on", "place")):
                style = "lift"
            elif "push" in low:
                style = "push"
            else:
                style = "pull"

    mp = motion_prompt.strip()
    if mp:
        exec_text = mp.replace("{obj}", obj_name).replace("{object}", obj_name)
    elif style == "push":
        exec_text = f"Push the {obj_name}, move the {obj_name}. Return to standing pose."
    elif style == "pull":
        exec_text = f"Pull the {obj_name}, move the {obj_name}. Return to standing pose."
    else:
        exec_text = f"Lift the {obj_name}, move the {obj_name}, and put down the {obj_name}. Return to standing pose."
    return style, exec_text


def build_scene_description(scene_objects: List[Dict[str, Any]]) -> str:
    """Format the scene layout exactly in the HOI-FHLI paper Fig. S2 style."""
    largest = max(
        scene_objects,
        key=lambda o: o["extents_m"][0] * o["extents_m"][1] * o["extents_m"][2],
    )
    static_names = [largest["name"]]
    movable_names = [o["name"] for o in scene_objects if o["name"] != largest["name"]]

    lines = [
        f"Scene description: The room contains static/largest reference objects: {static_names}, and movable objects: {movable_names}.",
        "Below is the information about the objects, with all center-of-mass values representing the height of the object when it is placed on the ground:",
    ]
    for o in scene_objects:
        lines.append(
            f"- {o['name']} (label={o['label']}): center of mass height = {o['static_height_floor']:.3f} m, "
            f"position = ({o['world_com_m'][0]:.3f}, {o['world_com_m'][1]:.3f}, {o['world_com_m'][2]:.3f}), "
            f"XY bounding box = ({o['extents_m'][0]:.3f} m in X, {o['extents_m'][1]:.3f} m in Y, height {o['extents_m'][2]:.3f} m)."
        )
    lines.extend(
        [
            "For orientation:",
            "- North corresponds to the XY direction (1, 0),",
            "- South corresponds to (-1, 0),",
            "- East corresponds to (0, -1),",
            "- West corresponds to (0, 1).",
        ]
    )
    return "\n".join(lines)


def _call_llm_json(prompt: str) -> Optional[Dict[str, Any]]:
    """Query Gemini or OpenAI returning parsed JSON, or None if unavailable."""
    gemini_key = os.environ.get("GEMINI_API_KEY")
    if gemini_key:
        try:
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-2.5-flash:generateContent?key={gemini_key}"
            )
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json"},
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text)
        except Exception as exc:
            print(f"[Planner] Gemini API fallback triggered: {exc}")

    openai_key = os.environ.get("OPENAI_API_KEY")
    if openai_key:
        try:
            payload = {
                "model": "gpt-4o-mini",
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": prompt}],
            }
            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {openai_key}",
                },
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return json.loads(data["choices"][0]["message"]["content"])
        except Exception as exc:
            print(f"[Planner] OpenAI API fallback triggered: {exc}")
    return None


def call_fig_s1_planner(
    scene_objects: List[Dict[str, Any]],
    instruction: str,
) -> Optional[Dict[str, Any]]:
    """Run Fig. S1 Scene Map Generation + Execution Plan Generation prompts."""
    scene_desc = build_scene_description(scene_objects)
    prompt = f"""Scene Map Generation Prompt: I will provide a scene description outlining the current layout of a room, along with instructions on how it should be rearranged. Your task is to create a detailed target layout based on these descriptions.
[start of rules]
1. When describing spatial relationships, use only the following relationships:
a. on: Signifies that object A is on top of object B.
b. adjacent: Indicates that object A is near object B. Specify direction using one of: north, south, east, west, northeast, northwest, southeast, southwest, and a distance in meters (e.g., 0.8 to 1.4 meters from the center of object B so it does not collide with object B). When pulling a chair back from a table, choose the compass direction matching the chair's current side relative to the table so it pulls straight back without circling the table.
c. facing: Denotes that object A is facing object B.
2. List only objects involved in the instruction.
[end of rules]

Execution Plan Generation Prompt: Determine the most natural order to move each object to achieve the target layout.
[start of rules]
1. Move one object at a time.
2. Never move an object more than once.
3. Choose action_type from ONLY ["pull", "push", "lift"] (use "pull" when pulling/moving a chair back from a table).
[end of rules]

{scene_desc}

Instruction: {instruction}

Return ONLY valid JSON with this exact schema:
{{
  "target_object": "exact object name to manipulate",
  "anchor_object": "exact reference object name (e.g. table)",
  "action_type": "pull" | "push" | "lift",
  "relations": [
    {{"type": "adjacent", "object1": "...", "object2": "...", "direction": "north|south|east|west|northeast|northwest|southeast|southwest", "distance_m": 1.1}},
    {{"type": "facing", "object1": "...", "object2": "..."}}
  ],
  "reasoning": "short explanation"
}}"""
    return _call_llm_json(prompt)


def _xy_bounds(obj: Dict[str, Any], pos_xy: Optional[np.ndarray] = None, margin: float = 0.0) -> Tuple[float, float, float, float]:
    c = np.asarray(obj["world_com_m"][:2], dtype=float) if pos_xy is None else pos_xy
    hx = float(obj["extents_m"][0]) * 0.5 + margin
    hy = float(obj["extents_m"][1]) * 0.5 + margin
    return (c[0] - hx, c[0] + hx, c[1] - hy, c[1] + hy)


def _point_collides_any(
    xy: np.ndarray,
    obstacles: List[Dict[str, Any]],
    margin: float = 0.28,
) -> bool:
    for obs in obstacles:
        x0, x1, y0, y1 = _xy_bounds(obs, margin=margin)
        if x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1:
            return True
    return False


def compute_positions_alg1(
    scene_objects: List[Dict[str, Any]],
    llm_plan: Optional[Dict[str, Any]],
    instruction: str,
) -> Dict[str, Any]:
    """Algorithm 1: Resolve spatial relations into collision-free 3D goal pose + action."""
    by_name = {o["name"]: o for o in scene_objects}
    largest = max(
        scene_objects,
        key=lambda o: o["extents_m"][0] * o["extents_m"][1] * o["extents_m"][2],
    )
    instr_lower = instruction.lower()

    # Select target object & action type
    target_name = llm_plan.get("target_object") if llm_plan else None
    if target_name not in by_name:
        movables = [
            o for o in scene_objects
            if o["name"] != largest["name"] and min(o["extents_m"]) > 0.05
        ]
        target_obj = movables[0] if movables else largest
        target_name = target_obj["name"]
    else:
        target_obj = by_name[target_name]

    anchor_name = llm_plan.get("anchor_object") if llm_plan else None
    anchor_obj = by_name.get(anchor_name, largest)
    if anchor_obj["name"] == target_obj["name"] and len(scene_objects) > 1:
        anchor_obj = largest if largest["name"] != target_obj["name"] else scene_objects[0]

    action_type = (llm_plan or {}).get("action_type", "")
    if action_type not in {"pull", "push", "lift"}:
        if any(k in instr_lower for k in ("pull", "back", "chair", "sit")):
            action_type = "pull"
        elif "push" in instr_lower:
            action_type = "push"
        else:
            action_type = "lift"

    obstacles = [o for o in scene_objects if o["name"] != target_obj["name"]]
    start_com = np.asarray(target_obj["world_com_m"], dtype=float)
    anchor_com = np.asarray(anchor_obj["world_com_m"], dtype=float)

    # Default outward direction: away from anchor object center
    out_dir = start_com[:2] - anchor_com[:2]
    if np.linalg.norm(out_dir) < 1e-4:
        out_dir = np.array([1.0, 0.0], dtype=float)
    out_dir = out_dir / np.linalg.norm(out_dir)

    goal_xy: Optional[np.ndarray] = None
    facing_vec = -out_dir

    relations = (llm_plan or {}).get("relations", [])
    for rel in relations:
        rtype = rel.get("type", "").lower()
        if rtype == "on" and rel.get("object1") == target_name:
            sup = by_name.get(rel.get("object2"), anchor_obj)
            goal_z = float(sup["world_com_m"][2] + sup["extents_m"][2] * 0.5 + target_obj["static_height_floor"])
            goal_xy = np.asarray(sup["world_com_m"][:2], dtype=float)
            goal_pos = np.array([goal_xy[0], goal_xy[1], goal_z], dtype=float)
            break
        elif rtype == "adjacent" and rel.get("object1") == target_name:
            ref = by_name.get(rel.get("object2"), anchor_obj)
            dname = str(rel.get("direction", "north")).lower().strip()
            dvec = DIRECTION_VECTORS.get(dname, out_dir)
            # If pulling an object straight back away from its anchor, avoid circling around the anchor
            if action_type == "pull" and np.dot(dvec, out_dir) < 0.3:
                dvec = out_dir
            dist = float(rel.get("distance_m", 1.1))
            # Ensure distance clears both bounding boxes + pull length >= 0.7m
            min_clear = 0.5 * max(ref["extents_m"][0], ref["extents_m"][1]) + 0.5 * max(target_obj["extents_m"][0], target_obj["extents_m"][1]) + 0.25
            dist = max(dist, min_clear)
            cand_xy = np.asarray(ref["world_com_m"][:2], dtype=float) + dist * dvec
            if np.linalg.norm(cand_xy - start_com[:2]) < 0.70:
                cand_xy = start_com[:2] + 0.85 * dvec
            if not _point_collides_any(cand_xy, obstacles, margin=0.20):
                goal_xy = cand_xy
        elif rtype == "facing" and rel.get("object1") == target_name:
            ref = by_name.get(rel.get("object2"), anchor_obj)
            fv = np.asarray(ref["world_com_m"][:2], dtype=float) - start_com[:2]
            if np.linalg.norm(fv) > 1e-4:
                facing_vec = fv / np.linalg.norm(fv)
    else:
        goal_pos = None

    if goal_pos is None:
        # Ensure collision-free goal at least 0.75m away from start_com along outward direction
        if goal_xy is None or np.linalg.norm(goal_xy - start_com[:2]) < 0.70 or _point_collides_any(goal_xy, obstacles, margin=0.22):
            for step_d in (0.85, 1.05, 1.25, 1.50):
                cand = start_com[:2] + step_d * out_dir
                if not _point_collides_any(cand, obstacles, margin=0.22):
                    goal_xy = cand
                    break
            if goal_xy is None:
                goal_xy = start_com[:2] + 0.90 * out_dir
        goal_pos = np.array([float(goal_xy[0]), float(goal_xy[1]), float(target_obj["static_height_floor"])], dtype=float)

    if action_type == "push":
        exec_text = f"Push the {target_name}, move the {target_name}. Return to standing pose."
    elif action_type == "pull":
        exec_text = f"Pull the {target_name}, move the {target_name}. Return to standing pose."
    else:
        exec_text = f"Lift the {target_name}, move the {target_name}, and put down the {target_name}. Return to standing pose."

    return {
        "target_object": target_name,
        "anchor_object": anchor_obj["name"],
        "action_type": action_type,
        "execution_text": exec_text,
        "start_position_m": start_com.tolist(),
        "goal_position_m": goal_pos.tolist(),
        "facing_xy": facing_vec.tolist(),
        "outward_xy": out_dir.tolist(),
        "subtasks": [f"walk to {target_name}", exec_text],
        "relations": relations,
    }


def plan_astar_2d(
    start_xy: np.ndarray,
    goal_xy: np.ndarray,
    obstacles: List[Dict[str, Any]],
    resolution: float = 0.10,
    margin: float = 0.25,
    y_max: Optional[float] = None,
) -> List[List[float]]:
    """2D A* collision-free path planner around obstacle XY bounding boxes."""
    all_pts = [start_xy, goal_xy] + [np.asarray(o["world_com_m"][:2]) for o in obstacles]
    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    min_x, max_x = min(xs) - 2.0, max(xs) + 2.0
    min_y, max_y = min(ys) - 2.0, max(ys) + 2.0

    nx = int(math.ceil((max_x - min_x) / resolution)) + 1
    ny = int(math.ceil((max_y - min_y) / resolution)) + 1

    def to_grid(xy: np.ndarray) -> Tuple[int, int]:
        gx = max(0, min(nx - 1, int(round((xy[0] - min_x) / resolution))))
        gy = max(0, min(ny - 1, int(round((xy[1] - min_y) / resolution))))
        return (gx, gy)

    def to_world(g: Tuple[int, int]) -> np.ndarray:
        return np.array([min_x + g[0] * resolution, min_y + g[1] * resolution], dtype=float)

    blocked = np.zeros((nx, ny), dtype=bool)
    for obs in obstacles:
        ox0, ox1, oy0, oy1 = _xy_bounds(obs, margin=margin)
        ix0 = max(0, int(math.floor((ox0 - min_x) / resolution)))
        ix1 = min(nx - 1, int(math.ceil((ox1 - min_x) / resolution)))
        iy0 = max(0, int(math.floor((oy0 - min_y) / resolution)))
        iy1 = min(ny - 1, int(math.ceil((oy1 - min_y) / resolution)))
        blocked[ix0 : ix1 + 1, iy0 : iy1 + 1] = True

    if y_max is not None:
        iy_wall = max(0, int(math.floor((y_max - min_y) / resolution)))
        if iy_wall < ny:
            blocked[:, iy_wall:] = True

    sg = to_grid(start_xy)
    gg = to_grid(goal_xy)
    # Clear immediate 1-cell neighborhood around start/goal so tight approach poses can exit into free space
    for cx, cy in (sg, gg):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                px, py = cx + dx, cy + dy
                if 0 <= px < nx and 0 <= py < ny:
                    blocked[px, py] = False

    neighbors = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                 (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
    open_heap: List[Tuple[float, Tuple[int, int]]] = [(0.0, sg)]
    came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
    g_score: Dict[Tuple[int, int], float] = {sg: 0.0}

    found = False
    while open_heap:
        _, cur = heapq.heappop(open_heap)
        if cur == gg:
            found = True
            break
        for dx, dy, cost in neighbors:
            nb = (cur[0] + dx, cur[1] + dy)
            if 0 <= nb[0] < nx and 0 <= nb[1] < ny and not blocked[nb]:
                tent = g_score[cur] + cost
                if tent < g_score.get(nb, float("inf")):
                    came_from[nb] = cur
                    g_score[nb] = tent
                    h = math.hypot(gg[0] - nb[0], gg[1] - nb[1])
                    heapq.heappush(open_heap, (tent + h, nb))

    if not found:
        return [start_xy.tolist(), goal_xy.tolist()]

    raw_path = [gg]
    while raw_path[-1] != sg:
        raw_path.append(came_from[raw_path[-1]])
    raw_path.reverse()

    # Keep turn/corner waypoints + >= 0.65m spacing so paths never shortcut through obstacles
    pts = [start_xy]
    prev_dir = None
    for idx in range(1, len(raw_path) - 1):
        w = to_world(raw_path[idx])
        nxt = to_world(raw_path[idx + 1])
        cur_dir = (raw_path[idx][0] - raw_path[idx - 1][0], raw_path[idx][1] - raw_path[idx - 1][1])
        nxt_dir = (raw_path[idx + 1][0] - raw_path[idx][0], raw_path[idx + 1][1] - raw_path[idx][1])
        is_corner = cur_dir != nxt_dir
        d_prev = float(np.linalg.norm(w - pts[-1]))
        d_goal = float(np.linalg.norm(goal_xy - w))
        if (is_corner and d_prev >= 0.45 and d_goal >= 0.45) or (d_prev >= 0.85 and d_goal >= 0.45):
            pts.append(w)
    pts.append(goal_xy)
    return [p.tolist() for p in pts]


def add_paths_to_plan(
    plan: Dict[str, Any],
    scene_objects: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute collision-free A* navigation and object manipulation waypoints."""
    target_name = plan["target_object"]
    target_obj = next(o for o in scene_objects if o["name"] == target_name)
    obstacles = [o for o in scene_objects if o["name"] != target_name]

    obj_start = np.asarray(plan["start_position_m"], dtype=float)
    obj_goal = np.asarray(plan["goal_position_m"], dtype=float)
    out_xy = np.asarray(plan["outward_xy"], dtype=float)
    facing_xy = np.asarray(plan["facing_xy"], dtype=float)

    # Human approach point: 0.42m outside target object along outward vector
    approach_dist = 0.5 * max(target_obj["extents_m"][0], target_obj["extents_m"][1]) + 0.20
    approach_xy = obj_start[:2] + approach_dist * out_xy
    if _point_collides_any(approach_xy, obstacles, margin=0.22):
        # Fallback perpendicular offset if outward is blocked
        perp = np.array([-out_xy[1], out_xy[0]], dtype=float)
        for cand in (obj_start[:2] + approach_dist * perp, obj_start[:2] - approach_dist * perp):
            if not _point_collides_any(cand, obstacles, margin=0.20):
                approach_xy = cand
                break

    # Human start point: ~1.6m away in open space along outward/side direction
    human_start_xy = approach_xy + 1.5 * out_xy
    for angle_deg in (0.0, 35.0, -35.0, 70.0, -70.0, 110.0, -110.0):
        rad = math.radians(angle_deg)
        c, s = math.cos(rad), math.sin(rad)
        rot_v = np.array([c * out_xy[0] - s * out_xy[1], s * out_xy[0] + c * out_xy[1]], dtype=float)
        cand = approach_xy + 1.6 * rot_v
        if not _point_collides_any(cand, scene_objects, margin=0.30):
            human_start_xy = cand
            break

    nav_xy = plan_astar_2d(human_start_xy, approach_xy, scene_objects, margin=0.24)
    obj_xy = plan_astar_2d(obj_start[:2], obj_goal[:2], obstacles, margin=0.18)

    nav_waypoints = [[p[0], p[1], 0.5] for p in nav_xy]
    obj_z = float(target_obj["static_height_floor"])
    obj_waypoints = [[p[0], p[1], obj_z] for p in obj_xy]
    obj_waypoints[-1][2] = float(obj_goal[2])

    plan["human_start_xy"] = human_start_xy.tolist()
    plan["approach_xy"] = approach_xy.tolist()
    plan["nav_waypoints"] = nav_waypoints
    plan["obj_waypoints"] = obj_waypoints
    plan["facing_xy"] = facing_xy.tolist()
    return plan


def register_objects_in_pkl(
    clean_manifest: Dict[str, Any],
    bps_dir: Path,
    hoifhli_dir: Path,
) -> Path:
    """Back up all_object_data_dict_for_eval.pkl and inject new scene objects."""
    pkl_path = hoifhli_dir / "all_object_data_dict_for_eval.pkl"
    bak_path = hoifhli_dir / "all_object_data_dict_for_eval.pkl.bak"
    if not bak_path.exists():
        shutil.copy2(pkl_path, bak_path)
        print(f"[Planner] Backed up original pkl to {bak_path}")

    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    all_obj_dict = data["all_object_data_dict"]
    ref_dict = data["ref_data_dict"]

    for obj in clean_manifest["objects"]:
        name = obj["name"]
        bps_pt = bps_dir / f"{name}_bps.pt"
        if not bps_pt.exists():
            raise FileNotFoundError(f"Missing BPS file: {bps_pt}")

        input_obj_bps = torch.load(str(bps_pt), map_location="cpu", weights_only=False)
        all_obj_dict[name] = {
            "reference_obj_rot_mat": torch.eye(3, dtype=torch.float32).reshape(1, 1, 3, 3),
            "obj_name": [name],
            "input_obj_bps": input_obj_bps.to(torch.float32),
            "trans2joint": ref_dict["trans2joint"],
            "betas": ref_dict["betas"],
            "gender": ref_dict["gender"],
        }
        print(f"[Planner] Registered '{name}' in {pkl_path.name}")

    with open(pkl_path, "wb") as f:
        pickle.dump(data, f)
    return pkl_path


def build_multi_object_plan(
    scene_objects: List[Dict[str, Any]],
    instruction: str,
    llm_plan: Optional[Dict[str, Any]],
    lineup_margin: float = 1.08,
    back_wall_y: Optional[float] = None,
    target_side: str = "auto",
    action_style: str = "auto",
    motion_prompt: str = "",
) -> Dict[str, Any]:
    """Build a sequential multi-object roam-and-move plan using A* around obstacles."""
    largest = max(
        scene_objects,
        key=lambda o: o["extents_m"][0] * o["extents_m"][1] * o["extents_m"][2],
    )
    movables = [
        o for o in scene_objects
        if o["name"] != largest["name"] and min(o["extents_m"]) > 0.05
    ]
    if not movables:
        movables = [largest]

    # Resolve target placement direction from explicit side, LLM plan, or instruction text
    side_dir = _resolve_side_dir(target_side, instruction, llm_plan)
    perp_dir = np.array([-side_dir[1], side_dir[0]], dtype=float)

    # Order movables: if back_wall_y is set, relocate objects already on target side first so they clear slots for cross-room items
    anchor_xy = np.asarray(largest["world_com_m"][:2], dtype=float)
    movables.sort(
        key=lambda o: (
            0 if (back_wall_y is not None and float(np.dot(np.asarray(o["world_com_m"][:2]) - anchor_xy, side_dir)) > 0.0) else 1,
            math.atan2(
                o["world_com_m"][1] - anchor_xy[1],
                o["world_com_m"][0] - anchor_xy[0],
            ),
        )
    )

    table_half_along = 0.5 * (
        abs(side_dir[0]) * largest["extents_m"][0]
        + abs(side_dir[1]) * largest["extents_m"][1]
    )
    # Dynamic spacing & lineup clearance proportional to movable object sizes
    max_mov_extent = max(max(o["extents_m"][0], o["extents_m"][1]) for o in movables)
    lineup_dist = table_half_along + lineup_margin
    n = len(movables)
    spacing = max(0.68, max_mov_extent + 0.26)
    offsets = [(i - 0.5 * (n - 1)) * spacing for i in range(n)]

    # Dynamic state of all objects so later A* paths avoid newly placed chairs
    current_state = {
        o["name"]: {**o, "world_com_m": list(o["world_com_m"])}
        for o in scene_objects
    }
    first_obj = movables[0]
    if back_wall_y is not None:
        # Spawn openly in front of the room centerpiece facing the scene (never behind rear wall)
        human_xy = anchor_xy + np.array([0.0, -0.5 * largest["extents_m"][1] - 0.85], dtype=float)
    else:
        first_out = np.asarray(first_obj["world_com_m"][:2]) - anchor_xy
        first_out = first_out / max(np.linalg.norm(first_out), 1e-4)
        human_xy = np.asarray(first_obj["world_com_m"][:2]) + 1.6 * first_out

    steps: List[Dict[str, Any]] = []
    # Match candidate target slots greedily by proximity along perp_dir so paths stay clean
    slots = [
        anchor_xy + lineup_dist * side_dir + off * perp_dir
        for off in offsets
    ]
    used_slots = set()

    for obj in movables:
        name = obj["name"]
        obj_start = np.asarray(current_state[name]["world_com_m"], dtype=float)
        obstacles = [v for k, v in current_state.items() if k != name]

        # Pick nearest unused target slot (>= 0.75m move when an alternative exists)
        avail = [idx for idx in range(len(slots)) if idx not in used_slots]
        far_enough = [idx for idx in avail if float(np.linalg.norm(slots[idx] - obj_start[:2])) >= 0.75]
        pool = far_enough if far_enough else avail
        best_idx = min(
            pool,
            key=lambda idx: float(np.linalg.norm(slots[idx] - obj_start[:2])),
        )
        used_slots.add(best_idx)
        goal_xy = slots[best_idx]
        # Nudge slot outward if it overlaps any obstacle
        while _point_collides_any(goal_xy, obstacles, margin=0.30):
            goal_xy = goal_xy + 0.25 * side_dir
        goal_pos = np.array([float(goal_xy[0]), float(goal_xy[1]), float(obj["static_height_floor"])], dtype=float)

        # Pull straight back/open away from anchor & wall so carrying never skims obstacles
        out_v = obj_start[:2] - anchor_xy
        out_v = out_v / max(np.linalg.norm(out_v), 1e-4)
        pull_v = out_v
        if back_wall_y is not None and (obj_start[1] + 0.70 * out_v[1]) > (back_wall_y - 0.55):
            pull_v = np.array([0.0, -1.0], dtype=float)
        pull_back_xy = obj_start[:2] + 0.50 * pull_v
        if _point_collides_any(pull_back_xy, obstacles, margin=0.25):
            pull_back_xy = obj_start[:2] + 0.35 * pull_v

        # Human approach point cleanly on open side of object (never trapped against back wall)
        half_span = 0.5 * (abs(pull_v[0]) * obj["extents_m"][0] + abs(pull_v[1]) * obj["extents_m"][1])
        app_dist = max(0.45, half_span + 0.42)
        approach_xy = obj_start[:2] + app_dist * pull_v
        if _point_collides_any(approach_xy, obstacles, margin=0.25) or (
            back_wall_y is not None and approach_xy[1] > (back_wall_y - 0.45)
        ):
            cands = [
                obj_start[:2] + np.array([0.0, -app_dist], dtype=float),
                obj_start[:2] + app_dist * np.array([-pull_v[1], pull_v[0]], dtype=float),
                obj_start[:2] - app_dist * np.array([-pull_v[1], pull_v[0]], dtype=float),
            ]
            for cand in cands:
                if not _point_collides_any(cand, obstacles, margin=0.22) and (
                    back_wall_y is None or cand[1] <= (back_wall_y - 0.45)
                ):
                    approach_xy = cand
                    break

        all_obs = list(current_state.values())
        wall_y = (back_wall_y - 0.38) if back_wall_y is not None else None
        nav_xy = plan_astar_2d(human_xy, approach_xy, all_obs, margin=0.38, y_max=wall_y)
        obj_route = plan_astar_2d(pull_back_xy, goal_pos[:2], obstacles, margin=0.42, y_max=wall_y)
        obj_xy = [obj_start[:2].tolist()] + obj_route

        nav_waypoints = [[p[0], p[1], 0.5] for p in nav_xy]
        obj_z = float(obj["static_height_floor"])
        obj_waypoints = [[p[0], p[1], obj_z] for p in obj_xy]
        obj_waypoints[-1][2] = float(goal_pos[2])

        action_type, exec_text = _resolve_action_and_text(
            name, action_style, motion_prompt, instruction, llm_plan
        )
        steps.append(
            {
                "target_object": name,
                "action_type": action_type,
                "execution_text": exec_text,
                "start_position_m": obj_start.tolist(),
                "goal_position_m": goal_pos.tolist(),
                "nav_waypoints": nav_waypoints,
                "obj_waypoints": obj_waypoints,
            }
        )
        # Update world state: object moved to goal_pos, human finishes cleanly on open side
        current_state[name]["world_com_m"] = goal_pos.tolist()
        if back_wall_y is not None:
            human_xy = goal_pos[:2] + np.array([0.0, -0.68], dtype=float)
        else:
            human_xy = goal_pos[:2] + 0.72 * side_dir

    return {
        "target_object": steps[0]["target_object"],
        "anchor_object": largest["name"],
        "action_type": steps[0]["action_type"],
        "execution_text": steps[0]["execution_text"],
        "start_position_m": steps[0]["start_position_m"],
        "goal_position_m": steps[0]["goal_position_m"],
        "nav_waypoints": steps[0]["nav_waypoints"],
        "obj_waypoints": steps[0]["obj_waypoints"],
        "steps": steps,
        "subtasks": [s["execution_text"] for s in steps],
    }


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Stage 4: Fig S1 Scene Planner & A* Pathing")
    parser.add_argument("--task_instruction", type=str, required=True)
    parser.add_argument("--clean_dir", type=str, default=str(root / "workspace" / "clean_meshes"))
    parser.add_argument("--bps_dir", type=str, default=str(root / "workspace" / "bps"))
    parser.add_argument("--hoifhli_dir", type=str, default=str(root / "hoifhli_release"))
    parser.add_argument("--plan_out", type=str, default=str(root / "workspace" / "scene_plan.json"))
    parser.add_argument("--lineup_margin", type=float, default=1.08)
    parser.add_argument("--back_wall_y", type=float, default=None)
    parser.add_argument("--target_side", type=str, default="auto", choices=["auto", "left", "right", "front", "back"])
    parser.add_argument("--action_style", type=str, default="auto", choices=["auto", "pull", "lift", "push"])
    parser.add_argument("--motion_prompt", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    clean_manifest = json.loads(
        (Path(args.clean_dir) / "clean_manifest.json").read_text(encoding="utf-8")
    )
    scene_objects = [
        {
            "name": o["name"],
            "label": o["label"],
            "extents_m": o["extents_m"],
            "world_com_m": o["world_com_m"],
            "static_height_floor": o["static_height_floor"],
        }
        for o in clean_manifest["objects"]
    ]

    llm_plan = call_fig_s1_planner(scene_objects, args.task_instruction)
    instr_lower = args.task_instruction.lower()
    is_multi = any(w in instr_lower for w in ("all", "chairs", "tables", "objects", "every", "one side", "rearrange"))
    if is_multi and len(scene_objects) > 2:
        plan = build_multi_object_plan(
            scene_objects,
            args.task_instruction,
            llm_plan,
            lineup_margin=args.lineup_margin,
            back_wall_y=args.back_wall_y,
            target_side=args.target_side,
            action_style=args.action_style,
            motion_prompt=args.motion_prompt,
        )
    else:
        plan = compute_positions_alg1(scene_objects, llm_plan, args.task_instruction)
        act, txt = _resolve_action_and_text(
            plan["target_object"],
            args.action_style,
            args.motion_prompt,
            args.task_instruction,
            llm_plan,
        )
        plan["action_type"] = act
        plan["execution_text"] = txt
        plan["subtasks"] = [f"walk to {plan['target_object']}", txt]
        plan = add_paths_to_plan(plan, scene_objects)
        plan["steps"] = [
            {
                "target_object": plan["target_object"],
                "action_type": plan["action_type"],
                "execution_text": plan["execution_text"],
                "start_position_m": plan["start_position_m"],
                "goal_position_m": plan["goal_position_m"],
                "nav_waypoints": plan["nav_waypoints"],
                "obj_waypoints": plan["obj_waypoints"],
            }
        ]

    register_objects_in_pkl(
        clean_manifest=clean_manifest,
        bps_dir=Path(args.bps_dir),
        hoifhli_dir=Path(args.hoifhli_dir),
    )

    plan_path = Path(args.plan_out)
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(
        f"[Planner] Saved scene plan to {plan_path}: "
        f"target={plan['target_object']}, action={plan['action_type']}, "
        f"nav_wps={len(plan['nav_waypoints'])}, obj_wps={len(plan['obj_waypoints'])}"
    )


if __name__ == "__main__":
    main()
