"""A 轨给模型的技能说明（接在 Agent2Act 的 BASE_INSTRUCTIONS 后面）和每次决策上下文里的 skills 段。
技能 = 原子操作（skills/atoms.py），任务 = 原子操作的组合。同一套文字对所有被测模型相同（BMK 三轨测评设计 · A 轨原则 4）。"""
from __future__ import annotations

from .geometry import attached_size

ATOM_LIST = ["navigate_to", "look_at", "reach", "approach", "close_gripper", "open_gripper", "move_hand", "rotate_wrist",
             "pull_arc", "push_arc", "insert", "set_gripper", "wipe", "give", "shake", "move_both_hands", "both_arms",
             "set_posture", "retract", "push_base"]


def SKILL_INSTRUCTIONS(strict: bool, allow_base_move: bool, unsupported=None, base_move_max_m: float = 0.3) -> str:
    """unsupported：这个机型没有的原子操作（skills/robot.py），它们的说明不给模型。
    base_move_max_m：单个 base_move 路点的平移上限（按机型）。"""
    lines = ["", "", "SKILLS (skill track)"]
    if strict:
        lines.append(
            "In this benchmark you control the robot ONLY through atomic skills. Direct end-effector poses "
            "(left_pose / right_pose), waist_yaw and raw gripper commands are rejected"
            + (f"; base_move remains available for base corrections (at most {base_move_max_m:.2f} m per waypoint; "
               "use navigate_to for anything longer)." if allow_base_move else ".")
        )
    lines += [
        "A motion decision whose waypoints are skills, each waypoint exactly one {\"<skill>\": {arguments}}, runs those "
        "skills in order without asking you. You may give one skill (and look at the result before the next) or a "
        "whole sequence (e.g. reach, approach, close_gripper, move_hand up). The sequence stops at the first skill that "
        "fails. Afterwards recent_events has a \"skill_finished\" event: result \"executed\" or \"failed\", and on "
        "failure failed_step (1-based), reason and message; steps lists what each skill did. \"executed\" only means "
        "the motions were carried out: skills do NOT check whether the task step succeeded. Look at the new images and "
        "decide yourself (is the object in the gripper, is the door open far enough, is it on the table).",
        "Giving a reach together with the moves that follow it (approach / move_hand / rotate_wrist of the same arm, "
        "with close_gripper / open_gripper in between) lets the arm planner choose an arm configuration that can do "
        "the whole sequence; a sequence that cannot be done as a whole fails at step 1 and nothing moves. A reach "
        "given alone is planned so that approaching the point and lifting 10 cm afterwards stay possible.",
        "Skills do not know where objects are: every target comes from you. Failures say what went wrong, not how to "
        "fix it, and no skill checks whether the task step succeeded.",
        "A <point> is either {\"camera\": \"head\" | \"hand_left\" | \"hand_right\", \"pixel\": [u, v]} — a pixel in "
        "that camera image exactly as attached to this request (u to the right, v down, origin at the top-left corner; "
        "image sizes are in context skills.image_sizes) — the skill reads the depth at that pixel and converts it to a "
        "3-D point; or {\"base\": [x, y, z]} in metres in base_link (x forward, y left, z up). Prefer pixels: point at "
        "the exact part to touch (the handle bar, the top of the object, the free spot on the table).",
        "A <direction> is up, down, forward, back, left, right (base_link), advance / retreat (along / against the "
        "gripper's current approach direction) or a base_link vector [x, y, z].",
        "Skills (arm: \"left\" or \"right\"; omitted = the arm used last, or for reach the arm on the point's side):",
        "  navigate_to: <goal>  (see NAVIGATION SKILL) drive the base. Always the only waypoint of its decision.",
        "  look_at: {\"point\": <point>} or {\"yaw_deg\": d}  turn the waist (torso, both arms and the head camera) "
        "toward a point / to an absolute waist yaw (0 = straight ahead, positive = left).",
        "  reach: {\"arm\", \"point\": <point>, \"approach\": \"top\" | \"front\" | \"normal\" | [x, y, z], "
        "\"fingers\": \"horizontal\" | \"vertical\", \"finger_yaw_deg\", \"standoff_m\": 0.12, \"insert_m\": 0.0}  "
        "move the gripper to standoff_m before the target along the approach direction, open (unless it is holding "
        "something). The target is the point moved insert_m further along the approach (negative = stop short, e.g. "
        "-0.05 to end 5 cm above a table spot). approach: \"top\" = from above, \"front\" = horizontally from the "
        "robot, \"normal\" = straight into the surface at the point (estimated from depth; use it for handles on "
        "doors and drawers), or a vector. For a horizontal approach to a vertical surface the target depth is the "
        "nearest surface within 1.5 cm of the given pixel (e.g. the front of a handle bar in front of the door). Fingers close across the approach; \"horizontal\" from left/right, "
        "\"vertical\" from above/below; finger_yaw_deg rotates them about the approach (omitted: the skill tries a "
        "few). If the exact target cannot be reached, the skill only tries rotations about the approach direction "
        "(every 15 deg from above when finger_yaw_deg is omitted, otherwise within ±30 deg) and positions within 2 cm "
        "of the point; a point further off the intended part is not corrected. Failures: ik_unreachable (no arm "
        "configuration reaches the target and then does the following moves), blocked, no_depth. While the arm holds "
        "something and you give neither approach, fingers nor finger_yaw_deg, reach keeps the gripper's current "
        "orientation (the object is not tilted), comes down vertically onto the point and only turns about the vertical "
        "axis (within ±90 deg) if needed; arm defaults to the arm that holds something.",
        "  approach: {\"arm\", \"distance_m\"}  move straight along the gripper's approach direction; default = up to "
        "the reach target. Touching things at the end is normal. Failure: blocked (stopped well before the target).",
        "  close_gripper: {\"arm\"}  close and hold. Failure: closed_empty (nothing between the fingers).",
        "  open_gripper: {\"arm\": \"left\" | \"right\" | \"both\"}  open (release).",
        "  set_gripper: {\"arm\", \"closure\": 0..1}  set the gripper opening (0 = fully open, 1 = fully closed), e.g. "
        "to squeeze tongs or hold something soft; reports the measured closure, no failure.",
        "  move_hand: {\"arm\", \"direction\": <direction>, \"distance_m\": 0.10}  move the gripper in a straight line "
        "keeping its orientation: lift (up 0.10–0.15), lower onto a surface (down), back off (retreat 0.08), press a "
        "button (down 0.03–0.05 after reaching 5 cm above it), push or pull. Failures: blocked, slipped (a held object "
        "fell out).",
        "  rotate_wrist: {\"arm\", \"angle_deg\", \"axis\": \"approach\" | \"forward\" | \"left\" | \"up\" | [x, y, z]}  "
        "rotate the gripper about its centre (pour: hold the container above the target, then rotate 100–130 deg "
        "about forward; rotate back afterwards). Failure: slipped.",
        "  pull_arc: {\"arm\", \"direction\": \"left\" | \"right\" | \"up\" | \"down\", \"target_deg\": 90}  with a door / "
        "lid handle already grasped (reach with approach \"normal\", approach, close_gripper), swing it open along an "
        "arc: direction is the side the door swings toward as seen from the robot (a door hinged on its left edge "
        "swings open to the left; up for a flap hinged at the top). The skill estimates the hinge radius from depth "
        "and from how the handle actually moves, and stops at about target_deg without releasing. A drawer is pulled "
        "with move_hand retreat instead. Failures: blocked, slipped, no_progress, ik_unreachable. It does "
        "not report the door angle: check it in the images.",
        "  push_arc: {\"arm\", \"direction\": \"left\" | \"right\" | \"up\" | \"down\", \"target_deg\": 60}  "
        "push a door / lid along its arc AWAY from the robot without grasping: first put the hand on its surface (reach "
        "with approach \"normal\" on the door surface + approach); direction is the hinge side as seen from the robot; "
        "it pushes about target_deg (use it to close a door that opened toward you, or to push open a door that swings "
        "away). Failures: blocked, no_progress, ik_unreachable.",
        "  wipe: {\"arm\", \"size_m\": [0.20, 0.10], \"passes\": 3, \"press_m\": 0.01}  wipe back and forth over an area "
        "centred where the hand (or the held tool) is now, pressing press_m into the surface: put the tool on the "
        "surface first (reach + approach). The surface is the one the last reach of this arm saw (else a table top). "
        "Failures: blocked, slipped.",
        "  give: {\"arm\", \"point\": <point where the person's hand is>, \"timeout_s\": 20}  hold the held object out at "
        "the point (keeping its orientation), wait until the person pulls it (the hand is pulled away or the grip "
        "changes), then open and back off. Failure: not_taken (nobody took it; still holding), plus reach failures.",
        "  insert: {\"arm\", \"point\": <point at the opening: hole, slot, cup mouth>, \"direction\": <direction> (down), "
        "\"pre_m\": 0.05, \"depth_m\": 0.03}  with an object held, line it up pre_m before the point along direction "
        "keeping the current gripper orientation (turn the object first with rotate_wrist if it must be aligned), then "
        "push it slowly straight in to depth_m past the point; it does not release. Failures: not_holding, blocked "
        "(stopped short; inserted_m says how far it got past the point), slipped, ik_unreachable.",
        "  shake: {\"arm\", \"angle_deg\": 20, \"times\": 4, \"axis\": \"left\"}  rock a held object back and forth.",
        "  move_both_hands: {\"direction\", \"distance_m\"}  with one object held by both grippers, move both together.",
        "  both_arms: {\"left\": {\"<skill>\": {arguments}}, \"right\": {\"<skill>\": {arguments}}}  run one skill on each "
        "arm at the same time (reach, approach, move_hand, rotate_wrist, close_gripper, open_gripper, insert), e.g. both "
        "hands reaching the two handles of a pot, then approach, then close. Each arm is planned on its own (the arms "
        "are not checked against each other); if either side fails the step fails and the message says which arm.",
        "  set_posture: {\"height\": \"low\" | \"normal\" | \"high\"} or {\"height_delta_m\": -0.12..0.22}, "
        "{\"lean_deg\": -20..45}  lower / raise the body (low ≈ 12 cm lower, high ≈ 22 cm higher than normal) and lean "
        "the torso forward (positive) to reach low shelves or look down; the arms and head camera move with the torso. "
        "Failures: out_of_range, blocked.",
        "  retract: {\"arm\": \"left\" | \"right\" | \"both\"}  bring the arm(s) back close to the body; an arm holding "
        "something carries it in front of the body (do this before navigate_to).",
        "  push_base: {\"goal\": <navigate_to goal>}  with a cart handle grasped, drive base and cart together to the "
        "goal. Failures: not_holding, blocked, slipped.",
        "Typical sequences: pick = reach (top or front) + approach + close_gripper + move_hand up; place = reach "
        "(point on the support, insert_m about -(half the object height + 0.01), standoff 0.10) + approach + "
        "open_gripper + move_hand up; open a door = reach (handle, approach normal) + approach + close_gripper + "
        "pull_arc, then open_gripper + move_hand retreat + retract.",
        "Every skill decision counts toward the episode budget and the episode time limit (skill execution time "
        "counts); plan efficiently. When the task is done, return status complete.",
    ]
    skip = tuple(f"  {n}:" for n in (unsupported or {}))
    lines = [ln for ln in lines if not (skip and ln.startswith(skip))]
    return "\n".join(lines) + "\n"


def skills_context(state, strict: bool, allow_base_move: bool, max_calls: int, unsupported=None,
                   base_move_max_m: float = 0.3) -> dict:
    cfg = state.cfg
    sizes = {}
    if state.calib is not None:
        for cam, e in state.calib.entries.items():
            k = e["intrinsics"]
            w, h = attached_size(k["width"], k["height"], cfg.image_max_side)
            sizes[cam] = [w, h]
    else:       # 每帧标定（G1）：最近一帧观测里的源分辨率
        for cam, (w0, h0) in (getattr(state, "image_sizes", None) or {}).items():
            sizes[cam] = list(attached_size(w0, h0, cfg.image_max_side))
    out = {
        "waypoint_form": "each waypoint is exactly one {\"<skill>\": {arguments}}; several waypoints = a sequence run in "
                         "order (navigate_to alone)",
        "available": [a for a in ATOM_LIST if a not in (unsupported or {})] + (["base_move"] if allow_base_move else []),
        "direct_pose_control": not strict,
        "image_sizes": sizes,
        "point_forms": ["{\"camera\": name, \"pixel\": [u, v]}", "{\"base\": [x, y, z]}"],
        "skill_decisions_this_episode": state.calls,
        "failed_decisions_this_episode": state.failures,
        "last_result": state.last,
    }
    if allow_base_move:
        out["base_move_max_m"] = round(base_move_max_m, 2)
    if max_calls:
        out["decision_budget"] = max_calls
    return out
