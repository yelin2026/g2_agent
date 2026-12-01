"""A 轨给模型的技能说明（接在 Agent2Act 的 BASE_INSTRUCTIONS 后面）和每次决策上下文里的 skills 段。
同一套文字对所有被测模型相同（BMK 三轨测评设计 · A 轨原则 4）。"""
from __future__ import annotations

from .geometry import attached_size


def SKILL_INSTRUCTIONS(strict: bool, allow_base_move: bool) -> str:
    lines = ["", "", "SKILLS (skill track)"]
    if strict:
        lines.append(
            "In this benchmark you control the robot ONLY through parameterised skills. Direct end-effector poses "
            "(left_pose / right_pose), waist_yaw and raw gripper commands are rejected"
            + ("; base_move remains available for small base corrections." if allow_base_move else ".")
        )
    lines += [
        "A motion decision whose ONLY waypoint is {\"<skill>\": {arguments}} runs that skill to the end without asking "
        "you; afterwards recent_events contains a \"skill_finished\" event with result \"executed\" or \"failed\", a "
        "reason and a message. \"executed\" only means the motion was carried out: the skill does NOT check whether the "
        "task step succeeded. Look at the new images and decide yourself (is the door open far enough, is the object "
        "in the gripper, is it on the table). A failed skill moved nothing harmful on purpose; choose different "
        "arguments (another point, approach, direction, standing position) and try again.",
        "Skills do not know where objects are: every target comes from you.",
        "A <point> is either {\"camera\": \"head\" | \"hand_left\" | \"hand_right\", \"pixel\": [u, v]} — a pixel in "
        "that camera image exactly as attached to this request (u to the right, v down, origin at the top-left corner; "
        "image sizes are in context skills.image_sizes) — the skill reads the depth at that pixel and converts it to a "
        "3-D point; or {\"base\": [x, y, z]} in metres in base_link (x forward, y left, z up). Prefer pixels: point at "
        "the exact part to touch (the handle bar, the top of the object), not at its outline.",
        "Skills (arm: \"left\" or \"right\"; omitted = the arm on that side):",
        "  navigate_to: <goal>  (see NAVIGATION SKILL) drive the base.",
        "  look_at: {\"point\": <point>} or {\"yaw_deg\": d}  turn the waist (torso, both arms and the head camera) toward a "
        "point / to an absolute waist yaw (0 = straight ahead, positive = left).",
        "  grasp: {\"arm\", \"point\": <point>, \"approach\": \"top\" | \"front\" | [x, y, z], \"fingers\": \"horizontal\" | "
        "\"vertical\", \"finger_yaw_deg\": 0, \"insert_m\": 0.0}  open, move to a pre-grasp 12 cm before the point along "
        "the approach direction, move in until the gripper centre is at the point (+ insert_m further along the "
        "approach), close, lift 10 cm. Fingers close across the approach direction; \"horizontal\" closes them from "
        "left/right, \"vertical\" from above/below; finger_yaw_deg rotates the closing direction about the approach. "
        "Failures: ik_unreachable (stand closer / choose another approach), blocked (hit something before reaching "
        "the point), closed_empty (nothing between the fingers), slipped.",
        "  place: {\"arm\", \"point\": <point on the support surface>, \"release_height_m\": 0.08}  carry the held "
        "object above the point, lower until the gripper centre is release_height_m above the point, open, lift the "
        "hand. If lowering hits something it stops without releasing (failure blocked).",
        "  open_articulated: {\"arm\", \"handle\": <point on the handle>, \"direction\": \"left\" | \"right\" | \"up\" | "
        "\"down\" | \"pull\", \"target_deg\": 90, \"pull_m\": 0.25}  grasp the handle and open the door: direction is the "
        "side the door swings toward as seen from the robot (the hinge side: a door hinged on its left edge swings "
        "open to the left; \"up\" for a flap hinged at the top, \"down\" for one hinged at the bottom, \"pull\" for a "
        "drawer pulled straight out by pull_m). The skill estimates the hinge radius from depth and from how the "
        "handle actually moves, pulls in steps up to about target_deg, releases and backs off. A wrong direction "
        "usually fails with blocked or slipped. It does not report the door angle: check it in the images and call "
        "again (with a smaller target_deg) if the door is not open far enough.",
        "  push_cart: {\"goal\": <navigate_to goal>}  with the cart handle already grasped, drive base and cart together "
        "to the goal (turn, drive, turn). Failures: not_holding, blocked, slipped.",
        "  release: {\"arm\": \"left\" | \"right\" | \"both\"}  open the gripper(s).",
        "  retract: {\"arm\": \"left\" | \"right\" | \"both\"}  move the arm(s) back to the safe pose close to the body.",
        "Every skill call counts toward the episode budget and the episode time limit (skill execution time counts); "
        "plan efficiently. When the task is done, return status complete.",
    ]
    return "\n".join(lines) + "\n"


def skills_context(state, strict: bool, allow_base_move: bool, max_calls: int) -> dict:
    cfg = state.cfg
    sizes = {}
    if state.calib is not None:
        for cam, e in state.calib.entries.items():
            k = e["intrinsics"]
            w, h = attached_size(k["width"], k["height"], cfg.image_max_side)
            sizes[cam] = [w, h]
    out = {
        "waypoint_form": "{\"<skill>\": {arguments}} as the only waypoint of a motion decision",
        "available": ["navigate_to", "look_at", "grasp", "place", "open_articulated", "push_cart", "release", "retract"]
        + (["base_move"] if allow_base_move else []),
        "direct_pose_control": not strict,
        "image_sizes": sizes,
        "point_forms": ["{\"camera\": name, \"pixel\": [u, v]}", "{\"base\": [x, y, z]}"],
        "calls_this_episode": state.calls,
        "failed_calls_this_episode": state.failures,
        "last_result": state.last,
    }
    if max_calls:
        out["call_budget"] = max_calls
    return out
