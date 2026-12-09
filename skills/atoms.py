"""A 轨原子操作（2026-12-02 用户定：每个技能是一个原子操作，任务 = 原子操作的组合）。

  look_at        转腰看向一点
  reach          手移到目标点前方的接近位（沿接近方向退 standoff）；空手时张开
  approach       沿夹爪接近方向直线前进（缺省到 reach 的目标点）；最后接触是正常的
  close_gripper  合爪并保持；合空 = 失败
  open_gripper   松手
  move_hand      手沿给定方向直线移动（抬起 / 放低 / 退开 / 推 / 拉）；拿着的东西掉了 = 失败
  rotate_wrist   绕夹爪中心转手（倒）；拿着的东西掉了 = 失败
  pull_arc       握着把手沿门的圆弧拉开（转轴半径先验来自 reach 时的深度、边拉边按手的实际位置修正）
  shake          握着东西来回摇
  move_both_hands 两只手都握着同一件东西时一起直线移动
  retract        收手；拿着东西的手收到身前的搬运位
  push_base      握着推车时底盘和手一起走
（navigate_to 在导航模块里，单独一次决策。）

一次决策可以给一串原子操作（motion.waypoints，每个路点一个），按顺序执行，哪一步失败就停、返回第几步和原因。
规划跨步骤一致（报告 · 改进方案，参照 MoveIt Task Constructor 和 genie_sim 的分阶段原语，docs/genie_skill_reference.md）：
reach 和紧跟其后的同一只手的 approach / move_hand / rotate_wrist（中间可以夹开合爪）整串联合规划（skills/planner.py
plan_poses），整串解不通就一步都不执行；reach 单独给时按常见的后续动作（贴近 + 抬起）预留可行性。
参数全部来自模型（像素 / base_link 点 / 方向），不读真值。"""
from __future__ import annotations

import math
from typing import Any, Callable, Optional

import numpy as np

from .geometry import UP, axis_angle, end_pose_for_tcp, rotation_angle, surface_normal, unit
from .library import (ARMS, SkillFailure, is_holding, _approach_vec, _arm, _clean, _clip, _DepthCam, _holding_arm, _num,
                      _signed_angle, _wrap, check_arrival, compile_move, door_geometry, flip180, grasp_rotation,
                      grip_value, line_moves, public, resolve_point, rows_chunks, set_grip, tcp_now, snap_to_front)

ATOMS = ("look_at", "reach", "approach", "close_gripper", "open_gripper", "move_hand", "rotate_wrist", "pull_arc", "shake",
         "move_both_hands", "retract", "push_base", "insert", "both_arms", "set_gripper", "push_arc", "wipe", "give",
         "set_posture")
BOTH_ARMS_ATOMS = ("reach", "approach", "move_hand", "rotate_wrist", "close_gripper", "open_gripper", "insert",
                   "set_gripper")
FOLLOWERS = ("approach", "move_hand", "rotate_wrist")        # 可以和前面的 reach 联合规划
GRIP = ("close_gripper", "open_gripper")

ALLOWED_ARGS = {
    "look_at": {"point", "yaw_deg"},
    "reach": {"arm", "point", "approach", "fingers", "finger_yaw_deg", "standoff_m", "insert_m"},
    "approach": {"arm", "distance_m"},
    "close_gripper": {"arm"},
    "open_gripper": {"arm"},
    "move_hand": {"arm", "direction", "distance_m"},
    "rotate_wrist": {"arm", "angle_deg", "axis"},
    "pull_arc": {"arm", "direction", "target_deg"},
    "shake": {"arm", "angle_deg", "times", "axis"},
    "move_both_hands": {"direction", "distance_m"},
    "retract": {"arm"},
    "push_base": {"goal"},
    "insert": {"arm", "point", "direction", "pre_m", "depth_m"},
    "both_arms": {"left", "right"},
    "set_gripper": {"arm", "closure"},
    "push_arc": {"arm", "direction", "target_deg"},
    "wipe": {"arm", "size_m", "passes", "press_m"},
    "give": {"arm", "point", "timeout_s"},
    "set_posture": {"height", "height_delta_m", "lean_deg"},
}
DIRECTIONS = {"up": UP, "down": -UP, "forward": np.array([1.0, 0, 0]), "back": np.array([-1.0, 0, 0]),
              "left": np.array([0, 1.0, 0]), "right": np.array([0, -1.0, 0])}


# ====================================================================== 记忆（跨决策：reach 看到的门面 / 目标点）
def _memory(ctx) -> dict:
    m = getattr(ctx, "memory", None)
    if m is None:
        m = {}
        try:
            ctx.memory = m
        except AttributeError:
            pass
    return m


def _mem_arm(ctx, arm) -> Optional[dict]:
    """这只手上次 reach 记下的东西；底盘动过（> 5 cm / 3°）就作废（坐标是 base_link 的）。"""
    e = _memory(ctx).get(arm)
    if not e:
        return None
    p0, p1 = e.get("base_pose"), _pose(ctx)
    if p0 is not None and p1 is not None:
        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > 0.05 or abs(_wrap(p1[2] - p0[2])) > math.radians(3):
            return None
    return e


def _pose(ctx):
    try:
        return ctx.pose_world()
    except Exception:
        return None


def holding(ctx, obs, arm) -> bool:
    return is_holding(ctx, obs, arm)


# ====================================================================== 参数解析（决策时，用模型看到的那一帧）
def _dir_spec(spec, label):
    """方向：up/down/forward/back/left/right（base_link）、advance/retreat（沿 / 逆夹爪接近方向，执行时按当时的手）、[x, y, z]。"""
    if isinstance(spec, str):
        if spec in DIRECTIONS or spec in ("advance", "retreat"):
            return spec
        raise SkillFailure("invalid_args", f"{label} must be up, down, forward, back, left, right, advance, retreat or "
                                           "a base_link vector [x, y, z]")
    if isinstance(spec, (list, tuple)) and len(spec) == 3:
        v = np.array([_num(x, label) for x in spec])
        if np.linalg.norm(v) < 1e-6:
            raise SkillFailure("invalid_args", f"{label} vector is zero")
        return unit(v)
    raise SkillFailure("invalid_args", f"{label} must be a direction name or [x, y, z]")


def _dir_vec(spec, rot) -> np.ndarray:
    if isinstance(spec, str):
        if spec == "advance":
            return np.asarray(rot)[:, 2].copy()
        if spec == "retreat":
            return -np.asarray(rot)[:, 2]
        return DIRECTIONS[spec].copy()
    return np.asarray(spec, float)


def _axis_vec(spec, rot) -> np.ndarray:
    if spec in (None, "approach"):
        return np.asarray(rot)[:, 2].copy()
    if spec in ("forward", "left", "up"):
        return DIRECTIONS[spec].copy()
    return np.asarray(spec, float)


def _axis_spec(spec, label):
    if spec in (None, "approach", "forward", "left", "up"):
        return spec or "approach"
    if isinstance(spec, (list, tuple)) and len(spec) == 3:
        v = np.array([_num(x, label) for x in spec])
        if np.linalg.norm(v) < 1e-6:
            raise SkillFailure("invalid_args", f"{label} vector is zero")
        return unit(v)
    raise SkillFailure("invalid_args", f"{label} must be approach, forward, left, up or [x, y, z]")


def _range(v, lo, hi, name):
    if not lo <= v <= hi:
        raise SkillFailure("invalid_args", f"{name} must be within [{lo}, {hi}]")
    return v


def surface_at(ctx, obs, pt) -> Optional[dict]:
    """reach(approach="normal") 用：模型指的点所在的面。竖直面（门 / 抽屉面）再沿面往两侧找边（拉门时的转轴半径先验）。"""
    cam, depth = pt.get("_cam"), pt.get("_depth")
    if cam is None:
        cam, depth = ctx.camera(obs, "head"), ctx.depth(obs, "head")
    if cam is None or depth is None:
        return None
    P = pt["p"]
    pr = cam.project(P)
    if pr is None:
        return None
    ud, vd = pr[0] * depth.width / cam.width, pr[1] * depth.height / cam.height
    fit = surface_normal(_DepthCam(cam, depth), depth, ud, vd)
    n = fit[0] if fit is not None else None
    if n is not None and n[2] > 0.5:                              # 朝上的面（台面）
        return {"n": n, "kind": "horizontal", "edges": {}}
    left = door_geometry(ctx, obs, pt, "left")                     # 竖直面：俯视直线拟合 + 沿面找边
    right = door_geometry(ctx, obs, pt, "right")
    return {"n": left["n"], "kind": "vertical", "normal_source": left["normal_source"],
            "plane_offset_m": left["plane_offset_m"],
            "edges": {"left": (left["r"], left["radius_source"]), "right": (right["r"], right["radius_source"])}}


def _seq_arm(seq, ctx, obs, given):
    """没给 arm 时：这串里上一个用到的手 → 上次用的手 → 正拿着东西的手。"""
    if given is not None:
        return _arm(given)
    for _, r in reversed(_flat(seq)):
        a = r.get("arm")
        if a in ARMS:
            return a
    a = _memory(ctx).get("last_arm")
    if a in ARMS:
        return a
    a = _holding_arm(ctx, obs)
    if a:
        return a
    raise SkillFailure("invalid_args", "arm is required (\"left\" or \"right\")")


def _flat(seq):
    """这一串前面的原子操作，both_arms 里的子操作也展开：[(名字, 解析结果)]。"""
    out = []
    for it in seq:
        if it["name"] == "both_arms":
            out += [(nm, r) for nm, r in it["R"]["sub"].values()]
        else:
            out.append((it["name"], it["R"]))
    return out


def _rot_now(ctx, obs, arm, seq):
    """决策时这只手的夹爪姿态（这一串前面有 rotate_wrist 的话叠上去）。"""
    _, rot = tcp_now(ctx, obs, arm)
    for nm, r in _flat(seq):
        if nm == "rotate_wrist" and r["arm"] == arm:
            rot = axis_angle(_axis_vec(r["axis"], rot), r["angle"]) @ rot
    return rot


def _seq_holding(seq, ctx, obs, arm) -> bool:
    h = holding(ctx, obs, arm)
    for nm, R in _flat(seq):
        if nm == "close_gripper" and R["arm"] == arm:
            h = True
        elif nm == "open_gripper" and R["arm"] in (arm, "both"):
            h = False
    return h


def resolve_atom(ctx, obs, name: str, args: Any, seq: list) -> dict:
    if name not in ALLOWED_ARGS:
        raise SkillFailure("invalid_args", f"unknown skill {name!r}")
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise SkillFailure("invalid_args", f"{name} arguments must be an object")
    extra = set(args) - ALLOWED_ARGS[name]
    if extra:
        raise SkillFailure("invalid_args", f"{name} does not accept {sorted(extra)}; allowed: {sorted(ALLOWED_ARGS[name])}")
    cfg = ctx.cfg
    if name == "reach":
        pt = resolve_point(ctx, obs, args.get("point"), "point")
        P = pt["p"]
        # 没给 arm：正拿着东西的那只手（放东西）；都空着就按目标在哪一侧
        held = [a for a in ARMS if _seq_holding(seq, ctx, obs, a)]
        arm = _arm(args.get("arm"), held[0] if len(held) == 1 else ("left" if P[1] > 0 else "right"))
        ap = args.get("approach", "top")
        surf = None
        if ap == "normal":
            surf = surface_at(ctx, obs, pt)
            if surf is None:
                raise SkillFailure("no_depth", "approach \"normal\" needs depth around the point to estimate the surface")
            z = -np.asarray(surf["n"], float)
        else:
            z = _approach_vec(ap, P)
            if abs(z[2]) < 0.5:                                    # 水平接近（门把手、侧面）：也记下那个面，之后 pull_arc 要用
                try:
                    surf = surface_at(ctx, obs, pt)
                except Exception:
                    surf = None
        snap = None
        if surf is not None and surf.get("kind") == "vertical" and abs(float(z[2])) < 0.5:
            snap = snap_to_front(ctx, pt)                          # 把手等凸出物：抓点吸到它的正面（门面法线仍按原来的点拟合）
            if snap is not None:
                P = snap["p"]
        fingers = args.get("fingers", "horizontal")
        if fingers not in ("horizontal", "vertical"):
            raise SkillFailure("invalid_args", "fingers must be horizontal or vertical")
        holding_now = _seq_holding(seq, ctx, obs, arm)
        # 拿着东西、模型没指定接近方向和两指朝向：夹爪姿态沿用当前的（东西不被转歪，同 genie 放置时只调绕竖直轴的转角），
        # 竖直往下放；候选只绕竖直轴转（_reach_rotations）
        keep = holding_now and not ({"approach", "finger_yaw_deg", "fingers"} & set(args))
        if keep:
            z = -UP.copy()
            rot = np.asarray(_rot_now(ctx, obs, arm, seq), float)
        else:
            rot = grasp_rotation(z, P, _num(args.get("finger_yaw_deg", 0.0), "finger_yaw_deg"), fingers)
        standoff = _range(_num(args.get("standoff_m", cfg.pregrasp_m), "standoff_m"), 0.02, 0.40, "standoff_m")
        ins = _range(_num(args.get("insert_m", cfg.grasp_insert_m), "insert_m"), -0.30, 0.08, "insert_m")
        contact = P + z * ins
        return {"arm": arm, "p": P, "z": z, "rot": rot, "contact": contact, "pre": contact - z * standoff,
                "standoff": standoff, "insert": ins, "yaw_given": "finger_yaw_deg" in args, "surface": surf,
                "holding": holding_now, "keep_orientation": keep,
                "approach_name": "keep_orientation" if keep else (ap if isinstance(ap, str) else "vector"), "_point": pt,
                "front_snap_m": snap["moved_m"] if snap else 0.0}
    if name == "approach":
        arm = _seq_arm(seq, ctx, obs, args.get("arm"))
        if "distance_m" in args:
            d = _range(_num(args["distance_m"], "distance_m"), 0.0, 0.40, "distance_m")
        else:
            prev = next((r for nm, r in reversed(_flat(seq)) if nm == "reach" and r["arm"] == arm), None)
            mem = _mem_arm(ctx, arm) if prev is None else None
            src = prev or mem
            if src is None:
                raise SkillFailure("invalid_args", "approach needs distance_m (no reach with this arm before it)")
            d = float(src["standoff"])
        # 沿前面 reach 的接近方向走（保持姿态放置时接近方向和夹爪轴不一样）；没有 reach 就沿夹爪当时的接近轴
        prev = next((r for nm, r in reversed(_flat(seq)) if nm == "reach" and r["arm"] == arm), None)
        src = prev if prev is not None else _mem_arm(ctx, arm)
        dvec = None if src is None else np.asarray(src["z"], float)
        return {"arm": arm, "distance": d, "dir": dvec}
    if name in GRIP:
        a = args.get("arm")
        if name == "open_gripper" and a == "both":
            return {"arm": "both"}
        return {"arm": _seq_arm(seq, ctx, obs, a)}
    if name == "move_hand":
        arm = _seq_arm(seq, ctx, obs, args.get("arm"))
        d = _range(_num(args.get("distance_m", 0.10), "distance_m"), 0.005, 0.60, "distance_m")
        return {"arm": arm, "dir": _dir_spec(args.get("direction", "up"), "direction"), "distance": d,
                "holding": _seq_holding(seq, ctx, obs, arm)}
    if name == "rotate_wrist":
        arm = _seq_arm(seq, ctx, obs, args.get("arm"))
        ang = _range(_num(args.get("angle_deg"), "angle_deg"), -180.0, 180.0, "angle_deg")
        return {"arm": arm, "angle": math.radians(ang), "axis": _axis_spec(args.get("axis"), "axis"),
                "holding": _seq_holding(seq, ctx, obs, arm)}
    if name == "pull_arc":
        arm = _seq_arm(seq, ctx, obs, args.get("arm"))
        direction = args.get("direction")
        if direction not in ("left", "right", "up", "down"):
            raise SkillFailure("invalid_args", "direction must be left, right, up or down")
        tdeg = _range(_num(args.get("target_deg", 90.0), "target_deg"), 5.0, 120.0, "target_deg")
        return {"arm": arm, "direction": direction, "target_deg": tdeg}
    if name == "shake":
        arm = _seq_arm(seq, ctx, obs, args.get("arm"))
        ang = _range(_num(args.get("angle_deg", 20.0), "angle_deg"), 5.0, 45.0, "angle_deg")
        times = int(_range(_num(args.get("times", 4), "times"), 1, 8, "times"))
        return {"arm": arm, "angle": math.radians(ang), "times": times, "axis": _axis_spec(args.get("axis", "left"), "axis")}
    if name == "move_both_hands":
        d = _range(_num(args.get("distance_m", 0.10), "distance_m"), 0.005, 0.60, "distance_m")
        dr = _dir_spec(args.get("direction", "up"), "direction")
        if isinstance(dr, str) and dr in ("advance", "retreat"):
            raise SkillFailure("invalid_args", "move_both_hands direction must be a base_link direction")
        return {"dir": dr, "distance": d}
    if name == "look_at":
        if "yaw_deg" in args:
            yaw = math.radians(_num(args["yaw_deg"], "yaw_deg"))
        else:
            pt = resolve_point(ctx, obs, args.get("point"), "point")
            yaw = math.atan2(pt["p"][1], pt["p"][0])
        lo, hi = ctx.waist_limits()
        if not lo <= yaw <= hi:
            raise SkillFailure("out_of_range", f"look_at: waist yaw {math.degrees(yaw):.0f} deg is outside the joint range "
                               f"[{math.degrees(lo):.0f}, {math.degrees(hi):.0f}] deg")
        return {"waist_yaw": yaw}
    if name == "insert":
        # 拿着东西插进去：point = 插入口（孔 / 槽 / 杯口）上要对准的点，direction = 插入方向（缺省竖直向下）；
        # 夹爪姿态保持当前（对准要靠模型先摆好），先到 point 外 pre_m 处对准，再沿 direction 慢速插 depth_m（越过 point 的深度）
        pt = resolve_point(ctx, obs, args.get("point"), "point")
        P = pt["p"]
        arm = _seq_arm(seq, ctx, obs, args.get("arm"))
        if not _seq_holding(seq, ctx, obs, arm):
            raise SkillFailure("not_holding", f"insert needs an object held in the {arm} gripper")
        dr = _dir_spec(args.get("direction", "down"), "direction")
        if isinstance(dr, str) and dr in ("advance", "retreat"):
            axis = None
        else:
            axis = _dir_vec(dr, None)
        rot = np.asarray(_rot_now(ctx, obs, arm, seq), float)
        if axis is None:
            axis = rot[:, 2] if dr == "advance" else -rot[:, 2]
        axis = unit(axis)
        pre = _range(_num(args.get("pre_m", cfg.insert_pre_m), "pre_m"), 0.01, 0.20, "pre_m")
        depth = _range(_num(args.get("depth_m", cfg.insert_depth_m), "depth_m"), 0.0, 0.20, "depth_m")
        return {"arm": arm, "p": P, "z": axis, "rot": rot, "contact": P + axis * depth, "pre": P - axis * pre,
                "standoff": pre + depth, "insert": depth, "yaw_given": True, "no_rotation": True, "surface": None,
                "holding": True, "keep_orientation": False, "approach_name": "insert", "_point": pt}
    if name == "set_gripper":
        a = args.get("arm")
        arm = "both" if a == "both" else _seq_arm(seq, ctx, obs, a)
        c = _range(_num(args.get("closure"), "closure"), 0.0, 1.0, "closure")
        return {"arm": arm, "closure": c}
    if name == "push_arc":
        arm = _seq_arm(seq, ctx, obs, args.get("arm"))
        direction = args.get("direction")
        if direction not in ("left", "right", "up", "down"):
            raise SkillFailure("invalid_args", "direction must be left, right, up or down (the hinge side)")
        tdeg = _range(_num(args.get("target_deg", 60.0), "target_deg"), 5.0, 120.0, "target_deg")
        return {"arm": arm, "direction": direction, "target_deg": tdeg, "push": True}
    if name == "wipe":
        arm = _seq_arm(seq, ctx, obs, args.get("arm"))
        size = args.get("size_m", [0.20, 0.10])
        if not isinstance(size, (list, tuple)) or len(size) != 2:
            raise SkillFailure("invalid_args", "size_m must be [width, height] in metres")
        w_, h_ = (_range(_num(v, "size_m"), 0.02, 0.6, "size_m") for v in size)
        passes = int(_range(_num(args.get("passes", 3), "passes"), 1, 10, "passes"))
        press = _range(_num(args.get("press_m", 0.01), "press_m"), 0.0, 0.03, "press_m")
        return {"arm": arm, "size": (w_, h_), "passes": passes, "press": press}
    if name == "give":
        sub = resolve_atom(ctx, obs, "reach", {k: v for k, v in {"arm": args.get("arm"), "point": args.get("point"),
                                                               "standoff_m": 0.02}.items() if v is not None}, seq)
        if not sub["holding"]:
            raise SkillFailure("not_holding", f"give needs an object held in the {sub['arm']} gripper")
        sub["reach_only"] = True
        t = _range(_num(args.get("timeout_s", 20.0), "timeout_s"), 2.0, 60.0, "timeout_s")
        return {"arm": sub["arm"], "reach": sub, "timeout_s": t}
    if name == "set_posture":
        lean = math.radians(_range(_num(args.get("lean_deg", 0.0), "lean_deg"), -20.0, 45.0, "lean_deg"))
        if "height_delta_m" in args:
            dh = _range(_num(args["height_delta_m"], "height_delta_m"), -0.15, 0.30, "height_delta_m")
        else:
            lv = args.get("height", "normal")
            if lv not in ("low", "normal", "high"):
                raise SkillFailure("invalid_args", "height must be low, normal or high (or give height_delta_m)")
            dh = {"low": -0.12, "normal": 0.0, "high": 0.22}[lv]
        return {"height_delta": dh, "lean": lean}
    if name == "both_arms":
        sub = {}
        for side in ARMS:
            spec = args.get(side)
            if spec is None:
                continue
            if not isinstance(spec, dict) or len(spec) != 1:
                raise SkillFailure("invalid_args", f"both_arms.{side} must be one skill {{\"<skill>\": {{arguments}}}}")
            (nm, a), = spec.items()
            if nm not in BOTH_ARMS_ATOMS:
                raise SkillFailure("invalid_args", f"both_arms.{side}: {nm} is not allowed here; allowed: "
                                                   f"{', '.join(BOTH_ARMS_ATOMS)}")
            a = dict(a or {})
            if a.get("arm") not in (None, side):
                raise SkillFailure("invalid_args", f"both_arms.{side}.{nm}: arm must be {side} (or omitted)")
            a["arm"] = side
            try:
                sub[side] = (nm, resolve_atom(ctx, obs, nm, a, seq))
            except SkillFailure as f:
                raise SkillFailure(f.reason, f"both_arms.{side} ({nm}): {f.message}", **f.details)
        if not sub:
            raise SkillFailure("invalid_args", "both_arms needs left and / or right")
        return {"sub": sub}
    if name == "retract":
        a = args.get("arm", "both")
        if a not in ("left", "right", "both"):
            raise SkillFailure("invalid_args", "arm must be left, right or both")
        return {"arm": a}
    if name == "push_base":
        if "goal" not in args:
            raise SkillFailure("invalid_args", "push_base needs goal (a place name or [forward_m, left_m, yaw_rad])")
        try:
            gw, label = ctx.resolve_goal(args["goal"])
        except SkillFailure:
            raise
        except Exception as e:
            raise SkillFailure("invalid_args", f"push_base goal: {e}")
        return {"goal_world": gw, "goal_label": label}
    raise SkillFailure("invalid_args", name)


# ====================================================================== 联合规划
def _follower_poses(pre, rk, followers):
    """reach 之后各个跟随动作的终点 (夹爪中心, 姿态)。followers：[(kind, R)]。"""
    p, Rm, out = np.asarray(pre, float).copy(), np.asarray(rk, float).copy(), []
    for kind, R in followers:
        if kind == "approach":
            v = R.get("dir")
            p = p + (Rm[:, 2] if v is None else np.asarray(v, float)) * R["distance"]
        elif kind == "move_hand":
            p = p + _dir_vec(R["dir"], Rm) * R["distance"]
        elif kind == "rotate_wrist":
            Rm = axis_angle(_axis_vec(R["axis"], Rm), R["angle"]) @ Rm
        out.append((p.copy(), Rm.copy()))
    return out


def _reach_rotations(cfg, R, step_deg=None):
    """候选姿态 = 绕接近方向转（规则 2：只在模型给的点 / 方向附近展开，所有模型相同，写在技能说明里）。
    从上往下且模型没给两指朝向：0–165°、每 cand_yaw_step_deg 一个（平行夹爪转 180° 是同一个抓法）；
    其余（给了朝向、或侧向接近：两指横 / 竖是模型选的）：只在 ±cand_yaw_span_deg 内转，再加 180° 翻转。"""
    rot, z = R["rot"], R["z"]
    step = step_deg or cfg.cand_yaw_step_deg
    if R.get("no_rotation"):                                      # insert：姿态就是对准用的，不转
        return [(0.0, rot)]
    if R.get("keep_orientation"):                                 # 拿着东西放：只绕竖直轴转（东西不歪）
        span = cfg.carry_yaw_span_deg
        angs = [0.0] + [sg * k * step for k in range(1, int(span // step) + 1) for sg in (1, -1)]
        return [(a, axis_angle(UP, math.radians(a)) @ rot) for a in angs]
    if R["z"][2] < -0.7 and not R["yaw_given"]:
        angs = [k * step for k in range(int(round(180.0 / step)))]
        out = [(a, axis_angle(z, math.radians(a)) @ rot) for a in angs]
    else:
        span = cfg.cand_yaw_span_deg
        angs = [0.0] + [s * k * step for k in range(1, int(span // step) + 1) for s in (1, -1)]
        out = [(a, axis_angle(z, math.radians(a)) @ rot) for a in angs]
        out += [(a + 180.0, flip180(r)) for a, r in out]
    return out


def _offsets(cfg, z):
    """接近方向的垂直平面里 ±1、±2 cm 的偏移（规则 2）。"""
    e1 = np.cross(z, UP)
    e1 = unit(e1) if np.linalg.norm(e1) > 1e-3 else np.array([0.0, 1.0, 0.0])
    e2 = unit(np.cross(z, e1))
    out = []
    for d in cfg.cand_offsets_m:
        for e in (e1, -e1, e2, -e2):
            out.append(e * d)
    return out


# ---- reach 候选并行（12-06）：fork 出的子进程继承父进程里的规划器和闭包，只按序号跑候选；函数不用 pickle
_FORK_TASK: Optional[Callable] = None


def _run_forked(i):
    # 子进程里不写 Agent2Act 的请求追踪（逆解失败诊断 record_artifact）：写入器是父进程这个请求的，fork 后可能和父进程
    # 别的线程抢同一个文件；串行时这些诊断每次规划也有几百条，并行时省掉
    import signal
    # Agent2Act 的 CLI 把 SIGTERM 换成抛 KeyboardInterrupt，子进程继承了，Pool.terminate() 时每个子进程打一串栈（12-06）
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        from agent2act.adapters import telemetry
        telemetry._writer.set(None)
    except Exception:
        pass
    return _FORK_TASK(i)


def _plan_workers(cfg) -> int:
    import os
    v = os.environ.get("SKILL_PLAN_WORKERS")
    try:
        return int(v) if v not in (None, "") else int(getattr(cfg, "plan_workers", 1))
    except ValueError:
        return 1


def _parallel_attempts(tasks, run, workers, deadline):
    """tasks 里每个候选在 fork 子进程里跑 run(i)（返回 (结果或 None, 错误列表)），到 deadline（monotonic）为止。
    返回 [(结果, 错误) 或 None（没跑完）]，顺序同 tasks。子进程到点直接杀掉（Pool.terminate）。"""
    import multiprocessing as mp
    import time as _time
    global _FORK_TASK
    _FORK_TASK = run
    out = [None] * len(tasks)
    pool = mp.get_context("fork").Pool(min(workers, len(tasks)))
    try:
        rs = [pool.apply_async(_run_forked, (i,)) for i in range(len(tasks))]
        # 到点前跑完的都收（不按顺序等：前面一个没跑完时后面跑完的也要）
        while _time.monotonic() < deadline and not all(r.ready() for r in rs):
            _time.sleep(0.05)
        for i, r in enumerate(rs):
            if r.ready():
                try:
                    out[i] = r.get(timeout=0)
                except Exception as e:
                    out[i] = (None, [f"worker: {e}"[:120]])
    finally:
        pool.terminate()
        pool.join()
        _FORK_TASK = None
    return out


def plan_reach_group(ctx, obs, R, followers):
    """reach + 跟随动作整串联合规划。候选按顺序试：模型给的点 × 绕接近方向的转角（先严格、再放宽进入时的下探门限）→
    都不行才在点附近 ±1–2 cm 偏移（少几个转角、少一些初值）。返回 {"rot", "yaw", "offset", "entry", "via_rows",
    "follower_rows", "tier", "cost", "poses", "pre"}；都不行抛 ik_unreachable（不说该怎么改，规则 3）。"""
    from .planner import PlanError
    cfg, arm = ctx.cfg, R["arm"]
    pl = ctx.planner(obs, arm)
    if abs(float(R["z"][2])) < 0.5:
        # 水平接近（门把手、侧面）：肘部离躯干常不到 17 cm（这条约束是从上往下抓橘子时定的），放宽（12-01 K01 左手开门）
        pl.elbow_min_y = min(pl.elbow_min_y, cfg.door_elbow_min_y)
    home = ctx.q14(obs)
    cur_tcp, cur_rot = tcp_now(ctx, obs, arm)
    errs = []

    import time as _time
    t0 = _time.monotonic()
    anchor_ok = {}      # 转角 → 锚点逆解本身解得出的初值数（只记模型给的点本身、规划失败的转角）
    # cuRobo 避障进入（SKILL_CUROBO=1）：这一帧头部深度做障碍，模型给的点、预抓取点附近清空（要碰的东西本身不算障碍）；
    # 拿着东西时手边也清空（手里的东西不在机器人模型里，深度会把它当障碍）
    fp = getattr(ctx, "free_path", None)
    # 从上往下（有预抓取上方的进入点 via）：进入段只到 via，要抓的东西不清空、照样当障碍 —— 12-03 K02 三次抓空都是
    # 清空了橘子之后进入路径 / 手指扫过橘子把它推走 9–15 cm。侧向接近（门把手）预抓取点贴着表面，才清空模型给的点附近
    top_down = float(np.asarray(R["rot"])[2, 2]) < -0.7
    clear = ([] if top_down else [R.get("contact"), R.get("pre")]) + ([cur_tcp] if is_holding(ctx, obs, arm) else [])
    pl.free_path = fp(obs, arm, clear) if fp else None

    def attempt(off, yaw, rk, seeds):
        pre = np.asarray(R["pre"], float) + off
        fp = _follower_poses(pre, rk, followers)
        poses = [(pre, rk)] + fp
        via = None
        if rk[2, 2] < -0.7:                                        # 手指朝下：预抓取上方再留一段，进入时手从上面来
            via = pre + UP * cfg.via_above_m
            poses = [(via, rk)] + poses
        k0 = 1 if via is not None else 0
        anchor = k0
        for j, (kind, _) in enumerate(followers):
            if kind == "approach":
                anchor = k0 + 1 + j
                break
        lowest = min(p[2] for p, _ in poses)
        if rk[2, 2] < -0.7:                                        # 放宽档 从上往下：手不低于抓取点上方 6 cm
            relaxed = lowest + cfg.entry_floor_above_m
        else:                                                      # 放宽档 侧向（门把手）：进入时手会略低于把手，放到下方 6 cm
            relaxed = lowest - cfg.entry_floor_side_below_m
        try:
            plan = pl.plan_poses(poses, anchor, home, arm, cur_tcp, cur_rot,
                                 lift_to_z=(via if via is not None else pre)[2], n=seeds, floors=[None, relaxed])
        except PlanError as e:
            errs.append(f"yaw {yaw:.0f} off {np.linalg.norm(off) * 100:.0f}cm: {e}"[:120])
            if not np.any(off):
                anchor_ok[round(float(yaw), 3)] = int(getattr(pl, "last_anchor_ik_ok", -1))
            return None
        segs = plan["segments"]
        cu = getattr(pl.free_path, "stats", None)
        return {"curobo": dict(cu) if cu else None, "rot": rk, "yaw": yaw, "offset": off, "entry": plan["entry"], "entry_planner": plan.get("entry_planner", "own"),
                "via_rows": segs[0] if via is not None else [], "follower_rows": segs[k0:],
                "tier": ("strict", "relaxed")[plan["tier"]], "cost": plan["cost"], "poses": fp, "pre": pre}

    def over(limit):
        return _time.monotonic() - t0 > limit


    def best_of(found):
        return min(found, key=lambda p: (p["tier"] != "strict", p["cost"]))

    zero = np.zeros(3)
    # 0. 快速失败：整串里每个位置只看位置能不能到（姿态逆解有解的必要条件）。有一个离可达空间超过 reach_fast_fail_miss_m
    #    （> 偏移 2 cm + 容差），下面所有转角、初值、偏移都不可能解出来 → 不搜预算，直接判 ik_unreachable，失败信息和搜满时一样
    if getattr(pl, "tcp_pos", None) is not None and cfg.reach_fast_fail_miss_m > 0:
        from .planner import position_miss
        rk0 = _reach_rotations(cfg, R)[0][1]
        pre0 = np.asarray(R["pre"], float)
        chk = [pre0] + [np.asarray(p, float) for p, _ in _follower_poses(pre0, rk0, followers)]
        n_seq = len(chk)                   # 前 n_seq 个是整串可达性检查（_group_reachable）也要解的位姿；via 不在里面
        if rk0[2, 2] < -0.7:
            chk.append(pre0 + UP * cfg.via_above_m)
        for ci, P0 in enumerate(chk):
            miss = position_miss(pl.tcp_pos, home, arm, P0, pl.limits, n_arm=pl.n, rng=pl.rng)
            if miss > cfg.reach_fast_fail_miss_m:
                P = R["contact"]
                raise SkillFailure("ik_unreachable", f"reach: no collision-free configuration of the {arm} arm reaches "
                                   f"[{P[0]:.3f}, {P[1]:.3f}, {P[2]:.3f}] m (base_link) and then carries out the following "
                                   f"{' / '.join(k for k, _ in followers) or 'moves'}",
                                   tried=["0 candidate arm configurations (IK: the gripper centre cannot reach this point)"],
                                   planning_s=round(_time.monotonic() - t0, 1),
                                   _fast_fail=True, _position_miss_m=round(miss, 3), _miss_in_seq=ci < n_seq)   # 下划线开头：只进技能日志，不给模型
    workers = _plan_workers(cfg)
    # cuRobo 进入（GPU、带状态）不能在 fork 子进程里用 → 开 cuRobo 时串行
    if workers > 1 and pl.free_path is None:
        import random as _random

        def run_parallel(cands):
            """cands = [(偏移, 转角, 姿态, 初值数)]。每个候选的随机初值和串行时一样：父进程按顺序给每个候选存一份随机数
            状态，再按它要用的随机数个数往后推（plan_poses 每个初值对一只手的每个关节取一个随机数）。"""
            states = []
            for off, y, rk, n in cands:
                states.append(pl.rng.getstate())
                for _ in range(n * pl.n):
                    pl.rng.random()

            def run(i):
                off, y, rk, n = cands[i]
                pl.rng = _random.Random()
                pl.rng.setstate(states[i])
                del errs[:]
                anchor_ok.clear()
                p = attempt(off, y, rk, n)
                return p, list(errs), dict(anchor_ok)

            res = _parallel_attempts(cands, run, workers, t0 + cfg.plan_budget_s)
            for r in res:
                if r is not None:
                    errs.extend(r[1])
                    if len(r) > 2:
                        anchor_ok.update(r[2])
            if any(r is None for r in res):
                errs.append(f"planning budget {cfg.plan_budget_s:.0f} s used up")
            return [r[0] if r is not None else None for r in res]

        # 1. 模型给的点本身：所有转角一起解，取严格档优先、关节距离最小的（串行时不受时间截断的结果）
        rots = sorted(_reach_rotations(cfg, R), key=lambda yr: rotation_angle(cur_rot, yr[1]))
        found = [p for p in run_parallel([(zero, y, rk, cfg.plan_seeds) for y, rk in rots]) if p]
        if found:
            return best_of(found)
        # 2. 点附近 ±1–2 cm：按串行的顺序取第一个解得出的
        if not over(cfg.plan_budget_s):
            cands = [(off, y, rk, cfg.cand_offset_seeds) for off in _offsets(cfg, R["z"])
                     for y, rk in _reach_rotations(cfg, R, cfg.cand_offset_yaw_step_deg)]
            for p in run_parallel(cands) if cands else []:
                if p:
                    return p
        P = R["contact"]
        raise SkillFailure("ik_unreachable", f"reach: no collision-free configuration of the {arm} arm reaches "
                           f"[{P[0]:.3f}, {P[1]:.3f}, {P[2]:.3f}] m (base_link) and then carries out the following "
                           f"{' / '.join(k for k, _ in followers) or 'moves'}", tried=errs[:4],
                           planning_s=round(_time.monotonic() - t0, 1), _plan_workers=workers,
                           _anchor_ik_ok=_anchor_stats(cfg, R, anchor_ok))
    # 1. 模型给的点本身：转角按离当前夹爪姿态从近到远试；有了严格档的解、又超过 plan_good_enough_s 就不再试；总预算 plan_budget_s
    rots = sorted(_reach_rotations(cfg, R), key=lambda yr: rotation_angle(cur_rot, yr[1]))
    found = []
    for y, rk in rots:
        if over(cfg.plan_budget_s) or (any(p["tier"] == "strict" for p in found) and over(cfg.plan_good_enough_s)):
            break
        p = attempt(zero, y, rk, cfg.plan_seeds)
        if p:
            found.append(p)
    if found:
        return best_of(found)
    # 2. 点附近 ±1–2 cm（少几个转角、少一些初值），第一个解得出的就用
    for off in _offsets(cfg, R["z"]):
        for y, rk in _reach_rotations(cfg, R, cfg.cand_offset_yaw_step_deg):
            if over(cfg.plan_budget_s):
                errs.append(f"planning budget {cfg.plan_budget_s:.0f} s used up")
                break
            p = attempt(off, y, rk, cfg.cand_offset_seeds)
            if p:
                return p
        if over(cfg.plan_budget_s):
            break
    P = R["contact"]
    raise SkillFailure("ik_unreachable", f"reach: no collision-free configuration of the {arm} arm reaches "
                       f"[{P[0]:.3f}, {P[1]:.3f}, {P[2]:.3f}] m (base_link) and then carries out the following "
                       f"{' / '.join(k for k, _ in followers) or 'moves'}", tried=errs[:4],
                       planning_s=round(_time.monotonic() - t0, 1), _anchor_ik_ok=_anchor_stats(cfg, R, anchor_ok))


def _anchor_stats(cfg, R, anchor_ok):
    """每个候选转角（_reach_rotations 的顺序）锚点逆解解得出的初值数；有转角没算到（串行时预算截断）就记 None。"""
    return [anchor_ok.get(round(float(y), 3)) for y, _ in _reach_rotations(cfg, R)]


def _skip_group_check(f) -> bool:
    """规划失败后能不能不做整串可达性检查（_group_reachable，每次约 6–7 s）、直接判 ik_unreachable：
    - 所有候选转角在规划里都算过，且接触点（锚点）在每个转角下 1 个完整 + 60 个快速初值的逆解一个都解不出
      （_group_reachable 要求接触点在某个转角下用 11 个初值完整逆解解得出）；或
    - 位置快速失败（离可达空间超过 reach_fast_fail_miss_m）的那个位置在整串检查要解的位姿里（不是 via）。
    近似，不是逐位相同：12-09 两轮影子回放（SKILL_IK_FASTFAIL=shadow，8 个回合）55 次规划失败，预测“够不着”的 44 次
    整串检查全判够不着，4 次整串检查判“够得着”（退回直线移动）的都没被预测成够不着。"""
    if f.details.get("_fast_fail") and f.details.get("_miss_in_seq"):
        return True
    st = f.details.get("_anchor_ik_ok")
    return bool(st) and all(v == 0 for v in st)


def _group_reachable(ctx, obs, R, followers) -> bool:
    """不管约束，整串每个位姿是不是都有逆解（任一候选转角）。"""
    pl = ctx.planner(obs, R["arm"])
    home = ctx.q14(obs)
    s = pl.sl(R["arm"])
    seeds = [list(home)]
    for _ in range(10):
        q = list(home)
        q[s] = [pl.rng.uniform(lo + 0.05, hi - 0.05) for lo, hi in pl.limits[s]]
        seeds.append(q)
    rots = [rk for _, rk in _reach_rotations(ctx.cfg, R)]
    pre = np.asarray(R["pre"], float)

    def rot_ok(rk) -> bool:
        for p, r in [(pre, rk)] + _follower_poses(pre, rk, followers):
            pose = end_pose_for_tcp(p, r, ctx.cfg.tcp_offset[R["arm"]])
            if not any(_ik_ok(pl, pose, sd, R["arm"]) for sd in seeds):
                return False
        return True

    # 12-07：规划失败后的这一步（每个候选转角 × 整串位姿 × 11 个初值的完整逆解）在 n27 剖析里占技能服务 88% 的时间，
    # 一次 ik_unreachable 约 30 s。结果只是“有没有一个转角整串都有逆解”，各转角互不相关、逆解确定 → 按转角在 fork
    # 子进程里并行算（plan_workers，同 reach 候选并行），结果和串行一样；子进程没按时算完的转角回到本进程补算
    workers = _plan_workers(ctx.cfg)
    if workers > 1 and len(rots) > 1 and getattr(pl, "free_path", None) is None:
        import time as _time
        res = _parallel_attempts(rots, lambda i: (rot_ok(rots[i]), []), workers,
                                 _time.monotonic() + float(getattr(ctx.cfg, "plan_budget_s", 60.0)) * 5)
        if any(r is not None and r[0] for r in res):
            return True
        return any(rot_ok(rk) for rk, r in zip(rots, res) if r is None)
    return any(rot_ok(rk) for rk in rots)


def _ik_ok(pl, pose, seed, side) -> bool:
    try:
        pl.ik(pose, list(seed), side)
        return True
    except Exception:
        return False


def _virtual_followers(R):
    """reach 单独给时为常见后续预留可行性：贴近到目标点（+ 空手时抬起 10 cm）。"""
    out = [("approach", {"distance": R["standoff"]})]
    if not R["holding"]:
        out.append(("move_hand", {"dir": "up", "distance": 0.10}))
    return out


# ====================================================================== 原子操作（生成器：yield 动作块，return (结果, 观测)）
def _check_drop(ctx, obs, arm, was_holding, what):
    if was_holding and not holding(ctx, obs, arm):
        g = grip_value(ctx, obs, arm)
        raise SkillFailure("slipped", f"the object slipped out of the {arm} gripper during {what}", gripper=round(g, 3))


def atom_reach(ctx, R, job, obs):
    cfg, arm = ctx.cfg, R["arm"]
    grip = None if R["holding"] else cfg.gripper_open
    followers = job.followers_of(R)
    plan, fallback_reason, fallback_shadow = None, None, None
    if getattr(ctx, "planner", None) is not None:
        try:
            plan = plan_reach_group(ctx, obs, R, followers or _virtual_followers(R))
        except SkillFailure as f:
            # 联合规划找不到满足约束（肘部朝外、进入不下探）的整串：只有每个位姿本身都有逆解时，才退回逐段末端直线移动
            # （同旧版开门，12-01 K01 L1–L3 靠这条路成功），后面的动作各自从当时的姿态规划；结果里标出来。
            # 有位姿根本够不着 → 照样 ik_unreachable、一步都不执行
            import os as _os
            import time as _time
            # SKILL_IK_FASTFAIL：1（缺省，12-09）预测够不着就不做整串检查；shadow 两边都算、记进技能日志；0 原行为
            mode = _os.environ.get("SKILL_IK_FASTFAIL", "1")
            pred = f.reason == "ik_unreachable" and _skip_group_check(f)
            if mode == "1" and pred:
                f.details["_group_check"] = "skipped"
                raise
            t_g = _time.monotonic()
            ok = _group_reachable(ctx, obs, R, followers or _virtual_followers(R))
            if mode == "shadow":
                shadow = {"pred_unreachable": pred, "group_reachable": ok, "group_s": round(_time.monotonic() - t_g, 1)}
            else:
                shadow = None
            if not ok:
                if shadow:
                    f.details["_ff_shadow"] = shadow
                f.details["_group_s"] = round(_time.monotonic() - t_g, 1)
                raise
            fallback_reason = f.message
            fallback_shadow = shadow
    if plan is not None:
        rot, pre = plan["rot"], plan["pre"]
        for ch in rows_chunks(ctx, obs, arm, plan["entry"], cfg.joint_row_s, grip):
            obs = yield ch
        if plan["via_rows"]:
            for ch in rows_chunks(ctx, obs, arm, plan["via_rows"], cfg.cart_row_s):
                obs = yield ch
        if followers:
            job.plans[id(R)] = plan
        info = {"plan": {"tier": plan["tier"], "entry_max_dq": round(float(plan["cost"]), 2),
                         "jointly_planned": [k for k, _ in followers],
                         "candidate_offset_cm": round(float(np.linalg.norm(plan["offset"])) * 100, 1),
                         "candidate_rotation_deg": plan["yaw"], "entry_planner": plan.get("entry_planner", "own"),
                         **({"curobo": plan["curobo"]} if plan.get("curobo") else {})}}
    else:
        pre = np.asarray(R["pre"], float)
        if float(np.asarray(R["rot"])[2, 2]) < -0.7:
            # 从上往下的退路也先到预抓取点上方再竖直下来：直接直线过去会横着扫过要抓的东西（12-03 K02 L0 / L2 把橘子推走）
            via = pre + UP * cfg.via_above_m
            ch, rot = compile_move(ctx, obs, arm, via, R["rot"], grip=grip, what="reach")
            obs = yield ch
            ch, rot = compile_move(ctx, obs, arm, pre, rot, grip=grip, what="reach", allow_flip=False)
        else:
            ch, rot = compile_move(ctx, obs, arm, pre, R["rot"], grip=grip, what="reach")
        obs = yield ch
        info = {"plan": {"tier": "cartesian_fallback", "joint_plan_failure": fallback_reason}} \
            if fallback_reason else {}
        if fallback_shadow:
            info["_ff_shadow"] = fallback_shadow
    check_arrival(ctx, obs, arm, pre, rot, "reach", tol_m=cfg.track_tol_m * 1.5)
    R["rot_used"] = rot
    mem = _memory(ctx)
    adir = np.asarray(R["z"], float) if R.get("keep_orientation") else rot[:, 2].copy()
    mem[arm] = {"contact": np.asarray(pre) + adir * R["standoff"], "z": adir, "standoff": R["standoff"],
                "surface": R["surface"], "base_pose": _pose(ctx)}
    mem["last_arm"] = arm
    out = dict(info)
    if R["surface"] is not None:
        out["surface"] = {"kind": R["surface"]["kind"],
                          "normal_base": [round(float(v), 3) for v in R["surface"]["n"]]}
    return out, obs


def _planned_rows(job, R, ctx, obs):
    """这个跟随动作在前面 reach 的联合规划里的关节点列（以及计划终点）；没有就 None。"""
    pr = job.leader_of(R)
    if pr is None:
        return None, None
    plan = job.plans.get(id(pr))
    if plan is None:
        return None, None
    k = job.follower_index(R)
    if k is None or k >= len(plan["follower_rows"]):
        return None, None
    return plan["follower_rows"][k], plan["poses"][k]


def atom_approach(ctx, R, job, obs):
    cfg, arm = ctx.cfg, R["arm"]
    rows, goal = _planned_rows(job, R, ctx, obs)
    cur, rot = tcp_now(ctx, obs, arm)
    if rows is not None:
        target, rot_t = goal
        for ch in rows_chunks(ctx, obs, arm, rows, cfg.cart_row_s):
            obs = yield ch
    else:
        v = R.get("dir")
        target, rot_t = cur + (rot[:, 2] if v is None else np.asarray(v, float)) * R["distance"], rot
        obs = yield from line_moves(ctx, obs, arm, [target], rot, "approach")
    # 最后贴上物体 / 把手时指尖会碰到东西，停在差几厘米处是正常的（12-01 K02、K01）；抓没抓住由合爪判断
    e = check_arrival(ctx, obs, arm, target, rot_t, "approach", tol_m=cfg.contact_tol_m, tol_deg=cfg.track_tol_deg)
    return {"short_of_target_m": round(e, 3)}, obs


def atom_close(ctx, R, job, obs):
    cfg, arm = ctx.cfg, R["arm"]
    obs = yield set_grip(ctx, obs, arm, cfg.gripper_closed, hold_s=cfg.grasp_hold_s)
    g = grip_value(ctx, obs, arm)
    if cfg.is_empty(g):
        raise SkillFailure("closed_empty", f"the {arm} gripper closed completely: nothing between the fingers",
                           gripper=round(g, 3))
    return {"gripper": round(g, 3)}, obs


def atom_open(ctx, R, job, obs):
    obs = yield set_grip(ctx, obs, R["arm"], ctx.cfg.gripper_open)
    return {}, obs


def atom_move_hand(ctx, R, job, obs):
    cfg, arm = ctx.cfg, R["arm"]
    was = holding(ctx, obs, arm)
    rows, goal = _planned_rows(job, R, ctx, obs)
    cur, rot = tcp_now(ctx, obs, arm)
    v = _dir_vec(R["dir"], rot)
    if rows is not None:
        target, rot_t = goal
        for ch in rows_chunks(ctx, obs, arm, rows, cfg.lift_row_s if was else cfg.cart_row_s):
            obs = yield ch
    else:
        target, rot_t = cur + v * R["distance"], rot
        obs = yield from line_moves(ctx, obs, arm, [target], rot, "move_hand")
    _check_drop(ctx, obs, arm, was, "move_hand")
    # 往下放 / 往前推时碰到东西停住是正常的（放到台面上、按到按钮）：放宽到接触容差
    into = R["dir"] in ("down", "advance") or (not isinstance(R["dir"], str) and float(v[2]) < -0.5)
    e = check_arrival(ctx, obs, arm, target, rot_t, "move_hand",
                      tol_m=cfg.contact_tol_m if into else cfg.track_tol_m * 1.5, tol_deg=cfg.track_tol_deg)
    return {"short_of_target_m": round(e, 3)}, obs


def atom_rotate(ctx, R, job, obs):
    cfg, arm = ctx.cfg, R["arm"]
    was = holding(ctx, obs, arm)
    rows, goal = _planned_rows(job, R, ctx, obs)
    cur, rot = tcp_now(ctx, obs, arm)
    if rows is not None:
        target, rot_t = goal
        for ch in rows_chunks(ctx, obs, arm, rows, cfg.lift_row_s if was else cfg.cart_row_s):
            obs = yield ch
    else:
        target, rot_t = cur, axis_angle(_axis_vec(R["axis"], rot), R["angle"]) @ rot
        ch, rot_t = compile_move(ctx, obs, arm, target, rot_t, slow=True, allow_flip=False, what="rotate_wrist")
        obs = yield ch
    _check_drop(ctx, obs, arm, was, "rotate_wrist")
    check_arrival(ctx, obs, arm, target, rot_t, "rotate_wrist", tol_m=cfg.track_tol_m * 1.5)
    return {}, obs


def atom_shake(ctx, R, job, obs):
    cfg, arm = ctx.cfg, R["arm"]
    if not holding(ctx, obs, arm):
        raise SkillFailure("not_holding", f"the {arm} gripper is not holding anything to shake")
    cur, rot0 = tcp_now(ctx, obs, arm)
    ax = _axis_vec(R["axis"], rot0)
    for k in range(R["times"]):
        for s in (1.0, -1.0):
            rk = axis_angle(ax, s * R["angle"]) @ rot0
            ch, _ = compile_move(ctx, obs, arm, cur, rk, allow_flip=False, what="shake")
            obs = yield ch
            _check_drop(ctx, obs, arm, True, "shake")
    ch, _ = compile_move(ctx, obs, arm, cur, rot0, allow_flip=False, what="shake")
    obs = yield ch
    _check_drop(ctx, obs, arm, True, "shake")
    return {"cycles": R["times"]}, obs


def atom_move_both(ctx, R, job, obs):
    cfg = ctx.cfg
    for a in ARMS:
        if not holding(ctx, obs, a):
            raise SkillFailure("not_holding", f"move_both_hands needs both grippers holding (the {a} one is not)")
    starts = {a: tcp_now(ctx, obs, a) for a in ARMS}
    v = _dir_vec(R["dir"], None)
    n = max(1, math.ceil(R["distance"] / cfg.seg_m))
    dur = max(cfg.min_move_s, R["distance"] / cfg.slow_speed_m_s)
    grips = list(ctx.issued_grippers(obs))
    wps = []
    for k in range(1, n + 1):
        f = k / n
        wp = {"grippers": grips, "duration_s": round(dur / n, 3)}
        for a in ARMS:
            p, r = starts[a]
            wp[f"{a}_pose"] = end_pose_for_tcp(p + v * R["distance"] * f, r, cfg.tcp_offset[a])
        wps.append(wp)
    obs = yield ctx.compile(obs, wps)
    for a in ARMS:
        _check_drop(ctx, obs, a, True, "move_both_hands")
        p, r = starts[a]
        check_arrival(ctx, obs, a, p + v * R["distance"], r, "move_both_hands", tol_m=cfg.track_tol_m * 1.5)
    return {}, obs


def atom_pull_arc(ctx, R, job, obs):
    """握着把手沿圆弧拉：门面法向 = reach 时深度估的（没有就按夹爪接近方向的反方向），转轴在“拉开方向”那一侧的门边附近
    （先验 = reach 时沿门面找到的门边，找不到用 door_radius_prior_m），每步按手实际走到哪修正半径。到目标角度停（不松手）。"""
    cfg, arm = ctx.cfg, R["arm"]
    push = bool(R.get("push"))
    what = "push_arc" if push else "pull_arc"
    if not push and not holding(ctx, obs, arm):
        raise SkillFailure("not_holding", f"pull_arc needs the handle grasped first (the {arm} gripper is not holding)")
    T0, rot0 = tcp_now(ctx, obs, arm)
    mem = _mem_arm(ctx, arm)
    surf = (mem or {}).get("surface")
    n = None
    if surf is not None and surf.get("kind") == "vertical":
        n = np.asarray(surf["n"], float)
        e = float((T0 - np.asarray(mem["contact"])) @ n) + float(surf.get("plane_offset_m", 0.0))
        r, rsrc = surf["edges"].get(R["direction"], (cfg.door_radius_prior_m, "prior")) \
            if R["direction"] in ("left", "right") else (cfg.door_radius_prior_m, "prior")
    if n is None:
        n = -rot0[:, 2]
        e, r, rsrc = 0.0, cfg.door_radius_prior_m, "prior"
    if R["direction"] in ("left", "right"):
        n = np.array([n[0], n[1], 0.0])
        n = unit(n) if np.linalg.norm(n) > 0.3 else unit(-np.array([T0[0], T0[1], 0.0]))
        d = unit(np.cross(n, UP))
        if R["direction"] == "right":
            d = -d
    else:
        d = unit(UP - (UP @ n) * n)
        if R["direction"] == "down":
            d = -d
    a = unit(np.cross(d, n))
    e = e if 0.0 <= e <= 0.12 else 0.03
    A = T0 - n * e                                                 # 夹爪中心在门面上的投影
    target = math.radians(R["target_deg"])

    def hinge(rr):
        return A + d * rr

    v0 = T0 - hinge(r)
    s = 1.0 if (axis_angle(a, 0.05) @ v0 - v0) @ n > 0 else -1.0
    if push:                                                       # 推（关门 / 推开）：手往离开机器人的方向沿圆弧走
        s = -s
    theta_act, best, stall, hist = 0.0, 0.0, 0, []
    ik_fails, skipped = 0, 0
    for it in range(cfg.door_max_iters):
        H = hinge(r)
        th_cmd = min(target + math.radians(5), theta_act + math.radians(cfg.door_step_deg) * (1 + ik_fails))
        Rm = axis_angle(a, s * th_cmd)
        goal = H + Rm @ (T0 - H)
        rot = Rm @ rot0
        try:
            ch, _ = compile_move(ctx, obs, arm, goal, rot, slow=True, allow_flip=False, what="pull along the arc")
        except SkillFailure as ex:
            # 圆弧上个别点解不出就跳过、往后再试（同 genie FollowTrajectory 的 max_consecutive_failures），连续几次才停
            ik_fails += 1
            skipped += 1
            if ik_fails >= cfg.arc_max_consecutive_failures:
                raise SkillFailure("ik_unreachable", f"{what}: the {arm} arm cannot follow the arc beyond about "
                                   f"{math.degrees(theta_act):.0f} deg from here", angle_deg=round(math.degrees(theta_act), 1),
                                   detail=ex.message, trace=hist)
            continue                                               # 下一步的指令角再往前一步（跳过这个点）
        ik_fails = 0
        obs = yield ch
        p, _ = tcp_now(ctx, obs, arm)
        g = grip_value(ctx, obs, arm)
        pp = p - A
        pp = pp - (pp @ a) * a
        den = 2 * float(pp @ d)
        if den > 0.02:                                            # |p − H(r)| = |T0 − H(r)| → r
            r_new = (float(pp @ pp) - e * e) / den
            lo, hi = cfg.door_radius_range_m
            if lo <= r_new <= hi:
                r = 0.5 * r + 0.5 * r_new
        H = hinge(r)
        theta_act = s * _signed_angle(T0 - H, p - H, a)
        hist.append({"cmd_deg": round(math.degrees(th_cmd), 1), "est_deg": round(math.degrees(theta_act), 1),
                     "r": round(r, 3), "grip": round(g, 3)})
        if not push and ctx.cfg.is_empty(g):
            raise SkillFailure("slipped", f"the handle slipped out of the {arm} gripper while pulling "
                               f"(after about {math.degrees(max(theta_act, 0)):.0f} deg of hand travel)", trace=hist)
        err = float(np.linalg.norm(p - goal))
        if err > 2 * cfg.track_tol_m:
            raise SkillFailure("blocked", "the handle does not move along that arc (it resists the pull)"
                               if theta_act < math.radians(6) else
                               f"the pull was blocked after about {math.degrees(theta_act):.0f} deg of hand travel",
                               error_m=round(err, 3), trace=hist)
        stall = stall + 1 if theta_act - best < math.radians(1.5) else 0
        best = max(best, theta_act)
        if stall >= cfg.door_stall_iters:
            raise SkillFailure("no_progress", "the pull stopped making progress", trace=hist)
        if theta_act >= target - math.radians(3):
            break
    # 不报门的角度（技能不判成功），只报手走了多少步、半径先验来源
    return {"pull_steps": len(hist), "skipped_arc_points": skipped, "radius_prior_source": rsrc, "trace": hist}, obs


def atom_retract(ctx, R, job, obs):
    """空手的臂关节插值回安全姿态（另一只手拿着东西时收到导航姿态，两臂都在底盘投影里）；拿着东西的臂保持夹爪姿态、
    先竖直抬、再收到身前的搬运位（导航不会因为东西伸出去而拒绝）。"""
    cfg = ctx.cfg
    arms = list(ARMS) if R["arm"] == "both" else [R["arm"]]
    held = [a for a in arms if holding(ctx, obs, a)]
    free = [a for a in arms if a not in held]
    for a in held:
        cur, rot = tcp_now(ctx, obs, a)
        carry = np.asarray(cfg.carry_tcp[a], float)
        pts = ([np.array([cur[0], cur[1], carry[2]])] if cur[2] < carry[2] - 0.02 else []) + [carry]
        obs = yield from line_moves(ctx, obs, a, pts, rot, "carry pose")
        _check_drop(ctx, obs, a, True, "retract")
    for a in free:                                                 # 空手的先竖直抬 5 cm，免得关节插值回收时扫到台面 / 柜子
        cur, rot = tcp_now(ctx, obs, a)
        try:
            ch, _ = compile_move(ctx, obs, a, cur + UP * cfg.retract_lift_m, rot, allow_flip=False, what="retract lift")
            obs = yield ch
        except SkillFailure:
            pass
    carrying = any(holding(ctx, obs, a) for a in ARMS)
    goal = cfg.carry_free_arm_joints if carrying else cfg.retract_joints
    if free:
        obs = yield ctx.joint_chunk(obs, {a: goal[a] for a in free}, cfg.retract_s)
        q14 = getattr(ctx, "q14", None)
        if q14 is not None:                                        # 到没到（12-02 K02 L0：左臂回收时顶在微波炉上没收回来）
            q = q14(obs)
            n = len(cfg.retract_joints["left"])
            for a in free:
                qa = q[:n] if a == "left" else q[n:2 * n]
                err = max(abs(x - y) for x, y in zip(qa, goal[a]))
                if err > cfg.retract_tol_rad:
                    raise SkillFailure("blocked", f"retract: the {a} arm stopped {math.degrees(err):.0f} deg (joint) short "
                                       "of its retracted pose", joint_error_rad=round(err, 3))
    return ({"carry": held} if held else {}), obs


def atom_look_at(ctx, R, job, obs):
    try:
        ch = ctx.compile(obs, [{"waist_yaw": R["waist_yaw"]}])
    except SkillFailure as e:
        raise SkillFailure("out_of_range", f"look_at: {e.message}")
    obs = yield ch
    return {"waist_yaw_rad": round(R["waist_yaw"], 3)}, obs


def atom_push_base(ctx, R, job, obs):
    """握着车把时底盘和手一起走到目标（先转向、再直走、最后转到终点朝向；每段按定位闭环）。"""
    cfg = ctx.cfg
    goal = R["goal_world"]
    held = [a for a in ARMS if holding(ctx, obs, a)]
    if not held:
        raise SkillFailure("not_holding", "push_base needs the cart handle grasped first (no gripper is holding anything)")
    stall = 0
    for it in range(cfg.cart_max_iters):
        pose = ctx.pose_world()
        if pose is None:
            raise SkillFailure("no_localization", "base pose unavailable")
        x, y, yaw = pose
        dx, dy = goal[0] - x, goal[1] - y
        dist = math.hypot(dx, dy)
        fyaw = goal[2] if goal[2] is not None else yaw
        if dist < cfg.cart_tol_m and abs(_wrap(fyaw - yaw)) < math.radians(cfg.cart_tol_deg):
            return {"iterations": it, "remaining_m": round(dist, 3)}, obs
        heading = math.atan2(dy, dx)
        if dist >= cfg.cart_tol_m and abs(_wrap(heading - yaw)) > math.radians(cfg.cart_tol_deg):
            delta = [0.0, 0.0, _clip(_wrap(heading - yaw), math.radians(cfg.cart_step_deg))]
        elif dist >= cfg.cart_tol_m:
            step = min(dist, cfg.cart_step_m)
            delta = [step * math.cos(heading - yaw), step * math.sin(heading - yaw), 0.0]
        else:
            delta = [0.0, 0.0, _clip(_wrap(fyaw - yaw), math.radians(cfg.cart_step_deg))]
        dur = max(cfg.min_move_s, math.hypot(delta[0], delta[1]) / cfg.cart_speed_m_s + abs(delta[2]) / 0.4)
        obs = yield ctx.base_chunk(obs, delta, dur)
        after = ctx.pose_world()
        moved = math.hypot(after[0] - x, after[1] - y) + 0.3 * abs(_wrap(after[2] - yaw))
        want = math.hypot(delta[0], delta[1]) + 0.3 * abs(delta[2])
        stall = stall + 1 if moved < 0.3 * want else 0
        if stall >= 2:
            raise SkillFailure("blocked", "the cart (or the base) is blocked: the base did not move as commanded",
                               remaining_m=round(math.hypot(goal[0] - after[0], goal[1] - after[1]), 3))
        for a in held:
            if not holding(ctx, obs, a):
                raise SkillFailure("slipped", f"the {a} gripper lost the cart handle")
    raise SkillFailure("no_progress", "push_base did not reach the goal within its step budget")


def atom_insert(ctx, R, job, obs):
    """插入：到插入口外 pre_m 处对准（保持当前姿态），沿插入方向慢速直线插到 depth_m。插不到位 = blocked（报插进了多深），
    东西掉了 = slipped；插完不松手。"""
    cfg, arm = ctx.cfg, R["arm"]
    if not holding(ctx, obs, arm):
        raise SkillFailure("not_holding", f"insert needs an object held in the {arm} gripper")
    axis = np.asarray(R["z"], float)
    follow = [("approach", {"distance": R["standoff"], "dir": axis})]
    if getattr(ctx, "planner", None) is not None:
        plan = plan_reach_group(ctx, obs, R, follow)
        rot = plan["rot"]
        for ch in rows_chunks(ctx, obs, arm, plan["entry"], cfg.joint_row_s):
            obs = yield ch
        if plan["via_rows"]:
            for ch in rows_chunks(ctx, obs, arm, plan["via_rows"], cfg.cart_row_s):
                obs = yield ch
        check_arrival(ctx, obs, arm, plan["pre"], rot, "insert: align", tol_m=cfg.track_tol_m * 1.5)
        for ch in rows_chunks(ctx, obs, arm, plan["follower_rows"][0], cfg.insert_row_s):
            obs = yield ch
        target = plan["poses"][0][0]
    else:
        rot = R["rot"]
        ch, rot = compile_move(ctx, obs, arm, R["pre"], rot, allow_flip=False, what="insert: align")
        obs = yield ch
        check_arrival(ctx, obs, arm, R["pre"], rot, "insert: align", tol_m=cfg.track_tol_m * 1.5)
        target = np.asarray(R["contact"], float)
        obs = yield from line_moves(ctx, obs, arm, [target], rot, "insert")
    _check_drop(ctx, obs, arm, True, "insert")
    cur, _ = tcp_now(ctx, obs, arm)
    inserted = float((cur - np.asarray(R["p"], float)) @ axis)          # 越过插入口的深度（负 = 还没到口）
    short = float((target - cur) @ axis)
    if short > cfg.insert_tol_m:
        raise SkillFailure("blocked", f"insert: the held object stopped {short * 100:.1f} cm short of the commanded depth "
                           f"({inserted * 100:.1f} cm past the insertion point)", inserted_m=round(inserted, 3),
                           short_m=round(short, 3))
    return {"inserted_m": round(inserted, 3)}, obs


def atom_both_arms(ctx, R, job, obs):
    """两只手同时各做一个原子操作：各自生成动作块，按步合成一块下发（两手各取自己那一块的手臂和夹爪，短的保持最后一点）；
    一边先做完另一边接着做。哪一边失败整步就失败（报是哪只手）。"""
    gens = {side: GENERATORS[nm](ctx, r, job, obs) for side, (nm, r) in R["sub"].items()}
    results, pending, started = {}, {}, set()
    send = {}
    while True:
        for side, g in list(gens.items()):
            if side in pending:
                continue
            try:
                ch = g.send(send[side]) if side in started else next(g)
                started.add(side)
            except StopIteration as stop:
                res, _ = stop.value if stop.value else ({}, None)
                results[side] = {"skill": R["sub"][side][0], "result": "executed", **_clean(res or {})}
                del gens[side]
                continue
            except SkillFailure as f:
                raise SkillFailure(f.reason, f"{side} arm ({R['sub'][side][0]}): {f.message}", arm=side, **f.details)
            pending[side] = ch
        if not pending:
            break
        if len(pending) == 2:
            merged = ctx.merge_arm_chunks(pending["left"], pending["right"])
        else:
            merged = next(iter(pending.values()))
        obs = yield merged
        for side in pending:
            send[side] = obs
        pending = {}
    return {"arms": results}, obs


def atom_set_gripper(ctx, R, job, obs):
    """夹爪开到指定程度：closure 0 = 全开，1 = 全合（夹工具 / 软东西时只合一部分）。不判成败，报实测开合。"""
    cfg = ctx.cfg
    v = cfg.gripper_open + R["closure"] * (cfg.gripper_closed - cfg.gripper_open)
    obs = yield set_grip(ctx, obs, R["arm"], v)
    arms = list(ARMS) if R["arm"] == "both" else [R["arm"]]
    meas = {a: round((grip_value(ctx, obs, a) - cfg.gripper_open) / (cfg.gripper_closed - cfg.gripper_open), 3)
            for a in arms}
    return {"closure_measured": meas}, obs


def atom_wipe(ctx, R, job, obs):
    """在手当前所在的面上来回擦：以当前夹爪中心为区域中心，size_m = [宽, 高]，passes 道来回，每道往面里压 press_m。
    面的法向取这只手上次 reach 看到的面（没有就当水平台面）。拿着的工具掉了 = slipped；推不动 = blocked。"""
    cfg, arm = ctx.cfg, R["arm"]
    was = holding(ctx, obs, arm)
    c0, rot = tcp_now(ctx, obs, arm)
    surf = (_mem_arm(ctx, arm) or {}).get("surface")
    n = np.asarray(surf["n"], float) if surf is not None else UP.copy()      # 指向机器人 / 朝上
    side = np.array([0.0, 1.0, 0.0])
    e1 = side - (side @ n) * n
    e1 = unit(e1) if np.linalg.norm(e1) > 1e-3 else unit(np.cross(n, [1.0, 0, 0]))
    e2 = unit(np.cross(n, e1))
    w_, h_ = R["size"]
    rows = [(-h_ / 2 + h_ * k / max(1, R["passes"] - 1)) if R["passes"] > 1 else 0.0 for k in range(R["passes"])]
    press = -n * R["press"]
    strokes = 0
    for k, off in enumerate(rows):
        a = c0 + e2 * off - e1 * (w_ / 2) * (1 if k % 2 == 0 else -1) + press
        b = c0 + e2 * off + e1 * (w_ / 2) * (1 if k % 2 == 0 else -1) + press
        obs = yield from line_moves(ctx, obs, arm, [a, b], rot, "wipe")
        _check_drop(ctx, obs, arm, was, "wipe")
        cur, _ = tcp_now(ctx, obs, arm)
        if float(np.linalg.norm(cur - b)) > cfg.contact_tol_m:
            raise SkillFailure("blocked", f"wipe: stroke {k + 1} stopped {np.linalg.norm(cur - b) * 100:.1f} cm short",
                               strokes_done=strokes)
        strokes += 1
    obs = yield from line_moves(ctx, obs, arm, [c0], rot, "wipe")             # 回到起点（离开压下的深度）
    return {"strokes_done": strokes}, obs


def atom_give(ctx, R, job, obs):
    """递给人：拿着东西伸到 point（保持姿态），然后等对方抓住：手被拉离指令位置超过 give_pull_m，或夹爪开合明显变了，
    就松手、往回退；等到 timeout_s 没人接 = not_taken（东西还在手里）。"""
    cfg, arm = ctx.cfg, R["arm"]
    res, obs = yield from atom_reach(ctx, R["reach"], job, obs)
    target, rot = tcp_now(ctx, obs, arm)
    g0 = grip_value(ctx, obs, arm)
    waited, taken = 0.0, None
    while waited < R["timeout_s"]:
        obs = yield set_grip(ctx, obs, arm, ctx.issued_grippers(obs)[ARMS.index(arm)], ramp_s=0.05,
                             hold_s=cfg.give_poll_s)
        waited += cfg.give_poll_s
        cur, _ = tcp_now(ctx, obs, arm)
        pulled = float(np.linalg.norm(cur - target))
        dg = abs(grip_value(ctx, obs, arm) - g0)
        if pulled > cfg.give_pull_m or dg > cfg.give_grip_change or not holding(ctx, obs, arm):
            taken = {"pulled_m": round(pulled, 3), "grip_change": round(dg, 3)}
            break
    if taken is None:
        raise SkillFailure("not_taken", f"give: nobody took the object within {R['timeout_s']:.0f} s (still holding it)",
                           waited_s=round(waited, 1))
    obs = yield set_grip(ctx, obs, arm, cfg.gripper_open)
    back, rot2 = tcp_now(ctx, obs, arm)
    try:
        obs = yield from line_moves(ctx, obs, arm, [back - rot2[:, 2] * cfg.retreat_m], rot2, "give: back off")
    except SkillFailure:
        pass
    return {"handed_over": True, "waited_s": round(waited, 1), **taken}, obs


def atom_set_posture(ctx, R, job, obs):
    """身体高度 / 前倾（G2：body 关节 1–3 绕 y 轴，像踝 / 膝 / 髋）：关节 1 = −a、2 = 2a、3 = −a + 前倾，腰高约
    0.144 + 0.74·cos a（缺省 a = 0.85 约 0.63 m，最低约 0.51 m，站直约 0.88 m）；关节 4、5（侧倾、转腰）不变。"""
    cfg = ctx.cfg
    body = list(ctx.body_now(obs))
    a0 = cfg.posture_normal_a
    h = cfg.posture_hip_base_m + cfg.posture_leg_m * math.cos(a0) + R["height_delta"]
    c = (h - cfg.posture_hip_base_m) / cfg.posture_leg_m
    if not -1.0 <= c <= 1.0:
        raise SkillFailure("out_of_range", "set_posture: that height is outside the body's range")
    a = math.acos(c)
    lim = ctx.body_limits()
    target = [-a, 2 * a, -a + R["lean"]] + body[3:5]
    for j, (v, (lo, hi)) in enumerate(zip(target[:3], lim[:3])):
        if not lo - 1e-6 <= v <= hi + 1e-6:
            raise SkillFailure("out_of_range", f"set_posture: body joint {j + 1} would be {v:.2f} rad, outside "
                               f"[{lo:.2f}, {hi:.2f}] (too low / too high / leaning too far)")
    dq = max(abs(x - y) for x, y in zip(target, body))
    obs = yield ctx.body_chunk(obs, target, max(cfg.min_move_s, dq / cfg.posture_speed_rad_s))
    now = list(getattr(ctx, "body_measured", ctx.body_now)(obs))
    err = max(abs(x - y) for x, y in zip(now[:3], target[:3]))
    if err > cfg.posture_tol_rad:
        raise SkillFailure("blocked", f"set_posture: the body stopped {math.degrees(err):.0f} deg (joint) short of the "
                           "commanded posture", joint_error_rad=round(err, 3))
    return {"hip_height_m": round(cfg.posture_hip_base_m + cfg.posture_leg_m * math.cos(a), 3),
            "lean_deg": round(math.degrees(R["lean"]), 1)}, obs


GENERATORS: dict[str, Callable] = {
    "look_at": atom_look_at, "reach": atom_reach, "approach": atom_approach, "close_gripper": atom_close,
    "open_gripper": atom_open, "move_hand": atom_move_hand, "rotate_wrist": atom_rotate, "pull_arc": atom_pull_arc,
    "shake": atom_shake, "move_both_hands": atom_move_both, "retract": atom_retract, "push_base": atom_push_base,
    "insert": atom_insert, "both_arms": atom_both_arms, "set_gripper": atom_set_gripper, "push_arc": atom_pull_arc,
    "wipe": atom_wipe, "give": atom_give, "set_posture": atom_set_posture,
}


def _pub(R: dict) -> dict:
    """解析结果里能写日志的部分（数组转列表，去掉相机 / 深度对象）。"""
    def conv(v):
        if isinstance(v, np.ndarray):
            return v.round(4).tolist()
        if isinstance(v, (np.floating, float)):
            return round(float(v), 4)
        if isinstance(v, dict):
            return {k: conv(x) for k, x in v.items() if not str(k).startswith("_")}
        if isinstance(v, (list, tuple)):
            return [conv(x) for x in v]
        return v
    if "sub" in R:
        return {side: {nm: _pub(r)} for side, (nm, r) in R["sub"].items()}
    out = public({k: v for k, v in R.items() if k != "surface"})
    if R.get("surface") is not None:
        out["surface"] = conv(R["surface"])
    return conv(out)


# ====================================================================== 一次决策 = 一串原子操作
class SequenceJob:
    """一次决策里的一串原子操作：决策时全部解析（用模型看到的那一帧），按顺序执行，哪一步失败就停。
    接口同原来的 SkillJob（next_chunk / fail_now / result / done / chunks），给启动器用。"""

    def __init__(self, ctx, obs, steps: list, gt_used: Optional[list] = None):
        """steps：[(名字, 参数), …]。解析失败抛 SkillFailure（第几步）。"""
        self.ctx, self.gt_used = ctx, gt_used or []
        self.items = []
        for k, (name, args) in enumerate(steps):
            try:
                R = resolve_atom(ctx, obs, name, args, self.items)
            except SkillFailure as f:
                raise SkillFailure(f.reason, f"step {k + 1} ({name}): {f.message}" if len(steps) > 1 else f.message,
                                   failed_step=k + 1, **f.details)
            self.items.append({"name": name, "args": args, "R": R})
        self.name = "+".join(it["name"] for it in self.items)
        self.args = [{it["name"]: it["args"]} for it in self.items]
        self.resolved = [{it["name"]: _pub(it["R"])} for it in self.items]
        self.plans: dict = {}
        self.steps: list = []
        self.gen = self._run()
        self.started = False
        self.done = False
        self.result: Optional[dict] = None
        self.chunks = 0

    # 联合规划的分组：reach 之后同一只手的 approach / move_hand / rotate_wrist（中间可以夹这只手的开合爪）
    def followers_of(self, R) -> list:
        k = next((i for i, it in enumerate(self.items) if it["R"] is R), None)
        if k is None:                                              # both_arms 里的子操作：单独规划（按常见后续预留）
            return []
        out = []
        for it in self.items[k + 1:]:
            nm, r = it["name"], it["R"]
            if nm in GRIP and r.get("arm") in (R["arm"], "both"):
                continue
            if nm in FOLLOWERS and r.get("arm") == R["arm"]:
                out.append((nm, r))
                continue
            break
        return out

    def leader_of(self, R):
        k = next((i for i, it in enumerate(self.items) if it["R"] is R), None)
        if k is None:
            return None
        for it in reversed(self.items[:k]):
            nm, r = it["name"], it["R"]
            if nm in GRIP and r.get("arm") in (R["arm"], "both"):
                continue
            if nm in FOLLOWERS and r.get("arm") == R["arm"]:
                continue
            return r if nm == "reach" and r["arm"] == R["arm"] else None
        return None

    def follower_index(self, R):
        lead = self.leader_of(R)
        if lead is None:
            return None
        for j, (_, r) in enumerate(self.followers_of(lead)):
            if r is R:
                return j
        return None

    def _run(self):
        obs = yield
        for k, it in enumerate(self.items):
            name, R = it["name"], it["R"]
            try:
                res, obs = yield from GENERATORS[name](self.ctx, R, self, obs)
            except SkillFailure as f:
                self.steps.append({"skill": name, "result": "failed", "reason": f.reason, "message": f.message,
                                   **_clean(f.details)})
                raise SkillFailure(f.reason, f"step {k + 1} ({name}): {f.message}" if len(self.items) > 1 else f.message,
                                   failed_step=k + 1, completed_steps=k, **f.details)
            self.steps.append({"skill": name, "result": "executed", **_clean(res or {})})
        return {"completed_steps": len(self.items)}

    def fail_now(self, f: SkillFailure):
        self.done = True
        self.result = {"result": "failed", "reason": f.reason, "message": f.message, **_clean(f.details)}

    def next_chunk(self, obs):
        if self.done:
            return None
        try:
            if not self.started:
                self.started = True
                next(self.gen)
            ch = self.gen.send(obs)
        except StopIteration as stop:
            self.done = True
            self.result = {"result": "executed", **_clean(stop.value or {})}
            return None
        except SkillFailure as f:
            self.fail_now(f)
            return None
        self.chunks += 1
        return ch


def failed_job(ctx, steps, f: SkillFailure, gt_used=None) -> SequenceJob:
    """解析就失败的一串：不执行，直接带着失败结果。"""
    job = SequenceJob.__new__(SequenceJob)
    job.ctx, job.gt_used, job.items, job.plans, job.steps = ctx, gt_used or [], [], {}, []
    job.name = "+".join(n for n, _ in steps)
    job.args = [{n: a} for n, a in steps]
    job.resolved = None
    job.started, job.done, job.chunks = True, False, 0
    job.fail_now(f)
    return job
