"""A 轨（技能轨）的技能库。技能只负责“怎么动”；“动哪里、往哪动、站在哪、做成没有”由模型决定（docs/three_track_eval.md）。

设计原则（BMK 三轨测评设计 · A 轨）：
  1. 参数由模型给，技能不读真值：目标点来自模型给的图像点（+ 同一帧深度图反投影）或 base_link 坐标；门的法向、转轴半径都从
     传感器（深度图、手臂实际走到哪）估计。真值只在诊断层 D2 显式替换某个参数时进来（skills/oracle.py），并记进日志。
  2. 技能会失败、并如实返回原因（逆解不收敛、合空、拉不动、滑脱、被挡……），但不告诉模型该怎么改。
  3. 技能不判成功：执行完只说“执行完了”，门开到多少、东西在不在车里由模型看图判断；最终成败仍由判定卡离线判。
  4. 技能集对所有模型相同；每次调用记进 skill_log.jsonl（调用次数、失败次数、耗时），报告里列出。

每个技能是一个生成器：先 `obs = yield` 拿到第一帧观测，之后每 `obs = yield <动作块>` 一次，仿真执行完这块、
回来下一帧观测；正常结束 `return {细节}`，失败 `raise SkillFailure(原因, 说明)`。动作块由 ctx（启动器里的 Agent2Act 适配）生成，
这里不碰 Agent2Act 的类，离线单测用假的 ctx。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from .geometry import (UP, attached_size, axis_angle, end_pose_for_tcp, gripper_frame, rotation_angle, surface_normal,
                       tcp_from_end_pose, unit, vertical_surface_normal)

ARMS = ("left", "right")
CAMERAS = ("head", "hand_left", "hand_right")
SKILLS = ("grasp", "place", "open_articulated", "look_at", "push_cart", "release", "retract")
# 失败原因（返回给模型的 reason 字段；报告按它分类）
REASONS = ("invalid_args", "no_depth", "ik_unreachable", "blocked", "closed_empty", "slipped", "not_holding",
           "out_of_range", "no_progress", "no_localization")


class SkillFailure(Exception):
    def __init__(self, reason: str, message: str, **details):
        super().__init__(message)
        self.reason = reason
        self.message = message
        self.details = details


@dataclass
class SkillConfig:
    """G2 · 90d（g2crsb90d）的缺省值；configs/skills/<机型>.json 覆盖。"""
    tcp_offset: dict = field(default_factory=lambda: {"left": [0.0, 0.0, 0.13745], "right": [0.0, 0.0, 0.13745]})
    gripper_open: float = 0.0
    gripper_closed: float = -0.91
    empty_tol: float = 0.03            # 实测开合离“全合”不到这么多 = 合空（夹爪里没东西）
    open_tol: float = 0.05             # 实测开合离“全开”不到这么多 = 张开着（没在夹东西）
    track_tol_m: float = 0.03          # 动作块执行完，末端实际位置离指令超过这么多 = 被挡住（碰撞 / 拉不动）
    track_tol_deg: float = 12.0
    pregrasp_m: float = 0.12           # 预抓取点在抓取点外多少（沿接近方向）
    grasp_insert_m: float = 0.0        # 夹爪中心停在模型指的表面点往里多少（缺省 0：夹爪中心在表面点，指尖再往里 3.3 cm）
    lift_m: float = 0.10
    place_clear_m: float = 0.10        # 放置前在放置高度上方多少处先对准
    retreat_m: float = 0.08
    speed_m_s: float = 0.15            # 末端平移速度（按距离定动作时长）
    seg_m: float = 0.05                # 末端直线路径每段长度（路点间关节插值）
    max_segments: int = 24
    slow_speed_m_s: float = 0.06       # 贴近 / 下放 / 拉门时
    min_move_s: float = 0.8
    grip_ramp_s: float = 0.7
    grip_hold_s: float = 0.5
    depth_window_px: int = 2
    door_radius_prior_m: float = 0.35  # 深度图找不到门边时的门轴半径先验
    door_radius_range_m: tuple = (0.12, 0.75)
    door_step_deg: float = 10.0
    door_max_iters: int = 18
    door_stall_iters: int = 3
    door_handle_insert_m: float = 0.0
    drawer_step_m: float = 0.04
    retract_joints: dict = field(default_factory=lambda: {
        # genie_sim open_the_door_g2_90d 开局姿态（tools/kosmo/g2m/mw_geom.py INIT_ARM）：两臂收在身前
        "left": [1.7323838256725361, -1.4511636983067924, -1.5990512941697577, -1.8002556445282796,
                 -0.2202215732473698, 0.004033890103143022, 0.0007744206133841417],
        "right": [-1.7281721695666301, -1.4470093667433506, 1.6010198229527115, -1.79933501637105,
                  0.2221582239920755, -0.001358531735271221, -0.0006869357715750387]})
    retract_s: float = 2.5
    carry_tcp: dict = field(default_factory=lambda: {"left": [0.30, 0.12, 1.12], "right": [0.30, -0.12, 1.12]})
    cart_step_m: float = 0.25
    cart_step_deg: float = 15.0
    cart_speed_m_s: float = 0.25
    cart_tol_m: float = 0.05
    cart_tol_deg: float = 6.0
    cart_max_iters: int = 80
    image_max_side: Optional[int] = 640
    # 逆解时这些关节离限位至少留多少（关节序号从 0 起 → 弧度）。G2 肩部 2 号关节贴限位 = 肘部内收顶躯干
    ik_joint_margin: dict = field(default_factory=lambda: {"1": 0.15})   # 0.25 时右臂搬运位（关节 2 = 1.83）被误拒
    elbow_min_y: float = 0.17          # 肘部（arm_*_link4）离躯干中线至少多远（参考解 ELBOW_Y_MAX = -0.17）
    plan_joint_margin: float = 0.05
    plan_seeds: int = 60
    via_above_m: float = 0.08          # 预抓取点上方再加的进入点
    contact_tol_m: float = 0.07        # 最后贴上物体 / 把手那一步允许差多少（接触是正常的）
    door_elbow_min_y: float = 0.08     # 左手开门时肘部离躯干中线的下限（17 cm 时 5 个布局都解不出）
    joint_row_s: float = 0.10          # 关节插值点（每点每关节 ≤ 0.06 rad）之间的时间
    cart_row_s: float = 0.35           # 直线反解点（2 cm / 6°）之间的时间
    lift_row_s: float = 0.5            # 拿着东西抬起时更慢（12-01 K02 L0/L1 抬起时橘子滑脱）
    grasp_hold_s: float = 1.0          # 合爪后再保持多久才抬

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "SkillConfig":
        c = cls()
        for k, v in (d or {}).items():
            if k.startswith("_"):
                continue
            if not hasattr(c, k):
                raise ValueError(f"unknown skill config key {k!r}")
            setattr(c, k, tuple(v) if isinstance(getattr(c, k), tuple) else v)
        return c

    def closed_value(self) -> float:
        return self.gripper_closed

    def is_empty(self, g: float) -> bool:
        return abs(g - self.gripper_closed) < self.empty_tol

    def is_open(self, g: float) -> bool:
        return abs(g - self.gripper_open) < self.open_tol


# ====================================================================== 参数解析（决策时，用模型看到的那一帧）
def _num(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise SkillFailure("invalid_args", f"{name} must be a number")
    return float(v)


def _arm(v, default=None):
    if v is None:
        v = default
    if v not in ARMS:
        raise SkillFailure("invalid_args", "arm must be \"left\" or \"right\"")
    return v


def resolve_point(ctx, obs, point, label="point") -> dict:
    """模型给的点 → base_link 坐标。
      {"camera": "head", "pixel": [u, v]}   模型看到的那张图（按 image_max_side 缩小后的尺寸）上的像素，左上角原点
      {"base": [x, y, z]}                   base_link 系（米）
    返回 {"p": ndarray, "camera":…, "pixel_source": [u, v], "depth_m":…}。"""
    if not isinstance(point, dict):
        raise SkillFailure("invalid_args", f"{label} must be {{\"camera\": ..., \"pixel\": [u, v]}} or {{\"base\": [x, y, z]}}")
    if "base" in point:
        b = point["base"]
        if not isinstance(b, (list, tuple)) or len(b) != 3:
            raise SkillFailure("invalid_args", f"{label}.base must be [x, y, z] in metres")
        return {"p": np.array([_num(v, f"{label}.base") for v in b]), "form": "base"}
    cam_name, px = point.get("camera"), point.get("pixel")
    if cam_name not in CAMERAS or not isinstance(px, (list, tuple)) or len(px) != 2:
        raise SkillFailure("invalid_args", f"{label} needs camera (head / hand_left / hand_right) and pixel [u, v]")
    u, v = _num(px[0], f"{label}.pixel"), _num(px[1], f"{label}.pixel")
    cam = ctx.camera(obs, cam_name)
    depth = ctx.depth(obs, cam_name)
    if cam is None:
        raise SkillFailure("no_depth", f"no calibration for camera {cam_name}")
    if depth is None:
        raise SkillFailure("no_depth", f"no depth image from camera {cam_name} in this observation")
    aw, ah = attached_size(cam.width, cam.height, ctx.cfg.image_max_side)
    if not (0 <= u <= aw and 0 <= v <= ah):
        raise SkillFailure("invalid_args", f"{label}.pixel [{u:.0f}, {v:.0f}] is outside the {cam_name} image ({aw}x{ah})")
    us, vs = u * cam.width / aw, v * cam.height / ah                  # 模型看到的图 → 标定分辨率
    ud, vd = us * depth.width / cam.width, vs * depth.height / cam.height   # → 深度图像素
    z = depth.sample(ud, vd, radius=ctx.cfg.depth_window_px)
    if z is None:
        raise SkillFailure("no_depth", f"no valid depth at {cam_name} pixel [{u:.0f}, {v:.0f}] (too close, too far or a hole)")
    return {"p": cam.backproject(us, vs, z), "form": "pixel", "camera": cam_name, "pixel": [u, v],
            "pixel_source": [round(us, 1), round(vs, 1)], "depth_m": round(z, 4), "_cam": cam, "_depth": depth,
            "_uv_depth": (ud, vd)}


def _approach_vec(spec, p) -> np.ndarray:
    if isinstance(spec, (list, tuple)) and len(spec) == 3:
        return unit([_num(v, "approach") for v in spec])
    horiz = np.array([p[0], p[1], 0.0])
    if np.linalg.norm(horiz) < 1e-3:
        horiz = np.array([1.0, 0.0, 0.0])
    horiz = unit(horiz)
    table = {"top": np.array([0.0, 0.0, -1.0]), "front": horiz, "bottom": np.array([0.0, 0.0, 1.0])}
    if spec not in table:
        raise SkillFailure("invalid_args", "approach must be \"top\", \"front\" or a base_link vector [x, y, z]")
    return table[spec]


def grasp_rotation(approach, p, finger_yaw_deg=0.0, fingers="horizontal") -> np.ndarray:
    """接近方向 + 两指开合方向 → 末端姿态。缺省两指水平、垂直于“机器人 → 物体”的连线（从两侧夹）；
    finger_yaw_deg 绕接近方向再转；fingers="vertical" 两指上下开合（夹横杆）。"""
    z = unit(approach)
    horiz = np.array([p[0], p[1], 0.0])
    horiz = unit(horiz) if np.linalg.norm(horiz) > 1e-3 else np.array([1.0, 0.0, 0.0])
    if fingers == "vertical":
        y = UP - (UP @ z) * z
        if np.linalg.norm(y) < 1e-3:
            y = horiz
    else:
        y = np.cross(UP, horiz) if abs(z[2]) > 0.7 else np.cross(UP, z)
        if np.linalg.norm(y) < 1e-3:
            y = np.array([0.0, 1.0, 0.0])
    rot = gripper_frame(z, y)
    if finger_yaw_deg:
        rot = axis_angle(z, math.radians(finger_yaw_deg)) @ rot
    return rot


# ====================================================================== 动作小工具
def move_duration(cfg: SkillConfig, a, b, rot_a=None, rot_b=None, slow=False) -> float:
    d = float(np.linalg.norm(np.asarray(b) - np.asarray(a)))
    ang = rotation_angle(rot_a, rot_b) if rot_a is not None and rot_b is not None else 0.0
    return max(cfg.min_move_s, d / (cfg.slow_speed_m_s if slow else cfg.speed_m_s), ang / 0.8)


def slerp(r0, r1, f: float) -> np.ndarray:
    """两个旋转矩阵之间按比例 f 插值（绕相对旋转轴转 f 倍角）。"""
    r0, r1 = np.asarray(r0, float), np.asarray(r1, float)
    rel = r0.T @ r1
    ang = rotation_angle(r0, r1)
    if ang < 1e-6:
        return r1.copy()
    axis = np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]])
    if np.linalg.norm(axis) < 1e-9:                       # 180°：取对角线最大的列
        w, v = np.linalg.eigh(rel + rel.T)
        axis = v[:, -1]
    return r0 @ axis_angle(axis, f * ang)


def flip180(rot) -> np.ndarray:
    """平行夹爪绕接近方向转 180° 是同一个抓法：逆解失败时换这一支再试。"""
    return np.asarray(rot) @ np.diag([-1.0, -1.0, 1.0])


def tcp_now(ctx, obs, arm):
    return tcp_from_end_pose(ctx.eef(obs, arm), ctx.cfg.tcp_offset[arm])


def compile_move(ctx, obs, arm, tcp, rot, grip=None, duration=None, slow=False, allow_flip=True, what="move"):
    """末端去 tcp（夹爪中心）/ rot。返回 (动作块, 实际用的 rot)。逆解失败换 180° 那一支再试，都不行 → ik_unreachable。"""
    cur_tcp, cur_rot = tcp_now(ctx, obs, arm)
    grips = list(ctx.issued_grippers(obs))
    if grip is not None:
        grips[ARMS.index(arm)] = float(grip)
    cands = [np.asarray(rot)]
    if allow_flip:
        cands = sorted([np.asarray(rot), flip180(rot)], key=lambda r: rotation_angle(cur_rot, r))
    last = None
    for r in cands:
        dur = min(duration or move_duration(ctx.cfg, cur_tcp, tcp, cur_rot, r, slow=slow), ctx.max_chunk_s())
        # 末端走直线：每 seg_m 一个路点（姿态球面插值），编译器逐点求逆解、点间关节插值。只给终点时是关节空间插值，
        # 手会在半路下探（2026-12-01 K01 L0：从导航收手姿态到预抓取点，手掠过台面高度撞了台面，底盘被推偏 4.5 cm）
        n = int(min(ctx.cfg.max_segments, max(1, math.ceil(float(np.linalg.norm(np.asarray(tcp) - cur_tcp)) / ctx.cfg.seg_m),
                                               math.ceil(math.degrees(rotation_angle(cur_rot, r)) / 20.0))))
        wps = []
        for k in range(1, n + 1):
            f = k / n
            pk = cur_tcp + f * (np.asarray(tcp, float) - cur_tcp)
            rk = slerp(cur_rot, r, f)
            wps.append({f"{arm}_pose": end_pose_for_tcp(pk, rk, ctx.cfg.tcp_offset[arm]), "grippers": grips,
                        "duration_s": round(dur / n, 3)})
        try:
            return ctx.compile(obs, wps), r
        except SkillFailure as e:
            last = e
    raise SkillFailure("ik_unreachable", f"{what}: the {arm} arm cannot reach gripper centre "
                       f"[{tcp[0]:.3f}, {tcp[1]:.3f}, {tcp[2]:.3f}] m (base_link) with that orientation"
                       + (f" ({last.message})" if last else ""), target=[round(float(v), 3) for v in tcp])


def tracking_error(ctx, obs, arm, tcp, rot) -> tuple[float, float]:
    p, r = tcp_now(ctx, obs, arm)
    return float(np.linalg.norm(p - np.asarray(tcp))), math.degrees(rotation_angle(r, rot))


def check_arrival(ctx, obs, arm, tcp, rot, what, tol_m=None, tol_deg=None):
    e, ea = tracking_error(ctx, obs, arm, tcp, rot)
    tm, td = tol_m or ctx.cfg.track_tol_m, tol_deg or ctx.cfg.track_tol_deg
    dbg = getattr(ctx, "debug_pose", None)
    if dbg is not None:                                   # 调试：指令 / 观测 / 关节 FK 三个位姿，判断是没跟上还是坐标系不一致
        dbg(obs, arm, what, end_pose_for_tcp(tcp, rot, ctx.cfg.tcp_offset[arm]), e, ea)
    if e > tm or ea > td:
        raise SkillFailure("blocked", f"{what}: the {arm} gripper stopped {e * 100:.1f} cm / {ea:.0f} deg away from its "
                           "commanded pose (blocked by contact or a joint limit)", error_m=round(e, 3), error_deg=round(ea, 1))
    return e


def grip_value(ctx, obs, arm) -> float:
    return float(ctx.measured_grippers(obs)[ARMS.index(arm)])


def set_grip(ctx, obs, arm, value, ramp_s=None, hold_s=None):
    g = list(ctx.issued_grippers(obs))
    if arm == "both":
        g = [value, value]
    else:
        g[ARMS.index(arm)] = value
    return ctx.grip_chunk(obs, g, ramp_s if ramp_s is not None else ctx.cfg.grip_ramp_s,
                          hold_s if hold_s is not None else ctx.cfg.grip_hold_s)


# ====================================================================== 技能
def rows_chunks(ctx, obs, arm, rows, seconds_per_row, grip=None):
    """预先解好的关节点列 → 动作块列表（点间线性插值，每块不超过 max_chunk_steps）。"""
    return ctx.rows_chunks(obs, arm, rows, seconds_per_row, grip)


GRASP_YAWS = (0.0, 90.0, 45.0, -45.0)      # 模型没给 finger_yaw_deg 时依次试的两指朝向（同参考解 orange_ik.YAWS）


def plan_grasp(ctx, obs, R):
    """照参考解：抓取位姿多初值逆解 → 只留肘部朝外、关节有余量、能沿直线反解回预抓取点的分支 → 抬起段也要解得出 →
    进入点从当前姿态关节插值（途中查肘部）。返回 (rot, approach, descend, lift) 或抛 ik_unreachable。"""
    from .planner import PlanError
    cfg, arm = ctx.cfg, R["arm"]
    pl = ctx.planner(obs, arm)
    home = ctx.q14(obs)
    G, z = R["tcp"], R["rot"][:, 2]
    pre = G - z * cfg.pregrasp_m
    lift = G + (UP * cfg.lift_m if R["approach_name"] == "top" else (-z * cfg.retreat_m + UP * cfg.lift_m * 0.6))
    yaws = (0.0,) if R.get("yaw_given") else GRASP_YAWS
    best, errs = None, []
    for yaw in yaws:
        rk = axis_angle(z, math.radians(yaw)) @ R["rot"]
        via = pre + UP * cfg.via_above_m                  # 预抓取上方再留一段：进入时手从上面来，不贴着台面横扫
        cur_tcp, cur_rot = tcp_now(ctx, obs, arm)
        for path in pl.branches(G, rk, [pre, via], home, arm, n=cfg.plan_seeds):
            try:
                lift_rows = pl.chain(path[-1], [G, lift], rk, arm)
                approach = pl.entry(home, path[0], cur_tcp, cur_rot, via[2], arm)
            except PlanError as e:
                errs.append(str(e)[:80])
                continue
            s = pl.sl(arm)
            cost = max(abs(a - b) for a, b in zip(path[0][s], home[s]))
            if best is None or cost < best[0]:
                best = (cost, rk, approach, path, lift_rows, yaw)
            break                                     # 这个朝向里离当前最近的能走通的分支
    if best is None:
        raise SkillFailure("ik_unreachable", f"grasp: no collision-free configuration of the {arm} arm reaches gripper centre "
                           f"[{G[0]:.3f}, {G[1]:.3f}, {G[2]:.3f}] m (base_link) from a pre-grasp {cfg.pregrasp_m:.2f} m back "
                           "along the approach (stand closer or choose another approach)", tried=errs[:3])
    return best


def plan_reach(ctx, obs, arm, G, rots, back_pts, lift_to_z, what, elbow_min_y=None):
    """通用版（开门抓把手用）：目标 G、几个候选姿态，沿 back_pts 反解；返回 (rot, 进入关节点列, 反解点列)。"""
    from .planner import PlanError
    pl = ctx.planner(obs, arm)
    if elbow_min_y is not None:
        pl.elbow_min_y = elbow_min_y
    home = ctx.q14(obs)
    cur_tcp, cur_rot = tcp_now(ctx, obs, arm)
    s = pl.sl(arm)
    best, errs = None, []
    for rk in rots:
        for path in pl.branches(G, rk, back_pts, home, arm, n=ctx.cfg.plan_seeds):
            try:
                approach = pl.entry(home, path[0], cur_tcp, cur_rot, lift_to_z, arm)
            except PlanError as e:
                errs.append(str(e)[:80])
                continue
            cost = max(abs(a - b) for a, b in zip(path[0][s], home[s]))
            if best is None or cost < best[0]:
                best = (cost, rk, approach, path)
            break
    if best is None:
        raise SkillFailure("ik_unreachable", f"{what}: no collision-free configuration of the {arm} arm reaches gripper centre "
                           f"[{G[0]:.3f}, {G[1]:.3f}, {G[2]:.3f}] m (base_link) (stand elsewhere)", tried=errs[:3])
    return best[1], best[2], best[3]


def skill_grasp(ctx, R: dict):
    """grasp：预抓取点（张开）→ 贴近到抓取点 → 合爪 → 抬起。失败：逆解不收敛、被挡、合空、抬起时滑脱。
    有规划器时（Agent2Act 启动器里）按参考解的方式预先解好整条关节轨迹；没有时（离线测试）逐段末端直线移动。"""
    cfg, arm = ctx.cfg, R["arm"]
    G, rot = R["tcp"], R["rot"]
    z = rot[:, 2]
    obs = yield
    if getattr(ctx, "planner", None) is not None:
        _, rot, approach, descend, lift_rows, yaw = plan_grasp(ctx, obs, R)
        for ch in rows_chunks(ctx, obs, arm, approach, cfg.joint_row_s, cfg.gripper_open):
            obs = yield ch
        for ch in rows_chunks(ctx, obs, arm, descend, cfg.cart_row_s):
            obs = yield ch
        # 最后贴上物体时指尖会碰到物体 / 台面，停在差几厘米处是正常的（12-01 K02：手正对橘子、指尖碰到台面，差 5.7 cm）；
        # 抓没抓住由合爪后的开合判断
        check_arrival(ctx, obs, arm, G, rot, "approach", tol_m=cfg.contact_tol_m, tol_deg=cfg.track_tol_deg)
        obs = yield set_grip(ctx, obs, arm, cfg.gripper_closed, hold_s=cfg.grasp_hold_s)
        g = grip_value(ctx, obs, arm)
        if cfg.is_empty(g):
            raise SkillFailure("closed_empty", f"the {arm} gripper closed completely: nothing between the fingers",
                               gripper=round(g, 3))
        for ch in rows_chunks(ctx, obs, arm, lift_rows, cfg.lift_row_s):
            obs = yield ch
        g = grip_value(ctx, obs, arm)
        if cfg.is_empty(g):
            raise SkillFailure("slipped", f"the object slipped out of the {arm} gripper while lifting", gripper=round(g, 3))
        return {"gripper": round(g, 3), "finger_yaw_deg": yaw if not R.get("yaw_given") else None}
    pre = G - z * cfg.pregrasp_m
    ch, rot = compile_move(ctx, obs, arm, pre, rot, grip=cfg.gripper_open, what="pre-grasp")
    obs = yield ch
    check_arrival(ctx, obs, arm, pre, rot, "pre-grasp")
    ch, rot = compile_move(ctx, obs, arm, G, rot, slow=True, allow_flip=False, what="approach")
    obs = yield ch
    check_arrival(ctx, obs, arm, G, rot, "approach")
    obs = yield set_grip(ctx, obs, arm, cfg.gripper_closed)
    g = grip_value(ctx, obs, arm)
    if cfg.is_empty(g):
        raise SkillFailure("closed_empty", f"the {arm} gripper closed completely: nothing between the fingers",
                           gripper=round(g, 3))
    lift = G + (UP * cfg.lift_m if R["approach_name"] == "top" else (-z * cfg.retreat_m + UP * cfg.lift_m * 0.6))
    ch, rot = compile_move(ctx, obs, arm, lift, rot, slow=True, allow_flip=False, what="lift")
    obs = yield ch
    g = grip_value(ctx, obs, arm)
    if cfg.is_empty(g):
        raise SkillFailure("slipped", f"the object slipped out of the {arm} gripper while lifting", gripper=round(g, 3))
    e, _ = tracking_error(ctx, obs, arm, lift, rot)
    return {"gripper": round(g, 3), "lift_error_m": round(e, 3)}


def line_moves(ctx, obs, arm, pts, rot, what):
    """拿着东西沿直线经过 pts（姿态不变）：有规划器时整段预解关节轨迹（肘部 / 限位约束），解不出或没有规划器时逐段末端移动。
    生成器：yield 动作块，return 最后的观测。"""
    from .planner import PlanError
    if getattr(ctx, "planner", None) is not None:
        try:
            pl = ctx.planner(obs, arm)
            rows = pl.chain(ctx.q14(obs), [tcp_now(ctx, obs, arm)[0]] + [np.asarray(p, float) for p in pts], rot, arm)
        except PlanError:
            rows = None
        if rows:
            for ch in rows_chunks(ctx, obs, arm, rows, ctx.cfg.cart_row_s):
                obs = yield ch
            return obs
    for p in pts:
        ch, rot = compile_move(ctx, obs, arm, np.asarray(p, float), rot, slow=True, allow_flip=False, what=what)
        obs = yield ch
    return obs


def skill_place(ctx, R: dict):
    """place：（先抬高）移到放置点上方 → 下放到放置高度 → 松爪 → 抬手。下放途中被挡就停、不松手、返回失败。"""
    cfg, arm = ctx.cfg, R["arm"]
    P, h = R["p"], R["release_height_m"]
    obs = yield
    g = grip_value(ctx, obs, arm)
    if cfg.is_empty(g) or cfg.is_open(g):
        raise SkillFailure("not_holding", f"the {arm} gripper is not holding anything (gripper {g:.2f})", gripper=round(g, 3))
    cur, rot = tcp_now(ctx, obs, arm)
    rel = P + UP * h
    above = P + UP * (h + cfg.place_clear_m)
    pts = []
    if cur[2] < above[2] - 0.02:                              # 先竖直抬到安全高度再平移
        pts.append(np.array([cur[0], cur[1], above[2]]))
    pts.append(above)
    obs = yield from line_moves(ctx, obs, arm, pts, rot, "move above the place point")
    check_arrival(ctx, obs, arm, above, rot, "move above the place point", tol_m=cfg.track_tol_m * 1.5)
    obs = yield from line_moves(ctx, obs, arm, [rel], rot, "lower")
    # 东西碰到台面停在差几厘米处是正常的（12-01 K02 L0：橘子落到桌面，差 4 cm）；差得更多才算被挡、不松手
    check_arrival(ctx, obs, arm, rel, rot, "lower", tol_m=cfg.contact_tol_m, tol_deg=cfg.track_tol_deg)
    obs = yield set_grip(ctx, obs, arm, cfg.gripper_open)
    obs = yield from line_moves(ctx, obs, arm, [rel + UP * cfg.place_clear_m], rot, "withdraw")
    return {}


def skill_release(ctx, R: dict):
    obs = yield
    yield set_grip(ctx, obs, R["arm"], ctx.cfg.gripper_open)
    return {}


def skill_retract(ctx, R: dict):
    """retract：空手的臂关节插值回安全姿态（retract_joints）；拿着东西的臂保持夹爪姿态、先竖直抬、再收到身前的搬运位
    （carry_tcp，在底盘投影上方，导航不会因为东西伸出去而拒绝）。"""
    cfg = ctx.cfg
    obs = yield
    arms = list(ARMS) if R["arm"] == "both" else [R["arm"]]
    held = [a for a in arms if not cfg.is_open(grip_value(ctx, obs, a)) and not cfg.is_empty(grip_value(ctx, obs, a))]
    free = [a for a in arms if a not in held]
    for a in held:
        cur, rot = tcp_now(ctx, obs, a)
        carry = np.asarray(cfg.carry_tcp[a], float)
        pts = ([np.array([cur[0], cur[1], carry[2]])] if cur[2] < carry[2] - 0.02 else []) + [carry]
        obs = yield from line_moves(ctx, obs, a, pts, rot, "carry pose")
    if free:
        obs = yield ctx.joint_chunk(obs, {a: cfg.retract_joints[a] for a in free}, cfg.retract_s)
    return {"carry": held} if held else {}


def skill_look_at(ctx, R: dict):
    obs = yield
    yaw = R["waist_yaw"]
    try:
        ch = ctx.compile(obs, [{"waist_yaw": yaw}])
    except SkillFailure as e:
        raise SkillFailure("out_of_range", f"look_at: {e.message}")
    obs = yield ch
    return {"waist_yaw_rad": round(yaw, 3)}


# ---------------------------------------------------------------------- open_articulated
def door_geometry(ctx, obs, R_handle: dict, direction: str) -> dict:
    """从深度图估门：法向 n（朝机器人）、铰链侧方向 d（门面内）、转轴方向 a、半径 r（沿 d 找门边）。不读真值。"""
    cfg = ctx.cfg
    P = R_handle["p"]
    cam, depth = R_handle.get("_cam"), R_handle.get("_depth")
    if cam is None:                                          # base 坐标给的：投到头部相机上取深度
        cam, depth = ctx.camera(obs, "head"), ctx.depth(obs, "head")
    n, c = None, None
    depth_check = None
    normal_src = "depth_plane_fit"
    if cam is not None and depth is not None:
        pr = cam.project(P)
        if pr is not None:
            ud, vd = pr[0] * depth.width / cam.width, pr[1] * depth.height / cam.height
            zm = depth.sample(ud, vd, radius=2)
            # 调试：深度图是光学 z 还是沿视线的距离（是距离的话平面会被拟成朝向相机，12-01 K01 法向总是正前方）
            depth_check = {"z_optical_pred": round(pr[2], 4), "range_pred": round(float(np.linalg.norm(P - cam.T[:3, 3])), 4),
                           "measured": None if zm is None else round(zm, 4), "uv": [round(pr[0], 1), round(pr[1], 1)],
                           "depth_size": [depth.width, depth.height], "cam_size": [cam.width, cam.height],
                           "cam_origin_base": cam.T[:3, 3].round(4).tolist(), "cam_axis_base": cam.T[:3, 2].round(4).tolist()}
            if direction in ("left", "right", "pull"):           # 竖直的门 / 抽屉面：俯视里拟合直线
                fit = vertical_surface_normal(_DepthCam(cam, depth), depth, ud, vd)
                normal_src = "depth_vertical_fit"
            else:
                fit = surface_normal(_DepthCam(cam, depth), depth, ud, vd)
            if fit is not None:
                n, c = fit
    toward_robot = unit(-np.array([P[0], P[1], 0.0])) if np.linalg.norm(P[:2]) > 1e-3 else np.array([-1.0, 0, 0])
    if n is not None and float(np.array([n[0], n[1], 0.0]) @ toward_robot) < math.cos(math.radians(60)):
        n, c = None, None                                       # 拟合出来的面不朝机器人：不可信
    if n is None:
        n, normal_src = toward_robot, "fallback_facing_robot"
    if direction in ("left", "right", "pull"):
        n = np.array([n[0], n[1], 0.0])
        n = unit(n) if np.linalg.norm(n) > 0.3 else toward_robot
    if direction in ("left", "right"):
        d = unit(np.cross(n, UP))
        if direction == "right":
            d = -d
    elif direction in ("up", "down"):
        d = unit(UP - (UP @ n) * n)
        if direction == "down":
            d = -d
    else:
        d = None
    # 把手点在门面前多远（把手凸出来）：门面 = 拟合平面；没拟合出来按 0
    off = float((P - c) @ n) if c is not None else 0.0
    off = off if 0.0 <= off <= 0.10 else 0.0
    out = {"n": n, "d": d, "normal_source": normal_src, "plane_offset_m": off, "depth_check": depth_check}
    if d is None:
        return out
    out["a"] = unit(np.cross(d, n))
    r, rsrc = cfg.door_radius_prior_m, "prior"
    if cam is not None and depth is not None and c is not None:
        e = door_edge_distance(cam, depth, P - n * off, n, d)
        if e is not None and cfg.door_radius_range_m[0] <= e - 0.02 <= cfg.door_radius_range_m[1]:
            r, rsrc = e - 0.02, "depth_edge"
    out.update(r=r, radius_source=rsrc)
    return out


class _DepthCam:
    """surface_normal 需要“深度图像素 → base_link”：深度图分辨率和标定不同时按比例换算。"""

    def __init__(self, cam, depth):
        self.cam, self.sx, self.sy = cam, cam.width / depth.width, cam.height / depth.height
        self.T = cam.T

    def backproject(self, u, v, z):
        return self.cam.backproject(u * self.sx, v * self.sy, z)


def door_edge_distance(cam, depth, P, n, d, max_s=0.85, step=0.01, tol=0.03) -> Optional[float]:
    """从把手点沿门面方向 d 往铰链侧走，深度和“门面平面”对不上（掉到门边外的背景 / 柜体侧面）的地方 = 门边。
    连续 2 个点对不上才算。返回门边离把手的距离（米）；一直对得上（门比 max_s 还宽）或投不到图里返回 None。"""
    miss = 0
    for k in range(3, int(max_s / step) + 1):
        s = k * step
        q = P + d * s
        pr = cam.project(q)
        if pr is None:
            return None
        u, v, zpred = pr
        ud, vd = u * depth.width / cam.width, v * depth.height / cam.height
        if not (0 <= ud < depth.width and 0 <= vd < depth.height):
            return None
        z = depth.sample(ud, vd, radius=0)
        if z is None or abs(z - zpred) > tol:
            miss += 1
            if miss >= 2:
                return s - step
        else:
            miss = 0
    return None


def _signed_angle(v0, v1, axis) -> float:
    v0 = v0 - (v0 @ axis) * axis
    v1 = v1 - (v1 @ axis) * axis
    return math.atan2(float(np.cross(v0, v1) @ axis), float(v0 @ v1))


def skill_open_articulated(ctx, R: dict):
    """open_articulated：抓把手 → 沿估计的圆弧（或直线，抽屉）一步步拉，每步按手实际走到哪更新转轴半径 → 到目标角度松手后退。
    转轴半径和方向不给真值：先验来自深度图找门边，之后用拉动反馈修正。拉的方向错了门拉不动 / 手滑脱，返回失败，由模型改方向重试。"""
    cfg, arm = ctx.cfg, R["arm"]
    geo = R["door"]
    n = geo["n"]
    z_g = -n
    fingers = "horizontal" if R["direction"] in ("left", "right") else "vertical"
    rot0 = grasp_rotation(z_g, R["p"], fingers=fingers)
    G0 = R["p"] + z_g * cfg.door_handle_insert_m
    obs = yield
    pre = G0 - z_g * cfg.pregrasp_m
    near = G0 - z_g * 0.04
    planned = None
    if getattr(ctx, "planner", None) is not None:
        # 照参考解：多初值逆解 + 肘部 / 限位约束，把手 → 贴近点 → 预抓取点整条反解，再从当前姿态进入（途中不下探）。
        # 左手开门时肘部离躯干常不到 17 cm（这条约束是右臂抓橘子时定的），解不出就退回逐段末端直线移动
        try:
            planned = plan_reach(ctx, obs, arm, G0, [rot0, flip180(rot0)], [near, pre], pre[2], "pre-grasp the handle",
                                 elbow_min_y=cfg.door_elbow_min_y)
        except SkillFailure:
            planned = None
    if planned is not None:
        rot0, approach, path = planned
        for ch in rows_chunks(ctx, obs, arm, approach, cfg.joint_row_s, cfg.gripper_open):
            obs = yield ch
        for ch in rows_chunks(ctx, obs, arm, path, cfg.cart_row_s):
            obs = yield ch
    else:
        ch, rot0 = compile_move(ctx, obs, arm, pre, rot0, grip=cfg.gripper_open, what="pre-grasp the handle")
        obs = yield ch
        check_arrival(ctx, obs, arm, pre, rot0, "pre-grasp the handle")
        ch, rot0 = compile_move(ctx, obs, arm, near, rot0, slow=True, allow_flip=False, what="align with the handle")
        obs = yield ch
        ch, rot0 = compile_move(ctx, obs, arm, G0, rot0, slow=True, allow_flip=False, what="reach the handle")
        obs = yield ch
    # 最后贴上把手时指尖会碰到门面 / 把手，停在差几厘米处是正常的：放宽到 6 cm，抓没抓住由合爪后的开合判断
    check_arrival(ctx, obs, arm, G0, rot0, "reach the handle", tol_m=ctx.cfg.contact_tol_m, tol_deg=ctx.cfg.track_tol_deg)
    obs = yield set_grip(ctx, obs, arm, cfg.gripper_closed)
    g = grip_value(ctx, obs, arm)
    if cfg.is_empty(g):
        raise SkillFailure("closed_empty", f"the {arm} gripper closed on nothing: the handle was not between the fingers",
                           gripper=round(g, 3))
    T0, _ = tcp_now(ctx, obs, arm)                                 # 抓住时夹爪中心的实测位置（圆弧起点）
    target = math.radians(R["target_deg"])
    hist = []
    if R["direction"] == "pull":                                   # 抽屉：沿法向直拉
        pulled, stall = 0.0, 0
        for it in range(cfg.door_max_iters):
            goal = T0 + n * min(R["pull_m"], pulled + cfg.drawer_step_m)
            ch, _ = compile_move(ctx, obs, arm, goal, rot0, slow=True, allow_flip=False, what="pull")
            obs = yield ch
            p, _ = tcp_now(ctx, obs, arm)
            g = grip_value(ctx, obs, arm)
            if cfg.is_empty(g):
                raise SkillFailure("slipped", f"the handle slipped out of the {arm} gripper after {pulled * 100:.0f} cm",
                                   pulled_m=round(pulled, 3))
            new = float((p - T0) @ n)
            stall = stall + 1 if new - pulled < 0.005 else 0
            pulled = max(pulled, new)
            hist.append(round(pulled, 3))
            if stall >= cfg.door_stall_iters:
                raise SkillFailure("blocked" if pulled < 0.02 else "no_progress",
                                   f"the handle does not move when pulled straight out (moved {pulled * 100:.0f} cm)",
                                   pulled_m=round(pulled, 3))
            if pulled >= R["pull_m"] - 0.01:
                break
        final_rot = rot0
    else:
        d, a = geo["d"], geo["a"]
        e = float((T0 - R["p"]) @ n) + float(geo.get("plane_offset_m", 0.0))     # 夹爪中心在门面前多远（门面 = 深度拟合平面）
        A = T0 - n * e                                             # 夹爪中心在门面上的投影
        r = geo["r"]

        def hinge(rr):
            return A + d * rr

        def sign_for(H):
            v0 = T0 - H
            test = axis_angle(a, 0.05) @ v0 - v0
            return 1.0 if test @ n > 0 else -1.0

        s = sign_for(hinge(r))
        theta_act, best, stall = 0.0, 0.0, 0
        rot = rot0
        for it in range(cfg.door_max_iters):
            H = hinge(r)
            th_cmd = min(target + math.radians(5), theta_act + math.radians(cfg.door_step_deg))
            Rm = axis_angle(a, s * th_cmd)
            goal = H + Rm @ (T0 - H)
            rot = Rm @ rot0
            try:
                ch, _ = compile_move(ctx, obs, arm, goal, rot, slow=True, allow_flip=False, what="pull along the arc")
            except SkillFailure as ex:
                raise SkillFailure("ik_unreachable", f"pulling the door: the {arm} arm cannot follow the arc beyond about "
                                   f"{math.degrees(theta_act):.0f} deg from here", angle_deg=round(math.degrees(theta_act), 1),
                                   detail=ex.message)
            obs = yield ch
            p, _ = tcp_now(ctx, obs, arm)
            g = grip_value(ctx, obs, arm)
            # 用手实际走到哪修正半径：|p − H(r)| = |T0 − H(r)|，H 在 A + r·d 上 → r = (|p'|² − e²) / (2 p'·d)，p' = p − A 去掉沿轴分量
            pp = p - A
            pp = pp - (pp @ a) * a
            den = 2 * float(pp @ d)
            if den > 0.02:
                r_new = (float(pp @ pp) - e * e) / den
                lo, hi = cfg.door_radius_range_m
                if lo <= r_new <= hi:
                    r = 0.5 * r + 0.5 * r_new
            H = hinge(r)
            theta_act = s * _signed_angle(T0 - H, p - H, a)
            hist.append({"cmd_deg": round(math.degrees(th_cmd), 1), "est_deg": round(math.degrees(theta_act), 1),
                         "r": round(r, 3), "grip": round(g, 3)})
            if cfg.is_empty(g):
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
        final_rot = rot
    obs = yield set_grip(ctx, obs, arm, cfg.gripper_open)
    p, _ = tcp_now(ctx, obs, arm)
    back = p - final_rot[:, 2] * cfg.retreat_m
    try:
        ch, _ = compile_move(ctx, obs, arm, back, final_rot, slow=True, allow_flip=False, what="back off")
        obs = yield ch
    except SkillFailure:
        pass                                                         # 退不出去不算技能失败：手已松开
    # 不报门的角度（技能不判成功），只报手做了多少步
    return {"pull_steps": len(hist), "radius_estimate_m": round(geo.get("r", 0.0), 3) if R["direction"] != "pull" else None,
            "normal_source": geo["normal_source"], "radius_source": geo.get("radius_source")}


# ---------------------------------------------------------------------- push_cart
def skill_push_cart(ctx, R: dict):
    """push_cart：手里握着车把（至少一只手合着、没合空），底盘和手臂一起走到目标（先转向、再直走、最后转到终点朝向；
    每段按定位闭环）。途中车被挡（底盘走不动）或手松了 → 失败。"""
    cfg = ctx.cfg
    goal = R["goal_world"]
    obs = yield
    holding = [a for a in ARMS if not cfg.is_open(grip_value(ctx, obs, a)) and not cfg.is_empty(grip_value(ctx, obs, a))]
    if not holding:
        raise SkillFailure("not_holding", "push_cart needs the cart handle grasped first (no gripper is holding anything)")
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
            return {"iterations": it, "remaining_m": round(dist, 3)}
        heading = math.atan2(dy, dx)
        if dist >= cfg.cart_tol_m and abs(_wrap(heading - yaw)) > math.radians(cfg.cart_tol_deg):
            dyaw = _clip(_wrap(heading - yaw), math.radians(cfg.cart_step_deg))
            delta = [0.0, 0.0, dyaw]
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
        for a in holding:
            if cfg.is_empty(grip_value(ctx, obs, a)) or cfg.is_open(grip_value(ctx, obs, a)):
                raise SkillFailure("slipped", f"the {a} gripper lost the cart handle")
    raise SkillFailure("no_progress", "push_cart did not reach the goal within its step budget")


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _clip(v, m):
    return max(-m, min(m, v))


GENERATORS: dict[str, Callable] = {
    "grasp": skill_grasp, "place": skill_place, "open_articulated": skill_open_articulated, "look_at": skill_look_at,
    "push_cart": skill_push_cart, "release": skill_release, "retract": skill_retract,
}


# ====================================================================== 决策时：参数 → 解析好的参数
def resolve(ctx, obs, name: str, args: Any) -> dict:
    """模型给的参数在“它看到的那一帧”上解析成 base_link 量（像素反投影、门几何）。不合法 / 没深度 → SkillFailure。"""
    if name not in GENERATORS:
        raise SkillFailure("invalid_args", f"unknown skill {name!r}")
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise SkillFailure("invalid_args", f"{name} arguments must be an object")
    allowed = ALLOWED_ARGS[name]
    extra = set(args) - allowed
    if extra:
        raise SkillFailure("invalid_args", f"{name} does not accept {sorted(extra)}; allowed: {sorted(allowed)}")
    cfg = ctx.cfg
    if name == "grasp":
        pt = resolve_point(ctx, obs, args.get("point"), "point")
        p = pt["p"]
        arm = _arm(args.get("arm"), "left" if p[1] > 0 else "right")
        ap = args.get("approach", "top")
        z = _approach_vec(ap, p)
        rot = grasp_rotation(z, p, _num(args.get("finger_yaw_deg", 0.0), "finger_yaw_deg"), args.get("fingers", "horizontal"))
        ins = _num(args.get("insert_m", cfg.grasp_insert_m), "insert_m")
        if not -0.05 <= ins <= 0.08:
            raise SkillFailure("invalid_args", "insert_m must be within [-0.05, 0.08] m")
        return {"arm": arm, "p": p, "tcp": p + rot[:, 2] * ins, "rot": rot, "yaw_given": "finger_yaw_deg" in args,
                "approach_name": ap if isinstance(ap, str) else "vector", "_point": pt}
    if name == "place":
        pt = resolve_point(ctx, obs, args.get("point"), "point")
        h = _num(args.get("release_height_m", 0.08), "release_height_m")
        if not 0.0 <= h <= 0.4:
            raise SkillFailure("invalid_args", "release_height_m must be within [0, 0.4] m")
        arm = _arm(args.get("arm"), _holding_arm(ctx, obs) or ("left" if pt["p"][1] > 0 else "right"))
        return {"arm": arm, "p": pt["p"], "release_height_m": h, "_point": pt}
    if name == "open_articulated":
        direction = args.get("direction")
        if direction not in ("left", "right", "up", "down", "pull"):
            raise SkillFailure("invalid_args", "direction must be left, right, up, down or pull")
        pt = resolve_point(ctx, obs, args.get("handle"), "handle")
        arm = _arm(args.get("arm"), "left" if pt["p"][1] > 0 else "right")
        tdeg = _num(args.get("target_deg", 90.0), "target_deg")
        if not 5 <= tdeg <= 120:
            raise SkillFailure("invalid_args", "target_deg must be within [5, 120]")
        pull_m = _num(args.get("pull_m", 0.25), "pull_m")
        geo = door_geometry(ctx, obs, pt, direction)
        return {"arm": arm, "p": pt["p"], "direction": direction, "target_deg": tdeg, "pull_m": pull_m, "door": geo,
                "_point": pt}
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
    if name == "push_cart":
        if "goal" not in args:
            raise SkillFailure("invalid_args", "push_cart needs goal (a place name or [forward_m, left_m, yaw_rad])")
        try:
            gw, label = ctx.resolve_goal(args["goal"])
        except SkillFailure:
            raise
        except Exception as e:                                  # 导航模块的 ContractError 等
            raise SkillFailure("invalid_args", f"push_cart goal: {e}")
        return {"goal_world": gw, "goal_label": label}
    if name in ("release", "retract"):
        a = args.get("arm", "both")
        if a not in ("left", "right", "both"):
            raise SkillFailure("invalid_args", "arm must be left, right or both")
        return {"arm": a}
    raise SkillFailure("invalid_args", name)


ALLOWED_ARGS = {
    "grasp": {"arm", "point", "approach", "finger_yaw_deg", "fingers", "insert_m"},
    "place": {"arm", "point", "release_height_m"},
    "open_articulated": {"arm", "handle", "direction", "target_deg", "pull_m"},
    "look_at": {"point", "yaw_deg"},
    "push_cart": {"goal"},
    "release": {"arm"},
    "retract": {"arm"},
}


def _holding_arm(ctx, obs) -> Optional[str]:
    for a in ARMS:
        g = grip_value(ctx, obs, a)
        if not ctx.cfg.is_open(g) and not ctx.cfg.is_empty(g):
            return a
    return None


def public(resolved: dict) -> dict:
    """解析结果里能写日志 / 给模型看的部分（去掉相机对象、深度图）。"""
    out = {}
    for k, v in resolved.items():
        if k.startswith("_") and k != "_point":
            continue
        if k == "_point":
            out["point_resolution"] = {kk: (vv.round(4).tolist() if isinstance(vv, np.ndarray) else vv)
                                       for kk, vv in v.items() if not kk.startswith("_")}
        elif k == "door":
            out["door_estimate"] = {kk: (vv.round(3).tolist() if isinstance(vv, np.ndarray) else
                                         (round(vv, 3) if isinstance(vv, float) else vv)) for kk, vv in v.items()}
        elif isinstance(v, np.ndarray):
            out[k] = v.round(4).tolist()
        else:
            out[k] = v
    return out


class SkillJob:
    """一次技能调用：生成器驱动，next_chunk(obs) 给下一块动作，结束后 result 有 status / reason。"""

    def __init__(self, name: str, ctx, resolved: dict, args: dict, gt_used: Optional[list] = None):
        self.name, self.ctx, self.resolved, self.args = name, ctx, resolved, args
        self.gt_used = gt_used or []
        self.gen = GENERATORS[name](ctx, resolved)
        self.started = False
        self.done = False
        self.result: Optional[dict] = None
        self.chunks = 0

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


def _clean(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            v = v.round(4).tolist()
        elif isinstance(v, (np.floating,)):
            v = float(v)
        out[k] = v
    return out

