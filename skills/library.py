"""A 轨（技能轨）原子操作的共用部件：参数解析（像素 / base_link 点）、末端直线移动、到位 / 夹爪检查、门面几何（深度图）。
原子操作本身在 skills/atoms.py（2026-12-02 起技能 = 原子操作，任务 = 原子操作的组合）。技能只负责“怎么动”；“动哪里、往哪动、站在哪、做成没有”由模型决定（docs/three_track_eval.md）。

设计原则（BMK 三轨测评设计 · A 轨）：
  1. 参数由模型给，技能不读真值：目标点来自模型给的图像点（+ 同一帧深度图反投影）或 base_link 坐标；门的法向、转轴半径都从
     传感器（深度图、手臂实际走到哪）估计。真值只在诊断层 D2 显式替换某个参数时进来（skills/oracle.py），并记进日志。
  2. 技能会失败、并如实返回原因（逆解不收敛、合空、拉不动、滑脱、被挡……），但不告诉模型该怎么改。
  3. 技能不判成功：执行完只说“执行完了”，门开到多少、东西在不在车里由模型看图判断；最终成败仍由判定卡离线判。
  4. 技能集对所有模型相同；每次调用记进 skill_log.jsonl（调用次数、失败次数、耗时），报告里列出。

原子操作是生成器：每 `obs = yield <动作块>` 一次，仿真执行完这块、回来下一帧观测；正常结束返回 (细节, 观测)，
失败 `raise SkillFailure(原因, 说明)`。动作块由 ctx（启动器里的 Agent2Act 适配）生成，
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
    # 侧向接近竖直面（门把手）时：模型像素附近这么大的范围里离相机最近的表面当抓点（把手正面）；
    # 模型像素稍微点偏、深度落到杆后面的门板上（深 2–3 cm）时夹爪伸太深、手指顶门板滑脱（12-04 K01 子测试 T3 / T5）
    front_snap_m: float = 0.015
    front_snap_max_m: float = 0.04     # 近处的面比原来的点近这么多以上就不吸（多半是别的东西挡在前面）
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
    # 另一只手拿着东西时，空手收到导航姿态（tools/nav/a2a_nav_serve.py NAV_TUCK，两臂都在底盘投影里）：收回姿态的左手在身前
    # 0.62 m，带东西导航的外形半径到 0.80 m，找不到路（12-02 K02 L0/L2 no_path、L3 被挡）
    carry_free_arm_joints: dict = field(default_factory=lambda: {
        "left": [2.699052, -1.449331, -1.483798, -1.905969, -1.657605, -0.121615, -1.239675],
        "right": [-2.699002, -1.448731, 1.483238, -1.905969, 1.657993, -0.122322, 1.239733]})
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
    # reach 规划并行（12-06）：各个候选（转角 × 偏移）在 fork 出的子进程里同时解，每个候选用的随机初值和串行时完全一样
    # （父进程按串行顺序给每个候选切好随机数状态）。逆解是 Agent2Act 的纯 Python 数值解，解不出时一次 ~70 s 搜满预算
    # （12-05 商超 56 回合：87 次、占技能墙钟 22%）。环境变量 SKILL_PLAN_WORKERS 覆盖；<= 1 = 串行（原来的做法）
    plan_workers: int = 6
    # 随机初值的逆解不做内部扰动重启（Agent2Act NumericalIK.restarts 缺省 3）；-1 = 和原来一样重启（skills/planner.quick_ik）
    plan_seed_ik_restarts: int = 0
    via_above_m: float = 0.08          # 预抓取点上方再加的进入点
    contact_tol_m: float = 0.07        # 最后贴上物体 / 把手那一步允许差多少（接触是正常的）
    door_elbow_min_y: float = 0.08     # 水平接近（开门抓把手、侧抓）时肘部离躯干中线的下限（17 cm 时 K01 5 个布局都解不出）
    joint_row_s: float = 0.10          # 关节插值点（每点每关节 ≤ 0.06 rad）之间的时间
    cart_row_s: float = 0.35           # 直线反解点（2 cm / 6°）之间的时间
    lift_row_s: float = 0.5            # 拿着东西抬起时更慢（12-01 K02 L0/L1 抬起时橘子滑脱）
    entry_floor_above_m: float = 0.06  # 进入抓取时关节插值途中，手至少比抓取点高多少（再往上的小下探不算）
    entry_floor_side_below_m: float = 0.06   # 侧向接近（门把手）放宽时，进入途中手可以比最低位姿低多少（12-02 K01 5/5 卡在这里）
    retract_lift_m: float = 0.05       # 空手收回前先竖直抬多少
    retract_tol_rad: float = 0.25      # 收回后关节离收回姿态超过这么多 = 被挡（没收回来）
    grasp_hold_s: float = 1.0          # 合爪后再保持多久才抬
    # 规则 2：候选只在模型给的点 / 方向附近展开（写进技能说明，所有模型相同）。敏感性检查：点偏 5 cm 必须失败
    cand_yaw_step_deg: float = 15.0    # 从上往下、没给两指朝向：0–165° 每 15°
    cand_yaw_span_deg: float = 30.0    # 给了朝向或侧向接近：只在 ±30° 内
    cand_offsets_m: tuple = (0.01, 0.02)   # 模型给的点本身都解不出时，垂直接近方向的平面里再试 ±1、±2 cm
    cand_offset_seeds: int = 12
    cand_offset_yaw_step_deg: float = 45.0
    # 规划提速（12-02：解不出时一次要 1–12 分钟）：总预算；已有严格档的解后再试其他转角的时长
    plan_budget_s: float = 60.0
    # 快速失败（12-04）：完整规划前先查整串每个位置“只看位置”能不能到；离可达空间超过这个距离就直接判 ik_unreachable。
    # 要大于候选偏移（cand_offsets_m 最大 2 cm）+ 逆解容差，结果才和搜满预算一样；0 = 关
    reach_fast_fail_miss_m: float = 0.05
    carry_yaw_span_deg: float = 90.0   # 拿着东西 reach（保持姿态）时绕竖直轴的候选范围（每 cand_yaw_step_deg）
    arc_max_consecutive_failures: int = 3
    insert_pre_m: float = 0.05         # insert：先在插入口外多远对准（genie PlaceConfig.pre_insert_offset 常用 0.02–0.1）
    insert_depth_m: float = 0.03       # 缺省插过插入口多深
    insert_row_s: float = 0.6          # 插入段每个反解点之间的时间（慢）
    insert_tol_m: float = 0.01         # 插到离指令深度差多少以内算插到位
    give_poll_s: float = 0.5           # give：等人接时每次观察的间隔
    give_pull_m: float = 0.015         # 手被拉离指令位置超过这么多 = 对方抓住了
    give_grip_change: float = 0.05     # 或者夹爪开合变了这么多
    # set_posture（G2 body 关节 1–3：小腿 0.36 m、大腿 0.38 m，URDF G2_crsB_90D）
    posture_hip_base_m: float = 0.144
    posture_leg_m: float = 0.74
    posture_normal_a: float = 0.85     # 缺省姿态 [-0.85, 1.7, -0.85, 0, 0]
    posture_speed_rad_s: float = 0.6
    posture_tol_rad: float = 0.1   # pull_arc 圆弧上连续几个点解不出才停（genie OpenConfig 同值）
    plan_good_enough_s: float = 8.0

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


def snap_to_front(ctx, pt) -> Optional[dict]:
    """侧向接近竖直面时把模型给的像素点吸到附近（front_snap_m 内）离相机最近的表面：沿同一条像素射线取那个深度。
    只用这一帧深度，不读真值；范围在“模型点附近 1–2 cm”之内（规则 2）。不用吸 / 吸不了返回 None。"""
    if pt.get("form") != "pixel" or pt.get("_cam") is None or pt.get("_depth") is None:
        return None
    cam, depth, cfg = pt["_cam"], pt["_depth"], ctx.cfg
    ud, vd = pt["_uv_depth"]
    z0 = float(pt["depth_m"])
    fx_d = cam.fx * depth.width / cam.width
    r = max(2, int(math.ceil(cfg.front_snap_m * fx_d / max(z0, 0.1))))
    ui, vi = int(round(ud)), int(round(vd))
    win = depth.mm[max(0, vi - r):vi + r + 1, max(0, ui - r):ui + r + 1]
    good = win[(win > 0) & (win < 65535)]
    if good.size < 4:
        return None
    zn = float(np.percentile(good, 5)) / 1000.0
    if not (0.005 <= z0 - zn <= cfg.front_snap_max_m):
        return None
    us, vs = pt["pixel_source"]
    return {"p": cam.backproject(us, vs, zn), "moved_m": round(z0 - zn, 4)}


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


# ====================================================================== 关节轨迹 / 直线移动 / 门面几何
def rows_chunks(ctx, obs, arm, rows, seconds_per_row, grip=None):
    """预先解好的关节点列 → 动作块列表（点间线性插值，每块不超过 max_chunk_steps）。"""
    return ctx.rows_chunks(obs, arm, rows, seconds_per_row, grip)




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


# ---------------------------------------------------------------------- push_cart
def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _clip(v, m):
    return max(-m, min(m, v))


# ====================================================================== 小工具
def is_holding(ctx, obs, arm) -> bool:
    """手里有没有东西 = 指令是合着的（过了开合中点）且实测没合到底。不能用“实测接近全开”判断没拿东西：夹粗的东西
    （橘子 7.4 cm、微波炉把手）时手指几乎合不拢，实测读数接近全开（12-02 K02 合爪后 -0.001 但橘子抬起来了；K01 抓住把手后
    pull_arc 误报 not_holding）。"""
    cfg = ctx.cfg
    cmd = float(ctx.issued_grippers(obs)[ARMS.index(arm)])
    closed_cmd = abs(cmd - cfg.gripper_closed) < abs(cmd - cfg.gripper_open)
    return closed_cmd and not cfg.is_empty(grip_value(ctx, obs, arm))


def _holding_arm(ctx, obs) -> Optional[str]:
    for a in ARMS:
        if is_holding(ctx, obs, a):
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


def _clean(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            v = v.round(4).tolist()
        elif isinstance(v, (np.floating,)):
            v = float(v)
        out[k] = v
    return out

