"""腿式机器人（G1）的 navigate_to：不在这里规划路径，把目标交给运行器自己的导航。

G1 运行器（maxinsights_sim_self tools/g1/run_episode.py）收到 base_goal 后闭环走到位；平移超过 0.6 m 时 Agent2FootAct 的桥改发
nav_goal，运行器按场景碰撞体做 A* 绕障（骨盆离障碍至少 0.36 m）。桥在动作块里看到 wheels POSE_DELTA（相对块开始时的骨盆位姿）
就把最后一行当目标发出去，一直保持到运行器报 goal_done（或超时 / 被挡），才再要下一块。

所以这里每一“跳”只发一个 POSE_DELTA 块，下一次被调用时按定位（真值文件里的骨盆位姿，等价于 G2 的底盘定位）看到没到：
  到了（位置差 ≤ tol_m，给了朝向时朝向差 ≤ tol_deg） → arrived
  没到、这一跳几乎没动（< min_progress_m） → failed blocked（被挡 / 找不到路）
  没到、跳数用完 → failed not_reached
  否则按剩余误差再发一跳
没给终点朝向时：远处目标（> face_travel_m）到了以后面朝行进方向，近处保持现在的朝向。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from .sources import relative, wrap


@dataclass
class LeggedNavParams:
    tol_m: float = 0.15
    tol_deg: float = 12.0
    max_hops: int = 4
    min_progress_m: float = 0.05
    face_travel_m: float = 0.5
    hop_hold_s: float = 0.4        # 每跳动作块的长度（桥只用它带出 base_goal，之后自己保持到 goal_done）


def goal_yaw(pose: Sequence[float], goal: Sequence[Optional[float]], p: LeggedNavParams) -> float:
    gx, gy, gyaw = goal
    if gyaw is not None:
        return float(gyaw)
    dx, dy = gx - pose[0], gy - pose[1]
    if math.hypot(dx, dy) > p.face_travel_m:
        return math.atan2(dy, dx)
    return float(pose[2])


def remaining(pose: Sequence[float], goal: Sequence[Optional[float]]) -> Tuple[float, Optional[float]]:
    d = math.hypot(goal[0] - pose[0], goal[1] - pose[1])
    e = None if goal[2] is None else abs(math.degrees(wrap(goal[2] - pose[2])))
    return d, e


def decide(pose: Optional[Sequence[float]], goal: Sequence[Optional[float]], hops: int,
           hop_start: Optional[Sequence[float]], p: LeggedNavParams, fixed_yaw: Optional[float] = None,
           open_loop: Optional[Sequence[float]] = None):
    """下一步：("arrived" | "failed" | "move", POSE_DELTA 或 None, 原因)。hops = 已经发过几跳，hop_start = 上一跳出发时的位姿。
    fixed_yaw：第一跳定下来的终点朝向（没给朝向时按第一跳的行进方向，后面几跳不再变）。
    open_loop：没有定位时的相对目标（本体系 POSE_DELTA）。发一跳就交给运行器闭环走完，自己不判到没到（回合开头
    判定钩子还没写出位姿文件时用）。"""
    if open_loop is not None:
        # 开环任务没有世界系目标（goal 为 None），和有没有定位无关：发一跳就交给运行器闭环走完
        return ("move", list(open_loop), "open_loop") if hops == 0 else ("arrived", None, "open_loop")
    if pose is None:
        return "failed", None, "no_localization"
    d, e = remaining(pose, goal)
    if hops > 0 and d <= p.tol_m and (e is None or e <= p.tol_deg):
        return "arrived", None, ""
    if hops > 0 and hop_start is not None and math.hypot(pose[0] - hop_start[0], pose[1] - hop_start[1]) < p.min_progress_m \
            and abs(wrap(pose[2] - hop_start[2])) < math.radians(3.0):
        return "failed", None, "blocked"
    if hops >= p.max_hops:
        return "failed", None, "not_reached"
    yaw = fixed_yaw if fixed_yaw is not None else goal_yaw(pose, goal, p)
    return "move", list(relative(pose, (goal[0], goal[1], yaw))), ""
