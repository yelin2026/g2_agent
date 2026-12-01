"""技能用的手臂规划（照参考解 tools/kosmo/g2m/orange_ik.py 的做法，逆解换成 Agent2Act 自己的数值逆解，肘部位置用
navigation/arm_fk.py 的 URDF FK）。只用机器人本体模型，不读场景真值。

参考解从仿真里学到的两条约束（2026-11-25 K02 本地 L0、2026-12-01 K01 技能参考解）：
  1. 逆解不管自碰撞。从收手 / 开局姿态连续求解，伸到身前时常落到“肘部内收”的分支，仿真里肘部顶到躯干、肩部 2 号关节卡住，
     手差 9–12 cm。→ 每个逆解点都要求肘部（arm_*_link4）离躯干中线 ≥ elbow_min_y，关节离限位留余量。
  2. 末端闭环 / 局部逆解跟不上大幅转腕（收手 → 手指朝下）。→ 目标位姿用多组随机初值求解、按约束挑分支，
     从目标沿直线反解回预抓取点（2 cm / 6° 一步，上一步解作初值），整条关节轨迹预先解好再按关节执行；
     进入点从当前姿态关节插值过去（途中也查肘部）。
"""
from __future__ import annotations

import math
import random
from typing import Callable, Optional, Sequence

import numpy as np

from .geometry import end_pose_for_tcp, rotation_angle


class PlanError(Exception):
    pass


class ArmPlanner:
    """ik(end_pose7, q14, side) -> q14（不收敛抛异常）；elbow(q14, side) -> 肘部在 base_link 的 y；
    limits：14 个关节的 [lo, hi]；tcp_offset：每侧夹爪中心在末端连杆系的偏移。"""

    def __init__(self, ik: Callable, elbow: Callable, limits: Sequence, tcp_offset: dict, n_arm: int = 7,
                 tcp_z: Optional[Callable] = None,
                 elbow_min_y: float = 0.17, joint_margin: float = 0.05, extra_margin: Optional[dict] = None,
                 rng_seed: int = 0):
        self.ik, self.elbow, self.limits = ik, elbow, [tuple(l) for l in limits]
        self.tcp_z = tcp_z                                  # (q14, side) -> 夹爪中心高度（base_link z），查关节插值途中下探
        self.tcp_offset, self.n = tcp_offset, n_arm
        self.elbow_min_y, self.joint_margin = elbow_min_y, joint_margin
        self.extra_margin = {int(k): float(v) for k, v in (extra_margin or {}).items()}
        self.rng = random.Random(rng_seed)

    def sl(self, side):
        return slice(0, self.n) if side == "left" else slice(self.n, 2 * self.n)

    def violation(self, q, side, elbow_slack=0.0) -> Optional[str]:
        s = self.sl(side)
        for j, (v, (lo, hi)) in enumerate(zip(q[s], self.limits[s])):
            m = max(self.joint_margin, self.extra_margin.get(j, 0.0))
            if v - lo < m or hi - v < m:
                return f"joint{j + 1}={v:.3f} near limit [{lo:.3f}, {hi:.3f}]"
        y = self.elbow(q, side)
        if y is not None:
            out = y if side == "left" else -y               # 肘部往外为正
            if out < self.elbow_min_y - elbow_slack:
                return f"elbow tucked in (|y| {abs(y):.3f} m < {self.elbow_min_y})"
        return None

    def solve(self, tcp, rot, seed, side):
        try:
            q = list(self.ik(end_pose_for_tcp(tcp, rot, self.tcp_offset[side]), list(seed), side))
        except Exception as e:
            raise PlanError(f"IK: {e}"[:200])
        bad = self.violation(q, side)
        if bad:
            raise PlanError(bad)
        return q

    def march(self, q0, p0, R0, p1, R1, side, step=0.02, step_deg=6.0) -> list:
        """直线 p0 → p1（姿态球面插值 R0 → R1），每步用上一步的解作初值。返回关节点列（不含 q0）。"""
        from .library import slerp
        n = max(1, math.ceil(float(np.linalg.norm(np.asarray(p1) - np.asarray(p0))) / step),
                math.ceil(math.degrees(rotation_angle(R0, R1)) / step_deg))
        q, out = list(q0), []
        for k in range(1, n + 1):
            f = k / n
            try:
                q = self.solve(np.asarray(p0) + f * (np.asarray(p1) - np.asarray(p0)), slerp(R0, R1, f), q, side)
            except PlanError as e:
                raise PlanError(f"step {k}/{n}: {e}")
            out.append(q)
        return out

    def chain(self, q0, pts, rot, side) -> list:
        out, q = [], list(q0)
        for a, b in zip(pts[:-1], pts[1:]):
            seg = self.march(q, a, rot, b, rot, side)
            out += seg
            q = seg[-1]
        return out

    def interp(self, q0, q1, side, max_dq=0.06) -> list:
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        n = max(1, math.ceil(float(np.abs(q1 - q0).max()) / max_dq))
        out = [list(q0 + (q1 - q0) * k / n) for k in range(1, n + 1)]
        floor = None
        if self.tcp_z is not None:
            z0, z1 = self.tcp_z(list(q0), side), self.tcp_z(list(q1), side)
            if z0 is not None and z1 is not None:
                floor = min(z0, z1) - 0.02
        for q in out:
            y = self.elbow(q, side)
            if y is not None and (y if side == "left" else -y) < self.elbow_min_y - 0.05:   # 途中放宽 5 cm
                raise PlanError(f"elbow tucked in during the joint move (|y| {abs(y):.3f} m)")
            if floor is not None:
                z = self.tcp_z(q, side)
                # 关节插值途中手不能比起点、终点都低（12-01 K02：从导航收手姿态插值到预抓取，手掠过台面高度撞了台面）
                if z is not None and z < floor:
                    raise PlanError(f"hand dips to z {z:.3f} m during the joint move (floor {floor:.3f})")
        return out

    def entry(self, home, q_target, cur_tcp, cur_rot, lift_to_z, side) -> list:
        """从当前姿态进到 q_target：先试直接关节插值；途中下探 / 肘部内收就先把手竖直抬到 lift_to_z 再插值。"""
        try:
            return self.interp(home, q_target, side)
        except PlanError as first:
            if cur_tcp[2] >= lift_to_z - 0.01:
                raise
            up = self.march(home, cur_tcp, cur_rot, np.array([cur_tcp[0], cur_tcp[1], lift_to_z]), cur_rot, side)
            try:
                return up + self.interp(up[-1], q_target, side)
            except PlanError as e:
                raise PlanError(f"{first}; after lifting: {e}")

    def branches(self, g, rot, back_pts, home, side, n=60) -> list:
        """目标 g 的逆解分支：随机初值求解，留下满足约束、且能沿 back_pts（g → 预抓取 …）连续解出的。
        每个是 [back_pts[-1] → … → g] 的关节点列，按进入点离 home 的最大关节距离从近到远。"""
        s = self.sl(side)
        seeds = [list(home)]
        for _ in range(n):
            q = list(home)
            q[s] = [self.rng.uniform(lo + 0.05, hi - 0.05) for lo, hi in self.limits[s]]
            seeds.append(q)
        out, seen = [], set()
        for seed in seeds:
            try:
                q = self.solve(g, rot, seed, side)
            except PlanError:
                continue
            key = tuple(round(v, 1) for v in q[s])
            if key in seen:
                continue
            seen.add(key)
            try:
                seg = self.chain(q, [g] + list(back_pts), rot, side)
            except PlanError:
                continue
            path = ([q] + seg)[::-1]
            cost = max(abs(a - b) for a, b in zip(path[0][s], list(home)[s]))
            out.append((cost, path))
        out.sort(key=lambda c: c[0])
        return [p for _, p in out]
