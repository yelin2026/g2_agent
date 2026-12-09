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


def position_miss(tcp_pos: Callable, home: Sequence[float], side: str, target, limits: Sequence, n_arm: int = 7,
                  seeds: int = 12, iters: int = 60, tol: float = 0.02, rng: Optional[random.Random] = None) -> float:
    """夹爪中心能离 target 多近（米）：只看位置、不管姿态的逆解（阻尼最小二乘 + 数值雅可比，关节限位内，多初值）。
    姿态逆解有解的必要条件是位置到得了，所以这里离得远（> 偏移 + 容差）时，任何转角 / 初值的完整规划都必然失败
    （12-04：昨天 r3 的 126 次 ik_unreachable 里 118 次是“每个转角都 0 个候选构型”，平均要搜满约 65 s 才判出来）。
    tcp_pos(q14, side) -> 夹爪中心 xyz（base_link）；到 tol 以内就提前返回。"""
    rng = rng or random.Random(0)
    s = slice(0, n_arm) if side == "left" else slice(n_arm, 2 * n_arm)
    lo = np.array([l[0] for l in limits[s]], float)
    hi = np.array([l[1] for l in limits[s]], float)
    p = np.asarray(target, float)
    q14 = np.array(home, float)
    best = float("inf")
    for k in range(seeds + 1):
        q = q14[s].copy() if k == 0 else np.array([rng.uniform(a + 0.05, b - 0.05) for a, b in zip(lo, hi)])
        for _ in range(iters):
            full = q14.copy(); full[s] = q
            x = np.asarray(tcp_pos(list(full), side), float)
            e = p - x
            err = float(np.linalg.norm(e))
            best = min(best, err)
            if err < tol:
                return best
            J = np.zeros((3, n_arm))
            for i in range(n_arm):
                f2 = full.copy(); f2[s.start + i] += 1e-4
                J[:, i] = (np.asarray(tcp_pos(list(f2), side), float) - x) / 1e-4
            dq = J.T @ np.linalg.solve(J @ J.T + 0.0025 * np.eye(3), e)
            q = np.clip(q + np.clip(dq, -0.3, 0.3), lo, hi)
    return best


class ArmPlanner:
    """ik(end_pose7, q14, side) -> q14（不收敛抛异常）；elbow(q14, side) -> 肘部在 base_link 的 y；
    limits：14 个关节的 [lo, hi]；tcp_offset：每侧夹爪中心在末端连杆系的偏移。"""

    def __init__(self, ik: Callable, elbow: Callable, limits: Sequence, tcp_offset: dict, n_arm: int = 7,
                 tcp_z: Optional[Callable] = None,
                 elbow_min_y: float = 0.17, joint_margin: float = 0.05, extra_margin: Optional[dict] = None,
                 rng_seed: int = 0):
        self.ik, self.elbow, self.limits = ik, elbow, [tuple(l) for l in limits]
        self.tcp_z = tcp_z                                  # (q14, side) -> 夹爪中心高度（base_link z），查关节插值途中下探
        self.tcp_pos: Optional[Callable] = None             # (q14, side) -> 夹爪中心 xyz：reach 快速失败的位置逆解用
        # free_path(home14, q_target14) -> 行：避障的“进入”段（cuRobo + 深度障碍，tools/skills/a2a_skill_serve.py free_path）；
        # 给了就先用它，候选都不行再退回自己的关节插值 / 先抬手（entry）
        self.free_path: Optional[Callable] = None
        self.free_path_tries = 6
        self.tcp_offset, self.n = tcp_offset, n_arm
        self.elbow_min_y, self.joint_margin = elbow_min_y, joint_margin
        self.extra_margin = {int(k): float(v) for k, v in (extra_margin or {}).items()}
        self.rng = random.Random(rng_seed)
        # quick_ik(end_pose7, q14, side) -> q14：随机初值用的“快”逆解（12-06：Agent2Act 数值逆解解不出时会从扰动初值再重启 3 次，
        # 一次失败 ~0.25 s；随机初值本来就有 60 个，重启是重复搜索。不重启时一个转角的 61 个初值 15.9 → 3.9 s（解不出），
        # 解出的分支数 18–30 → 19–21）。没给就和 ik 一样。当前姿态那个初值、直线反解的每一步仍用 ik
        self.quick_ik: Optional[Callable] = None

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

    def solve(self, tcp, rot, seed, side, quick=False):
        ik = self.quick_ik if quick and self.quick_ik is not None else self.ik
        try:
            q = list(ik(end_pose_for_tcp(tcp, rot, self.tcp_offset[side]), list(seed), side))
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

    def interp(self, q0, q1, side, max_dq=0.06, floor_z=None) -> list:
        """关节插值。floor_z：手途中不能低于的绝对高度上限（给了时下探门限取 min(端点 − 2 cm, floor_z)：
        离台面还很远的小下探不算，12-02 K02 L0/L1 手在 0.94 m 下探 1–5 mm 就判不过，台面在 0.79 m）。"""
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        n = max(1, math.ceil(float(np.abs(q1 - q0).max()) / max_dq))
        out = [list(q0 + (q1 - q0) * k / n) for k in range(1, n + 1)]
        floor = None
        if self.tcp_z is not None:
            z0, z1 = self.tcp_z(list(q0), side), self.tcp_z(list(q1), side)
            if z0 is not None and z1 is not None:
                floor = min(z0, z1) - 0.02
                if floor_z is not None:
                    floor = min(floor, floor_z)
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

    def entry(self, home, q_target, cur_tcp, cur_rot, lift_to_z, side, extra_lift=0.05, floor_z=None) -> list:
        """从当前姿态进到 q_target：先试直接关节插值；途中下探 / 肘部内收就先把手竖直抬起再插值
        （抬到 lift_to_z；手已经比它高时再往上抬 extra_lift。12-02 K02 L1：手已在高处、插值只下探 0–6 mm 就判不过，没有退路）。"""
        try:
            return self.interp(home, q_target, side, floor_z=floor_z)
        except PlanError as first:
            top = max(lift_to_z, cur_tcp[2] + extra_lift)
            try:
                up = self.march(home, cur_tcp, cur_rot, np.array([cur_tcp[0], cur_tcp[1], top]), cur_rot, side)
            except PlanError as e:
                raise PlanError(f"{first}; lifting first: {e}")
            try:
                return up + self.interp(up[-1], q_target, side, floor_z=floor_z)
            except PlanError as e:
                raise PlanError(f"{first}; after lifting: {e}")

    def plan_poses(self, poses, anchor, home, side, cur_tcp, cur_rot, lift_to_z, n=60, floor_z=None, floors=None) -> dict:
        """一串原子操作的联合规划（MoveIt Task Constructor 式；K02 参考解的推广）：poses = [(夹爪中心, 姿态), …] 依次经过。
        在 anchor（最受约束的那个位姿，一般是接触点）上多初值求解，往前反解到 poses[0]、往后正解到最后，整串都满足约束
        （肘部朝外、关节余量）的分支里，按 poses[0] 离 home 的关节距离从近到远试“从当前姿态进入”。
        floors：进入时下探门限按顺序试（如 [None（严格）, 放宽的高度]），所有分支先试第一档、都不行再试下一档；逆解和整串
        反解只做一遍（12-02 提速：原来严格 / 放宽各算一遍）。返回 {"entry", "segments", "cost", "tier": 用的是第几档}。"""
        s = self.sl(side)
        seeds = [list(home)]
        for _ in range(n):
            q = list(home)
            q[s] = [self.rng.uniform(lo + 0.05, hi - 0.05) for lo, hi in self.limits[s]]
            seeds.append(q)
        pa, Ra = poses[anchor]
        cands, seen, errs = [], set(), []
        # 锚点（接触点）有几个初值逆解本身解得出（不管关节余量 / 肘部约束）：reach 失败时用来判断整串可达性检查还要不要做
        # （skills/atoms.atom_reach，SKILL_IK_FASTFAIL）
        self.last_anchor_ik_ok = 0
        for si, seed in enumerate(seeds):
            try:
                qa = self.solve(pa, Ra, seed, side, quick=si > 0)
            except PlanError as e:
                if not str(e).startswith("IK:"):
                    self.last_anchor_ik_ok += 1
                errs.append(str(e)[:80])
                continue
            self.last_anchor_ik_ok += 1
            key = tuple(round(v, 1) for v in qa[s])
            if key in seen:
                continue
            seen.add(key)
            try:
                qpose = {anchor: qa}
                back = []                                   # back[m]：anchor-m → anchor-m-1
                q = qa
                for j in range(anchor, 0, -1):
                    seg = self.march(q, *poses[j], *poses[j - 1], side)
                    back.append(seg)
                    q = seg[-1]
                    qpose[j - 1] = q
                segs = [None] * (len(poses) - 1)
                for j in range(anchor):                     # 反解段倒过来 = poses[j] → poses[j+1]
                    seg = back[anchor - 1 - j]
                    segs[j] = list(reversed(seg))[1:] + [qpose[j + 1]]
                q = qa
                for j in range(anchor, len(poses) - 1):
                    seg = self.march(q, *poses[j], *poses[j + 1], side)
                    segs[j] = seg
                    q = seg[-1]
            except PlanError as e:
                errs.append(str(e)[:80])
                continue
            cost = max(abs(a - b) for a, b in zip(qpose[0][s], list(home)[s]))
            cands.append((cost, qpose[0], segs))
        cands.sort(key=lambda c: c[0])
        if self.free_path is not None:
            for cost, q0, segs in cands[:self.free_path_tries]:
                try:
                    entry = self.free_path(home, q0)
                except PlanError as e:
                    errs.append(f"cuRobo: {e}"[:80])
                    continue
                return {"entry": entry, "segments": segs, "cost": cost, "tier": 0, "entry_planner": "curobo"}
        for ti, fz in enumerate(floors if floors is not None else [floor_z]):
            for cost, q0, segs in cands:
                try:
                    entry = self.entry(home, q0, cur_tcp, cur_rot, lift_to_z, side, floor_z=fz)
                except PlanError as e:
                    errs.append(str(e)[:80])
                    continue
                return {"entry": entry, "segments": segs, "cost": cost, "tier": ti,
                        "entry_planner": "own" if self.free_path is None else "own_fallback"}
        raise PlanError(f"{len(cands)} candidate arm configurations, none works for the whole sequence"
                        + (f" ({errs[-1]})" if errs else ""))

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
        for si, seed in enumerate(seeds):
            try:
                q = self.solve(g, rot, seed, side, quick=si > 0)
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
