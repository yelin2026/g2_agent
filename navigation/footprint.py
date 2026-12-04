"""机器人外形（base_link 系、俯视多边形）：底盘矩形 + 伸出的手臂 + 手里拿的东西。

G2 移动版（G2_crsB_90d）底盘碰撞体 x ∈ [-0.375, 0.382]、y ∈ [-0.318, 0.318]（robot_full_body_collision.usda 量的，
2026-11-28）。手臂伸出去时外形会变大：按两只夹爪中心（真值文件 gripper_center 或运动学）和肩部连成胶囊，
手里拿着东西时再加上物体的水平尺寸。外形取所有部件的凸包。

规划用到三个量：
  inscribed  底盘内切半径（A* 先按它膨胀找路，再逐位姿检查完整外形）
  radius     外接半径（绕 base_link 原点转一圈扫过的圆，原地转身要它；找不到路时退回按它膨胀）
  points()   外形边界采样点（逐位姿查距离场）
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

CHASSIS = (-0.375, 0.382, -0.318, 0.318)      # xmin, xmax, ymin, ymax（米，base_link 系）
SHOULDERS = {"left": (0.10, 0.24), "right": (0.10, -0.24)}
HAND_R = 0.07          # 夹爪 / 手腕的水平半径
BASE_Z = 0.03          # base_link 离地高度（正运动学的 z 是 base_link 系，地图高度层是世界系）
ARM_R = 0.06           # 前臂胶囊半径


def _convex_hull(pts: np.ndarray) -> np.ndarray:
    pts = np.unique(np.round(pts, 6), axis=0)
    if len(pts) <= 2:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(tuple(p))
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(tuple(p))
    return np.array(lower[:-1] + upper[:-1])


def _circle(c, r, n=12):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], axis=1)


@dataclass
class Footprint:
    """俯视外形。padding：额外安全余量（米），加在所有部件上。"""
    chassis: Tuple[float, float, float, float] = CHASSIS
    hands: Dict[str, Tuple[float, float]] = field(default_factory=dict)       # 夹爪中心 xy（base_link 系）
    held: List[Tuple[float, float, float, float]] = field(default_factory=list)  # 手里的物体：(cx, cy, size_x, size_y)
    padding: float = 0.05
    links: Dict[str, List[Tuple[float, float]]] = field(default_factory=dict)    # 手臂各连杆 xy（正运动学，见 arm_fk.py）
    links_z: Dict[str, List[float]] = field(default_factory=dict)                # 各连杆离地高度（世界系 z）
    held_z: List[Tuple[float, float]] = field(default_factory=list)              # 手里物体的高度范围 (z0, z1)，世界系

    @classmethod
    def from_arm(cls, fk, arm: Sequence[float], body: Sequence[float], held=(), padding: float = 0.05) -> "Footprint":
        """由关节角建外形（正运动学：两条手臂所有连杆 + 夹爪中心）。
        held：[(cx, cy, size_x, size_y)] 或带高度的 [(cx, cy, size_x, size_y, cz, size_z)]（held_with_z 的格式，世界系 z）。"""
        pts = fk.arm_points(arm, body)
        links = {side: [(float(p[0]), float(p[1])) for p in P] for side, P in pts.items()}
        links_z = {side: [float(p[2]) + BASE_Z for p in P] for side, P in pts.items()}
        hands = {side: P[-1] for side, P in links.items()}
        held = list(held)
        # 第 5、6 个是高度中心和竖直尺寸（2026-11-29 前误当成 (z0, z1)：高度范围倒过来，手里的东西按全高算，
        # 拿着东西过窄处时外形总是“碰”）
        held_z = [(h[4] - h[5] / 2, h[4] + h[5] / 2) for h in held if len(h) >= 6]
        held = [tuple(h[:4]) for h in held]
        return cls(hands=hands, held=held, padding=padding, links=links, links_z=links_z,
                   held_z=held_z if len(held_z) == len(held) else [])

    @classmethod
    def from_targets(cls, tg: dict, held_ids: Iterable[str] = (), padding: float = 0.05,
                     arm_reach_min: float = 0.0) -> "Footprint":
        """由钩子真值文件（BMK_TARGET_FILE）建外形：两只夹爪中心 + 手里拿着的物体（gripper_contacts 里的可搬动物体，
        或 held_ids 指定）。arm_reach_min：夹爪离底盘前沿不到这么远时不单独算手（收在身前的手被底盘矩形包住）。"""
        hands = {}
        for side, p in (tg.get("gripper_center") or {}).items():
            hands[side] = (float(p[0]), float(p[1]))
        held = []
        ids = set(held_ids)
        movable = set(tg.get("movable") or [])
        for side, objs in (tg.get("gripper_contacts") or {}).items():
            ids.update(o for o in objs if o in movable)
        for oid in ids:
            p = (tg.get("objects") or {}).get(oid)
            s = (tg.get("objects_size") or {}).get(oid)
            if p is not None and s is not None and math.hypot(p[0], p[1]) < 1.5:
                # 6 元组：xy、水平尺寸、离地高度中心、竖直尺寸（真值文件的 z 是 base_link 系）
                held.append((float(p[0]), float(p[1]), float(s[0]), float(s[1]), float(p[2]) + BASE_Z, float(s[2])))
        fp = cls(hands=hands, held=[h[:4] for h in held], padding=padding)
        fp.held_z = [(h[4] - h[5] / 2, h[4] + h[5] / 2) for h in held]
        return fp

    def held_with_z(self) -> List[Tuple[float, ...]]:
        """手里物体：有高度时给 6 元组 (cx, cy, sx, sy, cz, sz)，否则 4 元组（给 from_arm 用）。"""
        if len(self.held_z) == len(self.held):
            return [(*h, 0.5 * (z0 + z1), z1 - z0) for h, (z0, z1) in zip(self.held, self.held_z)]
        return list(self.held)

    def upper_range(self) -> Optional[Tuple[float, float]]:
        """伸出底盘投影的部件（手臂连杆、手里的东西）占的高度范围 (z0, z1)，世界系；不知道高度时返回 None（按全高算）。"""
        x0, x1, y0, y1 = self.chassis
        zs = []
        for side, pts in self.links.items():
            zl = self.links_z.get(side)
            if not zl:
                return None
            for q, z in zip(pts, zl):
                if not (x0 + ARM_R <= q[0] <= x1 - ARM_R and y0 + ARM_R <= q[1] <= y1 - ARM_R):
                    zs += [z - ARM_R - 0.03, z + ARM_R + 0.03]
        if self.held:
            if len(self.held_z) != len(self.held):
                return None
            for z0, z1 in self.held_z:
                zs += [z0 - 0.03, z1 + 0.03]
        if not self.links and self.hands:
            return None
        return (min(zs), max(zs)) if zs else None

    def upper_parts(self) -> Optional[List[Tuple[np.ndarray, Tuple[float, float]]]]:
        """伸出底盘投影的各部件：[(边界点, (z0, z1))]，每个连杆一个圆、手里每个物体一个矩形，各自带高度范围（世界系）。
        不知道高度时返回 None（只能按二维外形全高检查）。"""
        if self.upper_range() is None and (self.held or any(self.links.values())):
            if not self.links and not self.held:
                return []
            if self.links and not self.links_z:
                return None
            if self.held and len(self.held_z) != len(self.held):
                return None
        x0, x1, y0, y1 = self.chassis
        out = []
        for side, pts in self.links.items():
            for q, z in zip(pts, self.links_z.get(side, [])):
                if not (x0 + ARM_R <= q[0] <= x1 - ARM_R and y0 + ARM_R <= q[1] <= y1 - ARM_R):
                    out.append((_circle(q, ARM_R + self.padding, 10), (z - ARM_R - 0.02, z + ARM_R + 0.02)))
        for (cx, cy, sx, sy), (z0, z1) in zip(self.held, self.held_z):
            hx, hy = sx / 2 + self.padding, sy / 2 + self.padding
            out.append((np.array([[cx - hx, cy - hy], [cx + hx, cy - hy], [cx + hx, cy + hy], [cx - hx, cy + hy],
                                  [cx, cy - hy], [cx + hx, cy], [cx, cy + hy], [cx - hx, cy]]), (z0 - 0.02, z1 + 0.02)))
        return out

    def chassis_points(self, spacing: float = 0.05) -> np.ndarray:
        x0, x1, y0, y1 = self.chassis
        nx, ny = max(2, int(math.ceil((x1 - x0) / spacing)) + 1), max(2, int(math.ceil((y1 - y0) / spacing)) + 1)
        xs, ys = np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)
        return np.concatenate([np.stack([xs, np.full(nx, y0)], 1), np.stack([xs, np.full(nx, y1)], 1),
                               np.stack([np.full(ny, x0), ys], 1), np.stack([np.full(ny, x1), ys], 1)])

    def parts(self) -> np.ndarray:
        """所有部件的边界采样点（未加 padding）。"""
        x0, x1, y0, y1 = self.chassis
        n = 9
        xs, ys = np.linspace(x0, x1, n), np.linspace(y0, y1, n)
        pts = [np.stack([xs, np.full(n, y0)], 1), np.stack([xs, np.full(n, y1)], 1),
               np.stack([np.full(n, x0), ys], 1), np.stack([np.full(n, x1), ys], 1)]
        def inside(q, r):
            return x0 + r <= q[0] <= x1 - r and y0 + r <= q[1] <= y1 - r

        for side, h in self.hands.items():
            if self.links.get(side):          # 有正运动学：各连杆各画一个圆（收在底盘投影里的不算）
                for q in self.links[side]:
                    if not inside(q, ARM_R):
                        pts.append(_circle(q, ARM_R, 8))
                if not inside(h, HAND_R):
                    pts.append(_circle(h, HAND_R))
                continue
            if inside(h, HAND_R):
                continue                  # 手收在底盘投影里面
            pts.append(_circle(h, HAND_R))
            sh = SHOULDERS.get(side, (0.1, 0.0))
            for t in np.linspace(0, 1, 5):
                pts.append(_circle((sh[0] + t * (h[0] - sh[0]), sh[1] + t * (h[1] - sh[1])), ARM_R, 8))
        for cx, cy, sx, sy in self.held:
            hx, hy = sx / 2, sy / 2
            pts.append(np.array([[cx - hx, cy - hy], [cx + hx, cy - hy], [cx + hx, cy + hy], [cx - hx, cy + hy]]))
        return np.concatenate(pts, axis=0)

    def polygon(self) -> np.ndarray:
        """凸包（未加 padding），逆时针。"""
        return _convex_hull(self.parts())

    def points(self, spacing: float = 0.05) -> np.ndarray:
        """凸包边界上按 spacing 采样的点（未加 padding；查距离场时要求距离 ≥ padding）。"""
        poly = self.polygon()
        out = []
        for i in range(len(poly)):
            a, b = poly[i], poly[(i + 1) % len(poly)]
            n = max(1, int(math.ceil(np.linalg.norm(b - a) / spacing)))
            t = np.arange(n)[:, None] / n
            out.append(a + t * (b - a))
        return np.concatenate(out, axis=0)

    @property
    def radius(self) -> float:
        """外接半径（含 padding）：绕 base_link 原点原地转一圈扫过的圆。"""
        return float(np.max(np.linalg.norm(self.parts(), axis=1))) + self.padding

    @property
    def inscribed(self) -> float:
        """底盘内切半径（含 padding）：A* 膨胀用。"""
        x0, x1, y0, y1 = self.chassis
        return min(-x0, x1, -y0, y1) + self.padding

    @property
    def half_width(self) -> float:
        """外形在 base_link y 方向的半宽（含 padding）：直着穿过道需要的半宽。"""
        return float(np.max(np.abs(self.parts()[:, 1]))) + self.padding

    @property
    def carrying(self) -> bool:
        return bool(self.held)

    def world_points(self, pose: Sequence[float], spacing: float = 0.05) -> np.ndarray:
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        p = self.points(spacing)
        return np.stack([x + c * p[:, 0] - s * p[:, 1], y + s * p[:, 0] + c * p[:, 1]], axis=1)

    def describe(self) -> dict:
        return {"radius_m": round(self.radius, 3), "inscribed_m": round(self.inscribed, 3),
                "half_width_m": round(self.half_width, 3), "hands": {k: [round(v, 3) for v in h] for k, h in self.hands.items()},
                "held": [[round(v, 3) for v in h] for h in self.held], "padding_m": self.padding}
