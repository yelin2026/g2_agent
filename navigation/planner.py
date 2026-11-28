"""全局路径规划：占据栅格上的代价 A*（实现为从终点出发的 Dijkstra，scipy.sparse.csgraph，C 实现，大图也快）。

- 可通行格子：离障碍 ≥ radius（按机器人外形膨胀；先用底盘内切半径，路径再逐位姿用完整外形检查）。
- 代价：步长 ×（1 + prox_weight · exp(−(离障碍 − radius) / prox_decay)），让路径走过道中间、远离货架。
- 起点 / 终点不在可通行区（贴着柜台的操作站位、开局靠墙）时，接到附近最近的可通行格子，末段由局部控制器
  用完整外形逐位姿检查后直走过去（docking）。
- 路径后处理：视线捷径（线段上所有点离障碍 ≥ radius 才能拉直），得到折线。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .grid import OccupancyGrid

_NBR = [(1, 0), (0, 1), (1, 1), (1, -1)]       # 无向图：每对邻居只建一次


@dataclass
class Path:
    points: np.ndarray                     # (N, 2) 世界系折线
    radius: float                          # 规划用的膨胀半径
    raw_cells: int = 0
    cost: float = 0.0
    start_snap_m: float = 0.0              # 起点接到可通行区的距离
    goal_snap_m: float = 0.0               # 终点接到可通行区的距离
    notes: List[str] = field(default_factory=list)
    headings: Optional[List[float]] = None   # 每段折线上的车头朝向（外形检查选出来的；None = 沿行进方向）
    min_clear: float = 0.05                  # 这条路按外形检查时要求的最小离障距离（窄处会放宽到 0.025）

    @property
    def length(self) -> float:
        return float(np.sum(np.linalg.norm(np.diff(self.points, axis=0), axis=1))) if len(self.points) > 1 else 0.0

    def describe(self) -> dict:
        return {"length_m": round(self.length, 3), "vertices": len(self.points), "radius_m": round(self.radius, 3),
                "min_clear_m": round(self.min_clear, 3),
                "start_snap_m": round(self.start_snap_m, 3), "goal_snap_m": round(self.goal_snap_m, 3), "notes": self.notes}


def segment_clear(grid: OccupancyGrid, a, b, min_clear: float, step: Optional[float] = None) -> bool:
    a, b = np.asarray(a, float), np.asarray(b, float)
    step = step or grid.resolution * 0.5
    n = max(2, int(math.ceil(np.linalg.norm(b - a) / step)) + 1)
    t = np.linspace(0, 1, n)[:, None]
    p = a + t * (b - a)
    return bool(np.all(grid.clearance(p[:, 0], p[:, 1]) >= min_clear))


class GlobalPlanner:
    def __init__(self, grid: OccupancyGrid, prox_weight: float = 3.0, prox_decay: float = 0.25, snap_max_m: float = 1.0):
        self.grid = grid
        self.prox_weight = prox_weight
        self.prox_decay = prox_decay
        self.snap_max_m = snap_max_m

    def _snap(self, free: np.ndarray, ix: int, iy: int) -> Optional[Tuple[int, int, float]]:
        h, w = free.shape
        if 0 <= ix < w and 0 <= iy < h and free[iy, ix]:
            return ix, iy, 0.0
        r = int(math.ceil(self.snap_max_m / self.grid.resolution))
        i0, i1, j0, j1 = max(ix - r, 0), min(ix + r + 1, w), max(iy - r, 0), min(iy + r + 1, h)
        if i0 >= i1 or j0 >= j1:
            return None
        sub = free[j0:j1, i0:i1]
        if not sub.any():
            return None
        J, I = np.nonzero(sub)
        d = np.hypot(I + i0 - ix, J + j0 - iy)
        k = int(np.argmin(d))
        return int(I[k] + i0), int(J[k] + j0), float(d[k] * self.grid.resolution)

    def plan(self, start: Sequence[float], goal: Sequence[float], radius: float,
             grid: Optional[OccupancyGrid] = None, shortcut: bool = True) -> Optional[Path]:
        """start / goal：世界系 (x, y)。grid：叠加了临时障碍的栅格（缺省用静态图）。找不到路返回 None。"""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra
        g = grid or self.grid
        clr = g.distance_field()
        free = clr >= radius
        h, w = free.shape
        sx, sy = (int(v) for v in g.world_to_cell(start[0], start[1]))
        gx, gy = (int(v) for v in g.world_to_cell(goal[0], goal[1]))
        s = self._snap(free, sx, sy)
        e = self._snap(free, gx, gy)
        if s is None or e is None:
            return None
        idx = -np.ones((h, w), np.int64)
        J, I = np.nonzero(free)
        idx[J, I] = np.arange(len(I))
        cell_cost = 1.0 + self.prox_weight * np.exp(-(clr - radius) / self.prox_decay)
        rows, cols, vals = [], [], []
        for dx, dy in _NBR:
            ys0, ys1 = max(0, -dy), h - max(0, dy)
            xs0, xs1 = max(0, -dx), w - max(0, dx)
            a = idx[ys0:ys1, xs0:xs1]
            b = idx[ys0 + dy:ys1 + dy, xs0 + dx:xs1 + dx]
            m = (a >= 0) & (b >= 0)
            if dx and dy:                         # 斜走不许切角
                m &= free[ys0:ys1, xs0 + dx:xs1 + dx] & free[ys0 + dy:ys1 + dy, xs0:xs1]
            ca = cell_cost[ys0:ys1, xs0:xs1][m]
            cb = cell_cost[ys0 + dy:ys1 + dy, xs0 + dx:xs1 + dx][m]
            rows.append(a[m]); cols.append(b[m]); vals.append(0.5 * (ca + cb) * math.hypot(dx, dy) * g.resolution)
        n = len(I)
        G = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
        src, dst = idx[e[1], e[0]], idx[s[1], s[0]]
        dist, pred = dijkstra(G, directed=False, indices=src, return_predecessors=True)
        if not np.isfinite(dist[dst]):
            return None
        cells = [dst]
        while cells[-1] != src:
            cells.append(pred[cells[-1]])
            if cells[-1] < 0:
                return None
        cx, cy = g.cell_to_world(I[cells], J[cells])
        raw = np.stack([cx, cy], axis=1)
        pts = [np.asarray(start[:2], float)]
        if s[2] > 0:
            pts.append(raw[0])
        pts += list(raw[1:-1])
        pts.append(raw[-1])
        if e[2] > 0:
            pts.append(np.asarray(goal[:2], float))
        else:
            pts[-1] = np.asarray(goal[:2], float)
        path = Path(np.array(pts), radius, raw_cells=len(cells), cost=float(dist[dst]), start_snap_m=s[2], goal_snap_m=e[2])
        if shortcut:
            path.points = self.shortcut(path.points, radius, g, keep_ends=(s[2] > 0, e[2] > 0))
        return path

    def shortcut(self, pts: np.ndarray, radius: float, grid: OccupancyGrid, keep_ends=(False, False)) -> np.ndarray:
        """贪心视线捷径；接入段（snap）保持原样（它们本来就在膨胀区里）。"""
        lo = 1 if keep_ends[0] else 0
        hi = len(pts) - (2 if keep_ends[1] else 1)
        out = [pts[i] for i in range(lo + 1)]
        i = lo
        while i < hi:
            j = hi
            while j > i + 1 and not segment_clear(grid, pts[i], pts[j], radius):
                j -= 1
            out.append(pts[j])
            i = j
        out += [pts[k] for k in range(hi + 1, len(pts))]
        # 去掉几乎重合的点
        clean = [out[0]]
        for p in out[1:]:
            if np.linalg.norm(p - clean[-1]) > 1e-3:
                clean.append(p)
        return np.array(clean)


def path_length(points: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1))) if len(points) > 1 else 0.0
