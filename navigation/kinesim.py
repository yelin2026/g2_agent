"""离线测试用的运动学仿真：把 Navigator 下发的 POSE_DELTA 直接（或带打滑 / 阻挡）执行，记录轨迹和指标。

不代替 Isaac Sim：没有动力学、轮子、跌倒。用来做单元测试和离线回归（规划、避障、限速、卡住检测、和人保持距离）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .footprint import Footprint
from .grid import OccupancyGrid
from .navigator import Navigator, NavParams
from .sources import Localizer, ObstacleSource, compose


class KinePose(Localizer):
    def __init__(self, start: Sequence[float]):
        self.p = (float(start[0]), float(start[1]), float(start[2]))
        self.tilt = 0.0

    def pose(self):
        return self.p

    def tilt_deg(self):
        return self.tilt


@dataclass
class Walker:
    """匀速往返走的行人（世界系折线），半径 r。"""
    waypoints: List[Tuple[float, float]]
    speed: float = 0.5
    r: float = 0.2
    t0: float = 0.0
    loop: bool = True          # False：走到终点就停（单程横穿）

    def at(self, t: float) -> Tuple[float, float]:
        pts = np.array(self.waypoints, float)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        total = float(seg.sum())
        if total < 1e-9:
            return tuple(pts[0])
        s = max(0.0, t - self.t0) * self.speed
        if not self.loop:
            s = min(s, total)
        s = s % (2 * total)
        if s > total:
            s = 2 * total - s
        for i, L in enumerate(seg):
            if s <= L:
                return tuple(pts[i] + (pts[i + 1] - pts[i]) * (s / max(L, 1e-9)))
            s -= L
        return tuple(pts[-1])


class KineObstacles(ObstacleSource):
    def __init__(self, circles=(), boxes=(), walkers: Sequence[Walker] = ()):
        self.circles = list(circles)
        self.boxes = list(boxes)
        self.walkers = list(walkers)
        self.t = 0.0

    def obstacles(self):
        cs = list(self.circles) + [(*w.at(self.t), w.r, "human") for w in self.walkers]
        return cs, list(self.boxes)

    def time(self):
        return self.t


@dataclass
class EpisodeLog:
    status: str = ""
    reason: str = ""
    poses: List[Tuple[float, float, float]] = field(default_factory=list)
    hops: List[dict] = field(default_factory=list)
    t: float = 0.0
    collisions: int = 0
    min_clear: float = math.inf
    min_human: float = math.inf
    max_speed: float = 0.0


def run_episode(grid: OccupancyGrid, start, goal, fp: Footprint, obstacles: Optional[KineObstacles] = None,
                params: Optional[NavParams] = None, max_cycles: int = 3000,
                execute: Optional[Callable[[Tuple, Sequence[float]], Tuple]] = None, truth_grid: Optional[OccupancyGrid] = None) -> EpisodeLog:
    """execute(pose, delta) → 新位姿（缺省精确执行）。truth_grid：判碰撞用的真实障碍（缺省 = grid + 动态障碍）。"""
    loc = KinePose(start)
    obs = obstacles or KineObstacles()
    nav = Navigator(grid, loc, fp, obs, params)
    log = EpisodeLog()
    r = nav.start(goal)
    if r.status == "failed":
        log.status, log.reason = r.status, r.reason
        return log
    for _ in range(max_cycles):
        r = nav.step()
        if r.status in ("arrived", "failed"):
            log.status, log.reason = r.status, r.reason
            break
        dt = r.steps * nav.p.dt
        if r.delta is not None:
            a = loc.p
            b = execute(a, r.delta) if execute else compose(a, r.delta)
            # 碰撞判定：真实障碍（静态 + 当前动态）上外形扫过的最小距离
            circles, boxes = obs.obstacles()
            tg = (truth_grid or grid).with_obstacles([c[:3] for c in circles], boxes)
            c = Navigator.motion_clearance(tg, fp, a, b)
            log.min_clear = min(log.min_clear, c)
            if c <= 0.0:
                log.collisions += 1
            for w in obs.walkers:
                for t in np.linspace(0, 1, 6):
                    p = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
                    hx, hy = w.at(obs.t + t * dt)
                    log.min_human = min(log.min_human, math.hypot(hx - p[0], hy - p[1]) - w.r - fp.inscribed + fp.padding)
            log.max_speed = max(log.max_speed, math.hypot(r.delta[0], r.delta[1]) / dt)
            loc.p = b
            log.hops.append({"delta": r.delta, "steps": r.steps, **r.info})
        obs.t += dt
        log.t += dt
        log.poses.append(loc.p)
    else:
        log.status, log.reason = "failed", "cycles"
    log.nav_stats = nav.stats
    return log
