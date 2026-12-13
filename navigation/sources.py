"""导航的输入源：定位（底盘世界位姿）和动态障碍。

定位
  TruthLocalizer     读评测钩子写的真值文件（BMK_TARGET_FILE，0.25 s 刷新）：base.pos / base.rot → (x, y, yaw)，
                     同时给底盘倾角（防倾倒用）。仿真里先用它。
  OdometryLocalizer  里程计接口：从已知起点累加每次下发的 POSE_DELTA（仿真伺服到位误差 ~1 mm）；
                     有外部测量（轮速里程计、激光匹配、真值）时 correct() 校正。实机 / 无真值时用它。
动态障碍
  TruthObstacles     真值文件里的物体（换到世界系，按水平尺寸给圆）+ 导航测试台的人体替身 / 临时障碍状态文件
                     （bmk/adapters/geniesim_nav_actors.py 写的 BMK_NAV_ACTORS_STATE）。手里拿着的物体不算。
所有障碍统一成 (x, y, r) 圆或 (cx, cy, hx, hy, yaw) 盒，世界系。
"""
from __future__ import annotations

import json
import math
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

Pose = Tuple[float, float, float]


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def compose(pose: Sequence[float], delta: Sequence[float]) -> Pose:
    """pose ∘ delta：delta 在 pose 的车体系里（x 前、y 左、yaw 逆时针）。"""
    x, y, t = pose
    c, s = math.cos(t), math.sin(t)
    return (x + c * delta[0] - s * delta[1], y + s * delta[0] + c * delta[1], wrap(t + delta[2]))


def relative(pose: Sequence[float], target: Sequence[float]) -> Pose:
    """target 相对 pose 的车体系位姿差（即下发给仿真的 POSE_DELTA）。"""
    x, y, t = pose
    c, s = math.cos(t), math.sin(t)
    dx, dy = target[0] - x, target[1] - y
    return (c * dx + s * dy, -s * dx + c * dy, wrap(target[2] - t))


def read_json(path: str) -> Optional[dict]:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


class Localizer:
    def pose(self) -> Optional[Pose]:
        raise NotImplementedError

    def tilt_deg(self) -> float:
        return 0.0

    def on_command(self, delta: Sequence[float]) -> None:
        """下发了一次底盘位姿差（里程计用）。"""


class TruthLocalizer(Localizer):
    def __init__(self, path: str, max_age_s: float = 5.0, first_wait_s: float = 0.0):
        self.path = path
        self.max_age_s = max_age_s
        # 第一次读等多久（钩子每几个判定步才写一次，回合最初的几次决策可能还没有文件；0 = 不等）
        self.first_wait_s = first_wait_s
        self._waited = False
        self.last: Optional[dict] = None

    def read(self) -> Optional[dict]:
        tg = read_json(self.path)
        if tg is None and self.last is None and self.first_wait_s > 0 and not self._waited:
            self._waited = True
            t0 = time.time()
            while tg is None and time.time() - t0 < self.first_wait_s:
                time.sleep(0.2)
                tg = read_json(self.path)
        if tg and "base" in tg:
            self.last = tg
        return self.last

    def pose(self) -> Optional[Pose]:
        tg = self.read()
        if not tg:
            return None
        p, R = tg["base"]["pos"], tg["base"]["rot"]
        return (float(p[0]), float(p[1]), math.atan2(R[1][0], R[0][0]))

    def tilt_deg(self) -> float:
        tg = self.last or self.read()
        if not tg:
            return 0.0
        R = tg["base"]["rot"]
        return math.degrees(math.acos(max(-1.0, min(1.0, float(R[2][2])))))


class OdometryLocalizer(Localizer):
    """航迹推算：起点 + 每次下发的位姿差。correct(pose) 用外部测量校正（例如每隔几秒读一次真值 / 激光匹配）。"""

    def __init__(self, start: Sequence[float]):
        self._pose: Pose = (float(start[0]), float(start[1]), float(start[2]))
        self.n_commands = 0

    def pose(self) -> Optional[Pose]:
        return self._pose

    def on_command(self, delta: Sequence[float]) -> None:
        self._pose = compose(self._pose, delta)
        self.n_commands += 1

    def correct(self, pose: Sequence[float]) -> None:
        self._pose = (float(pose[0]), float(pose[1]), float(pose[2]))


class ObstacleSource:
    def obstacles(self) -> Tuple[List[Tuple[float, float, float]], List[Tuple[float, float, float, float, float]]]:
        """返回 (圆列表, 盒列表)，世界系。圆可带第 4 项 "human"（行人：多留距离、按速度预测）。"""
        return [], []

    def time(self) -> Optional[float]:
        """障碍观测的仿真时间（秒）；估计行人速度用。None = 由导航按下发时长累计。"""
        return None


class TruthObstacles(ObstacleSource):
    """真值文件里的物体 + 测试台人体替身 / 临时障碍。

    object_ids：只把这些物体当动态障碍（None = 不用真值文件里的物体；静态场景物体已在地图里）。
    actors_file：geniesim_nav_actors 写的状态文件（每个 actor 的世界位置、半径或盒尺寸）。
    """

    def __init__(self, targets: Optional[TruthLocalizer] = None, object_ids: Optional[Iterable[str]] = None,
                 actors_file: Optional[str] = None, ignore: Iterable[str] = ()):
        self.targets = targets
        self.object_ids = set(object_ids) if object_ids is not None else None
        self.actors_file = actors_file
        self.ignore = set(ignore)
        self._t = None

    def time(self):
        return self._t

    def obstacles(self):
        circles, boxes = [], []
        tg = self.targets.last if self.targets else None
        if tg and self.object_ids:
            held = set()
            for objs in (tg.get("gripper_contacts") or {}).values():
                held.update(objs)
            p, R = np.array(tg["base"]["pos"], float), np.array(tg["base"]["rot"], float)
            for oid in self.object_ids - held - self.ignore:
                o = (tg.get("objects") or {}).get(oid)
                s = (tg.get("objects_size") or {}).get(oid)
                if o is None:
                    continue
                w = p + R @ np.asarray(o, float)
                r = 0.5 * math.hypot(*(s[:2] if s else (0.3, 0.3)))
                circles.append((float(w[0]), float(w[1]), r))
        if tg and tg.get("t") is not None:
            self._t = float(tg["t"])
        if self.actors_file:
            st = read_json(self.actors_file) or {}
            if st.get("t") is not None:
                self._t = float(st["t"])
            for a in st.get("actors", []):
                if a.get("id") in self.ignore:
                    continue
                if a.get("shape") == "box":
                    boxes.append((a["pos"][0], a["pos"][1], a["half"][0], a["half"][1], a.get("yaw", 0.0)))
                elif a.get("kind") == "human":       # 人：导航时多留 human_keep_m
                    circles.append((a["pos"][0], a["pos"][1], a.get("radius", 0.25), "human"))
                else:
                    circles.append((a["pos"][0], a["pos"][1], a.get("radius", 0.25)))
        return circles, boxes
