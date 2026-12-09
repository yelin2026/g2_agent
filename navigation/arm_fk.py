"""URDF 正运动学（只要连杆原点位置，算外形用）：关节角 → 各连杆在 base_link 系下的位置。

不依赖 pinocchio / Isaac：解析 URDF 的 joint（origin xyz/rpy、axis、type），按父子链累乘。
外形（footprint.Footprint.from_links）用两条手臂所有连杆的水平投影，比“肩到手的胶囊”准：收手姿态下肘部可能比手更靠外。
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

G2_URDF_IN_GENIESIM = "source/geniesim_benchmark/src/geniesim_benchmark/app/robot_cfg/G2_crsB_90D/G2_crsB_90D.urdf"
LEFT_JOINTS = [f"idx2{i}_arm_l_joint{i}" for i in range(1, 8)]
RIGHT_JOINTS = [f"idx6{i}_arm_r_joint{i}" for i in range(1, 8)]
BODY_JOINTS = [f"idx0{i}_body_joint{i}" for i in range(1, 6)]

# 各机型的关节 / 连杆名（skills/robot.py 的 SKILL_ROBOT）。arm_points 每条手臂的点列：第 3 个（下标 2）是肘部，最后一个是夹爪中心
_G1_ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
ARM_PROFILES = {
    "g2crsb90d": {"left": LEFT_JOINTS, "right": RIGHT_JOINTS, "body": BODY_JOINTS,
                  "links": lambda s: [f"arm_{s[0]}_link{i}" for i in range(2, 8)] + [f"arm_{s[0]}_end_link"],
                  "tcp_link": lambda s: f"gripper_{s[0]}_center_link", "tcp_from": None},
    # G1：Agent2FootAct robots/g1_dex1/g1_dex1_fixed.urdf（base_link = 骨盆）；夹爪中心 = {side}_ee_link +z 0.12 m（Dex1 指垫中心）
    "g1_dex1": {"left": [f"left_{n}_joint" for n in _G1_ARM], "right": [f"right_{n}_joint" for n in _G1_ARM],
                "body": ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"],
                "links": lambda s: [f"{s}_{n}_link" for n in _G1_ARM[1:]] + [f"{s}_ee_link"],
                "tcp_link": None, "tcp_from": (lambda s: f"{s}_ee_link", [0.0, 0.0, 0.12])},
}


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_rot(axis, q):
    a = np.asarray(axis, float)
    a = a / (np.linalg.norm(a) or 1.0)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(q) * K + (1 - math.cos(q)) * K @ K


class UrdfFK:
    def __init__(self, path: str | Path, root: str = "base_link", robot: str = "g2crsb90d"):
        tree = ET.parse(str(path)).getroot()
        self.root = root
        self.robot = robot
        self.prof = ARM_PROFILES[robot]
        self.joints = {}
        self.parent_of = {}
        for j in tree.findall("joint"):
            o = j.find("origin")
            xyz = [float(v) for v in (o.attrib.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
            rpy = [float(v) for v in (o.attrib.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            ax = j.find("axis")
            axis = [float(v) for v in ax.attrib["xyz"].split()] if ax is not None else [0, 0, 1]
            child, parent = j.find("child").attrib["link"], j.find("parent").attrib["link"]
            self.joints[child] = {"name": j.attrib["name"], "type": j.attrib["type"], "parent": parent,
                                  "T": (np.array(xyz), _rpy(*rpy)), "axis": axis}
            self.parent_of[child] = parent

    def chain(self, link: str) -> List[str]:
        out = []
        while link != self.root:
            out.append(link)
            if link not in self.parent_of:
                raise KeyError(f"{link} 不在 {self.root} 下面")
            link = self.parent_of[link]
        return out[::-1]

    def link_positions(self, q: Dict[str, float], links: Iterable[str]) -> Dict[str, np.ndarray]:
        cache = {self.root: (np.zeros(3), np.eye(3))}

        def pose(link):
            if link in cache:
                return cache[link]
            j = self.joints[link]
            pp, pR = pose(j["parent"])
            t, R = j["T"]
            p = pp + pR @ t
            R = pR @ R
            if j["type"] in ("revolute", "continuous"):
                R = R @ _axis_rot(j["axis"], q.get(j["name"], 0.0))
            elif j["type"] == "prismatic":
                p = p + R @ (np.asarray(j["axis"]) * q.get(j["name"], 0.0))
            cache[link] = (p, R)
            return cache[link]

        self._last_cache = cache
        return {l: pose(l)[0] for l in links}

    def arm_points(self, arm: Sequence[float], body: Sequence[float]) -> Dict[str, List[np.ndarray]]:
        """两条手臂各连杆原点 + 夹爪中心（base_link 系 xyz）。arm：左 7 + 右 7，body：躯干关节（G2 5 个，G1 腰 3 个）。"""
        pr = self.prof
        q = dict(zip(list(pr["left"]) + list(pr["right"]) + list(pr["body"]), list(arm) + list(body)))
        out = {}
        for side in ("left", "right"):
            links = [l for l in pr["links"](side) if l in self.joints]
            tl = pr["tcp_link"](side) if pr["tcp_link"] else None
            if tl and tl in self.joints:
                links.append(tl)
            pos = self.link_positions(q, links)
            pts = [pos[l] for l in links]
            if pr["tcp_from"]:
                fn, off = pr["tcp_from"]
                p, R = self._last_cache[fn(side)]
                pts.append(p + R @ np.asarray(off, float))
            out[side] = pts
        return out


def find_urdf(genie_sim_root: Optional[str] = None, robot: str = "g2crsb90d") -> Optional[Path]:
    """SKILL_URDF 优先（G1 由回合脚本给 Agent2FootAct 的 URDF）；G2 再到 genie_sim 里找。"""
    import os
    u = os.environ.get("SKILL_URDF")
    if u and Path(u).exists():
        return Path(u)
    if robot != "g2crsb90d":
        return None
    for root in ([genie_sim_root] if genie_sim_root else []) + ["/workspace", str(Path.home() / "codes/genie_sim")]:
        p = Path(root) / G2_URDF_IN_GENIESIM
        if p.exists():
            return p
    return None
