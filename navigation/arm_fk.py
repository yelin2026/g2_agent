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
    def __init__(self, path: str | Path, root: str = "base_link"):
        tree = ET.parse(str(path)).getroot()
        self.root = root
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

        return {l: pose(l)[0] for l in links}

    def arm_points(self, arm: Sequence[float], body: Sequence[float]) -> Dict[str, List[np.ndarray]]:
        """两条手臂各连杆原点 + 夹爪中心（base_link 系 xyz）。arm：左 7 + 右 7，body：5 个躯干关节。"""
        q = dict(zip(LEFT_JOINTS + RIGHT_JOINTS + BODY_JOINTS, list(arm) + list(body)))
        out = {}
        for side, s in (("left", "l"), ("right", "r")):
            links = [f"arm_{s}_link{i}" for i in range(2, 8)] + [f"arm_{s}_end_link"]
            links = [l for l in links if l in self.joints]
            for extra in (f"gripper_{s}_center_link",):
                if extra in self.joints:
                    links.append(extra)
            pos = self.link_positions(q, links)
            out[side] = [pos[l] for l in links]
        return out


def find_urdf(genie_sim_root: Optional[str] = None) -> Optional[Path]:
    for root in ([genie_sim_root] if genie_sim_root else []) + ["/workspace", str(Path.home() / "codes/genie_sim")]:
        p = Path(root) / G2_URDF_IN_GENIESIM
        if p.exists():
            return p
    return None
