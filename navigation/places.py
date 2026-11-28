"""地名表：按名字导航（navigate_to("booth_table")）。

文件格式（configs/nav/places/*.json）：
  {"scene": "...", "map": "configs/nav/maps/<名>",
   "places": {"<名字>": {"pose": [x, y, yaw_deg], "desc": "给模型看的一句话", "aliases": ["..."]}, ...}}
yaw_deg 可以是 null（不管终点朝向）。
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _norm(s: str) -> str:
    return re.sub(r"[\s_\-]+", " ", s.strip().lower())


class Places:
    def __init__(self, places: Dict[str, dict], scene: str = "", map_stem: str = ""):
        self.places = places
        self.scene = scene
        self.map_stem = map_stem

    @classmethod
    def load(cls, path: str | Path) -> "Places":
        d = json.loads(Path(path).read_text())
        return cls(d.get("places", {}), d.get("scene", ""), d.get("map", ""))

    def names(self) -> List[str]:
        return list(self.places)

    def resolve(self, name: str) -> Optional[Tuple[str, Tuple[float, float, Optional[float]]]]:
        """名字（或别名，大小写 / 下划线 / 空格不敏感）→ (标准名, (x, y, yaw_rad|None))。"""
        n = _norm(name)
        for k, v in self.places.items():
            keys = [k] + list(v.get("aliases", []))
            if any(_norm(x) == n for x in keys):
                x, y, yd = (list(v["pose"]) + [None])[:3]
                return k, (float(x), float(y), None if yd is None else math.radians(float(yd)))
        return None

    def describe(self) -> List[dict]:
        return [{"name": k, "desc": v.get("desc", ""), "aliases": v.get("aliases", [])} for k, v in self.places.items()]
