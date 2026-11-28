"""二维占据栅格：存取、坐标换算、距离场、膨胀、临时障碍叠加。

约定：data[iy, ix]，ix 沿世界 x、iy 沿世界 y；格子 (ix, iy) 的中心 = origin + (ix + 0.5, iy + 0.5) × resolution。
值 1 = 障碍，0 = 空闲。栅格外一律当障碍。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np


class OccupancyGrid:
    def __init__(self, data: np.ndarray, origin: Sequence[float], resolution: float, meta: Optional[dict] = None,
                 zbins: Optional[np.ndarray] = None):
        self.data = np.ascontiguousarray(data, dtype=np.uint8)
        self.origin = (float(origin[0]), float(origin[1]))
        self.resolution = float(resolution)
        self.meta = dict(meta or {})
        # 2.5D：每格障碍占了哪些高度层（位掩码，第 b 位 = [z_edges[b], z_edges[b+1])）。手臂 / 手里的东西只和它们所在高度的
        # 障碍比（手举在柜台上方不算碰柜台）；没有时退回二维
        self.zbins = None if zbins is None else np.ascontiguousarray(zbins, dtype=np.uint32)
        self._dist = None
        self._layers = {}

    # ---------- 构造 / 存取 ----------
    @classmethod
    def empty(cls, bounds: Tuple[float, float, float, float], resolution: float) -> "OccupancyGrid":
        xmin, ymin, xmax, ymax = bounds
        w = max(1, int(math.ceil((xmax - xmin) / resolution)))
        h = max(1, int(math.ceil((ymax - ymin) / resolution)))
        return cls(np.zeros((h, w), np.uint8), (xmin, ymin), resolution)

    @classmethod
    def from_ascii(cls, rows: Sequence[str], resolution: float = 0.1, origin=(0.0, 0.0)) -> "OccupancyGrid":
        """测试用：rows[0] 是 y 最大的一行（像看地图一样从上往下写），'#' = 障碍。"""
        data = np.array([[1 if c == "#" else 0 for c in r] for r in rows[::-1]], np.uint8)
        return cls(data, origin, resolution)

    def save(self, stem: str | Path) -> None:
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"data": self.data}
        if self.zbins is not None:
            arrays["zbins"] = self.zbins
        np.savez_compressed(stem.with_suffix(".npz"), **arrays)
        info = {"origin": list(self.origin), "resolution": self.resolution, "shape": list(self.data.shape), **self.meta}
        stem.with_suffix(".json").write_text(json.dumps(info, ensure_ascii=False, indent=1))

    @classmethod
    def load(cls, stem: str | Path) -> "OccupancyGrid":
        stem = Path(stem)
        if stem.suffix in (".npz", ".json"):
            stem = stem.with_suffix("")
        info = json.loads(stem.with_suffix(".json").read_text())
        npz = np.load(stem.with_suffix(".npz"))
        meta = {k: v for k, v in info.items() if k not in ("origin", "resolution", "shape")}
        return cls(npz["data"], info["origin"], info["resolution"], meta, npz["zbins"] if "zbins" in npz.files else None)

    def copy(self) -> "OccupancyGrid":
        return OccupancyGrid(self.data.copy(), self.origin, self.resolution, dict(self.meta),
                             None if self.zbins is None else self.zbins.copy())

    def layer(self, z0: float, z1: float) -> "OccupancyGrid":
        """只看 [z0, z1] 高度范围内障碍的栅格（2.5D；没有高度信息时返回自己）。结果按掩码缓存。"""
        edges = self.meta.get("z_edges")
        if self.zbins is None or not edges:
            return self
        mask = 0
        for b in range(len(edges) - 1):
            if edges[b + 1] > z0 and edges[b] < z1:
                mask |= 1 << b
        if mask not in self._layers:
            g = OccupancyGrid(((self.zbins & np.uint32(mask)) != 0).astype(np.uint8),
                              self.origin, self.resolution, {k: v for k, v in self.meta.items()})
            self._layers[mask] = g
        return self._layers[mask]

    # ---------- 坐标 ----------
    @property
    def shape(self) -> Tuple[int, int]:
        return self.data.shape

    @property
    def bounds(self) -> Tuple[float, float, float, float]:
        h, w = self.data.shape
        return (self.origin[0], self.origin[1], self.origin[0] + w * self.resolution, self.origin[1] + h * self.resolution)

    def world_to_cell(self, x, y):
        ix = np.floor((np.asarray(x, float) - self.origin[0]) / self.resolution).astype(np.int64)
        iy = np.floor((np.asarray(y, float) - self.origin[1]) / self.resolution).astype(np.int64)
        return ix, iy

    def cell_to_world(self, ix, iy):
        return (self.origin[0] + (np.asarray(ix, float) + 0.5) * self.resolution,
                self.origin[1] + (np.asarray(iy, float) + 0.5) * self.resolution)

    def inside(self, ix, iy):
        h, w = self.data.shape
        ix, iy = np.asarray(ix), np.asarray(iy)
        return (ix >= 0) & (iy >= 0) & (ix < w) & (iy < h)

    def mark_points(self, xy: np.ndarray, value: int = 1) -> None:
        if len(xy) == 0:
            return
        ix, iy = self.world_to_cell(xy[:, 0], xy[:, 1])
        ok = self.inside(ix, iy)
        self.data[iy[ok], ix[ok]] = value
        self._dist = None
        self._layers = {}

    def occupied(self, x: float, y: float) -> bool:
        ix, iy = self.world_to_cell(x, y)
        if not self.inside(ix, iy):
            return True
        return bool(self.data[iy, ix])

    # ---------- 距离场 ----------
    def distance_field(self) -> np.ndarray:
        """每个格子中心到最近障碍格子边缘的距离（米）；障碍格子为 0。栅格外缘当成障碍。"""
        if self._dist is None:
            from scipy.ndimage import distance_transform_edt
            pad = np.pad(self.data == 0, 1, constant_values=False)
            d = distance_transform_edt(pad)[1:-1, 1:-1]
            # 中心到中心的距离减半格 ≈ 中心到障碍边缘
            self._dist = np.maximum(d * self.resolution - 0.5 * self.resolution, 0.0)
        return self._dist

    def clearance(self, x, y) -> np.ndarray:
        """世界点到最近障碍的距离（米，按格子插值的最近邻）；栅格外为 0。"""
        d = self.distance_field()
        shape = np.shape(x)
        ix, iy = self.world_to_cell(np.atleast_1d(x), np.atleast_1d(y))
        ok = self.inside(ix, iy)
        out = np.zeros(ix.shape, float)
        out[ok] = d[iy[ok], ix[ok]]
        return out.reshape(shape)

    def inflated(self, radius: float) -> np.ndarray:
        """膨胀后的障碍掩码（离障碍 < radius 的格子也算障碍）。"""
        return self.distance_field() < radius

    # ---------- 临时障碍 ----------
    def with_obstacles(self, circles: Iterable[Tuple[float, float, float]] = (),
                       boxes: Iterable[Tuple[float, float, float, float, float]] = ()) -> "OccupancyGrid":
        """叠加临时障碍后的新栅格。circles: (x, y, r)；boxes: (cx, cy, half_x, half_y, yaw)。"""
        g = self.copy()
        h, w = g.data.shape
        xs, ys = g.cell_to_world(np.arange(w), np.arange(h))
        for cx, cy, r in circles:
            i0, j0 = g.world_to_cell(cx - r, cy - r)
            i1, j1 = g.world_to_cell(cx + r, cy + r)
            i0, j0, i1, j1 = max(int(i0), 0), max(int(j0), 0), min(int(i1) + 1, w), min(int(j1) + 1, h)
            if i0 >= i1 or j0 >= j1:
                continue
            X, Y = np.meshgrid(xs[i0:i1], ys[j0:j1])
            m = (X - cx) ** 2 + (Y - cy) ** 2 <= (r + 0.5 * g.resolution) ** 2
            g.data[j0:j1, i0:i1][m] = 1
            if g.zbins is not None:
                g.zbins[j0:j1, i0:i1][m] = np.uint32(0xFFFFFFFF)      # 临时障碍 / 行人按全高算
        for cx, cy, hx, hy, yaw in boxes:
            r = math.hypot(hx, hy)
            i0, j0 = g.world_to_cell(cx - r, cy - r)
            i1, j1 = g.world_to_cell(cx + r, cy + r)
            i0, j0, i1, j1 = max(int(i0), 0), max(int(j0), 0), min(int(i1) + 1, w), min(int(j1) + 1, h)
            if i0 >= i1 or j0 >= j1:
                continue
            X, Y = np.meshgrid(xs[i0:i1], ys[j0:j1])
            c, s = math.cos(yaw), math.sin(yaw)
            u = c * (X - cx) + s * (Y - cy)
            v = -s * (X - cx) + c * (Y - cy)
            e = 0.5 * g.resolution
            m = (np.abs(u) <= hx + e) & (np.abs(v) <= hy + e)
            g.data[j0:j1, i0:i1][m] = 1
            if g.zbins is not None:
                g.zbins[j0:j1, i0:i1][m] = np.uint32(0xFFFFFFFF)
        g._dist = None
        g._layers = {}
        return g

    # ---------- 预览 ----------
    def to_rgb(self, scale: int = 1) -> np.ndarray:
        img = np.where(self.data[::-1, :, None] > 0, np.array([40, 40, 40], np.uint8), np.array([245, 245, 245], np.uint8))
        if scale > 1:
            img = img.repeat(scale, 0).repeat(scale, 1)
        return img
