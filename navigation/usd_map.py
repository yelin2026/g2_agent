"""从场景 USD 生成二维占据栅格：碰撞体（UsdPhysics.CollisionAPI）投影到底盘高度范围 [z_min, z_max]。

只在有 pxr 的环境里用（geniesim4 容器的 python3、Isaac Sim python）。做法：
  1. 遍历舞台（含实例代理），取每个带 CollisionAPI 的几何体：Mesh 用顶点和面，Cube / Cylinder / Capsule / Sphere 用解析形状
     生成三角面；变换按 UsdGeom.XformCache 换到世界系。
  2. 每个三角面按边长细分采样（采样间距 ≤ 半个格子），落在高度带里的点所在格子记为占据。
     整个三角面都在高度带以下（地面）或以上（天花板、吊灯）的直接跳过。
  3. 机器人（/genie、/World/robot…）和 exclude 前缀下的 prim 不参与。

输出 OccupancyGrid（navigation/grid.py），可存成 .npz + .json + 预览 .png（tools/nav/build_map.py）。
"""
from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .grid import OccupancyGrid

DEFAULT_EXCLUDE = ("/genie", "/World/robot", "/World/Robot", "/G2", "/World/G2", "/OmniverseKit", "/Render")


def _tri_from_mesh(mesh) -> np.ndarray:
    pts = mesh.GetPointsAttr().Get()
    counts = mesh.GetFaceVertexCountsAttr().Get()
    idx = mesh.GetFaceVertexIndicesAttr().Get()
    if not pts or not counts or not idx:
        return np.zeros((0, 3, 3))
    P = np.asarray(pts, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.int64)
    idx = np.asarray(idx, dtype=np.int64)
    tris = []
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    # 扇形三角化：每个 n 边形 → n-2 个三角形（按顶点数分组向量化）
    for n in np.unique(counts):
        if n < 3:
            continue
        s = starts[counts == n]
        for k in range(1, n - 1):
            tris.append(np.stack([idx[s], idx[s + k], idx[s + k + 1]], axis=1))
    if not tris:
        return np.zeros((0, 3, 3))
    T = np.concatenate(tris, axis=0)
    T = T[(T < len(P)).all(axis=1)]
    return P[T]


def _box_tris(half: Sequence[float]) -> np.ndarray:
    hx, hy, hz = half
    v = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
         (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return v[np.array(f)]


def _cyl_tris(radius: float, height: float, axis: str = "Z", n: int = 24) -> np.ndarray:
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ring = np.stack([radius * np.cos(a), radius * np.sin(a)], axis=1)
    h = height / 2
    tris = []
    for i in range(n):
        j = (i + 1) % n
        p0, p1 = ring[i], ring[j]
        b0, b1, t0, t1 = [*p0, -h], [*p1, -h], [*p0, h], [*p1, h]
        tris += [[b0, b1, t1], [b0, t1, t0], [[0, 0, -h], b1, b0], [[0, 0, h], t0, t1]]
    T = np.asarray(tris, dtype=np.float64)
    if axis == "X":
        T = T[..., [2, 0, 1]]
    elif axis == "Y":
        T = T[..., [1, 2, 0]]
    return T


def _prim_tris(prim) -> np.ndarray:
    from pxr import UsdGeom
    if prim.IsA(UsdGeom.Mesh):
        return _tri_from_mesh(UsdGeom.Mesh(prim))
    if prim.IsA(UsdGeom.Cube):
        s = float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0) / 2
        return _box_tris((s, s, s))
    if prim.IsA(UsdGeom.Sphere):
        r = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get() or 1.0)
        return _box_tris((r, r, r))   # 包围盒近似（障碍物侧保守）
    if prim.IsA(UsdGeom.Cylinder):
        c = UsdGeom.Cylinder(prim)
        return _cyl_tris(float(c.GetRadiusAttr().Get() or 1.0), float(c.GetHeightAttr().Get() or 2.0),
                         str(c.GetAxisAttr().Get() or "Z"))
    if prim.IsA(UsdGeom.Capsule):
        c = UsdGeom.Capsule(prim)
        r = float(c.GetRadiusAttr().Get() or 0.5)
        return _cyl_tris(r, float(c.GetHeightAttr().Get() or 1.0) + 2 * r, str(c.GetAxisAttr().Get() or "Z"))
    return np.zeros((0, 3, 3))


def collision_triangles(stage, exclude: Iterable[str] = DEFAULT_EXCLUDE, include: Optional[Sequence[str]] = None,
                        visual_fallback: bool = False) -> Tuple[np.ndarray, List[str]]:
    """舞台里所有碰撞几何体的世界系三角面 (N, 3, 3) 和来源 prim 列表。"""
    from pxr import Usd, UsdGeom, UsdPhysics
    xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    out, names = [], []
    exclude = tuple(exclude)
    for prim in stage.Traverse(Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)):
        path = str(prim.GetPath())
        if exclude and path.startswith(exclude):
            continue
        if include and not path.startswith(tuple(include)):
            continue
        if not prim.IsA(UsdGeom.Gprim):
            continue
        has_col = prim.HasAPI(UsdPhysics.CollisionAPI)
        if not has_col and not visual_fallback:
            continue
        if has_col:
            en = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
            if en is False:
                continue
        T = _prim_tris(prim)
        if T.size == 0:
            continue
        M = np.asarray(xc.GetLocalToWorldTransform(prim), dtype=np.float64)   # 行向量约定：p' = p @ M
        Tw = T @ M[:3, :3] + M[3, :3]
        out.append(Tw)
        names.append(path)
    if not out:
        return np.zeros((0, 3, 3)), names
    return np.concatenate(out, axis=0), names


def rasterize(tris: np.ndarray, z_min: float, z_max: float, resolution: float = 0.05,
              bounds: Optional[Tuple[float, float, float, float]] = None, margin: float = 0.5,
              max_points: int = 4_000_000, z_bin: float = 0.05) -> OccupancyGrid:
    """三角面 → 占据栅格（1 = 有障碍）。bounds = (xmin, ymin, xmax, ymax)，不给时取高度带内三角面的范围 + margin。
    同时记每格障碍所在的高度层（z_bin 一层，最多 32 层，位掩码 grid.zbins，层边界 grid.meta["z_edges"]），2.5D 检查用；
    5 cm 一层时覆盖 z_min 往上 1.6 m（手臂和手里的东西一般在这以下；更高的部分只按全高的 data 查）。"""
    zlo, zhi = tris[..., 2].min(axis=1), tris[..., 2].max(axis=1)
    tris = tris[(zhi >= z_min) & (zlo <= z_max)]
    if bounds is None:
        if len(tris) == 0:
            raise ValueError("高度带里没有碰撞几何体")
        xy = tris[..., :2].reshape(-1, 2)
        lo, hi = xy.min(axis=0) - margin, xy.max(axis=0) + margin
        bounds = (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
    grid = OccupancyGrid.empty(bounds, resolution)
    edges = [round(float(z), 4) for z in np.arange(z_min, z_max + 1e-9, z_bin)]
    if edges[-1] < z_max - 1e-9:
        edges.append(round(float(z_max), 4))
    edges = edges[:33]                       # 最多 32 层（uint32）
    grid.meta["z_edges"] = edges
    grid.zbins = np.zeros(grid.data.shape, np.uint32)
    if len(tris) == 0:
        return grid
    step = resolution * 0.5
    edges = np.stack([np.linalg.norm(tris[:, 1] - tris[:, 0], axis=1), np.linalg.norm(tris[:, 2] - tris[:, 1], axis=1),
                      np.linalg.norm(tris[:, 0] - tris[:, 2], axis=1)], axis=1).max(axis=1)
    k_all = np.maximum(1, np.ceil(edges / step)).astype(np.int64)
    for k in np.unique(k_all):
        sel = tris[k_all == k]
        # 重心坐标格点（i + j ≤ k）
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        m = (i + j) <= k
        b1, b2 = i[m] / k, j[m] / k
        b0 = 1.0 - b1 - b2
        chunk = max(1, max_points // len(b0))
        for s in range(0, len(sel), chunk):
            t = sel[s:s + chunk]
            pts = (b0[None, :, None] * t[:, None, 0] + b1[None, :, None] * t[:, None, 1] + b2[None, :, None] * t[:, None, 2])
            pts = pts.reshape(-1, 3)
            pts = pts[(pts[:, 2] >= z_min) & (pts[:, 2] <= z_max)]
            grid.mark_points(pts[:, :2])
            if len(pts):
                ix, iy = grid.world_to_cell(pts[:, 0], pts[:, 1])
                ok = grid.inside(ix, iy)
                b = np.clip(np.searchsorted(edges, pts[ok, 2], side="right") - 1, 0, len(edges) - 2).astype(np.uint32)
                np.bitwise_or.at(grid.zbins, (iy[ok], ix[ok]), np.left_shift(np.uint32(1), b))
    return grid


def grid_from_stage(stage, z_min: float = 0.05, z_max: float = 1.9, resolution: float = 0.05,
                    bounds=None, exclude: Iterable[str] = DEFAULT_EXCLUDE, include=None) -> Tuple[OccupancyGrid, List[str]]:
    tris, names = collision_triangles(stage, exclude=exclude, include=include)
    grid = rasterize(tris, z_min, z_max, resolution, bounds=bounds)
    grid.meta.update(z_min=z_min, z_max=z_max, n_prims=len(names), n_tris=int(len(tris)))
    return grid, names
