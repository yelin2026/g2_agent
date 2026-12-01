"""A 轨技能用的几何：图像点 + 深度 → base_link 坐标、夹爪姿态、四元数。只用传感器（深度图、相机标定、关节角），不读仿真真值。

约定：
  - 位姿 [x, y, z, qx, qy, qz, qw]（Agent2Act 的 normalized_pose 是 xyzw）。
  - 相机光学系 +x 右、+y 下、+z 前（StaticRgbCalibration.for_observation 给的 optical_to_base_link，4×4，行主序）。
  - G2 · 90d 夹爪：夹爪中心（TCP）在 arm_*_end_link +z 0.13745 m；接近方向 = 末端 +z，两指沿末端 y 开合。
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

UP = np.array([0.0, 0.0, 1.0])


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        raise ValueError("zero-length vector")
    return v / n


# ---------------------------------------------------------------- 四元数（xyzw）
def mat_to_quat(m) -> list[float]:
    m = np.asarray(m, float)
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    q /= np.linalg.norm(q)
    if q[3] < 0:
        q = -q
    return [float(v) for v in q]


def quat_to_mat(q) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def axis_angle(axis, angle: float) -> np.ndarray:
    """绕单位轴转 angle（弧度）的旋转矩阵（Rodrigues）。"""
    k = unit(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


# ---------------------------------------------------------------- 夹爪姿态
def gripper_frame(approach, finger_axis) -> np.ndarray:
    """末端姿态（列 = 末端 x, y, z 在 base_link 的方向）：z = 接近方向，y ≈ 两指开合方向（先正交化）。"""
    z = unit(approach)
    y = np.asarray(finger_axis, float)
    y = y - (y @ z) * z
    if np.linalg.norm(y) < 1e-6:                     # 开合方向和接近方向平行：随便取一个水平的
        y = np.cross(UP, z) if abs(z[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
        y = y - (y @ z) * z
    y = unit(y)
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def end_pose_for_tcp(tcp, rot, tcp_offset: Sequence[float]) -> list[float]:
    """夹爪中心目标 → 末端连杆位姿 [x, y, z, qx, qy, qz, qw]（base_link）。"""
    rot = np.asarray(rot, float)
    p = np.asarray(tcp, float) - rot @ np.asarray(tcp_offset, float)
    return [float(v) for v in p] + mat_to_quat(rot)


def tcp_from_end_pose(pose, tcp_offset: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    rot = quat_to_mat(pose[3:7])
    return np.asarray(pose[:3], float) + rot @ np.asarray(tcp_offset, float), rot


def rotation_angle(a, b) -> float:
    """两个旋转矩阵之间的夹角（弧度）。"""
    m = np.asarray(a, float).T @ np.asarray(b, float)
    return math.acos(max(-1.0, min(1.0, (np.trace(m) - 1) / 2)))


# ---------------------------------------------------------------- 深度图、反投影
class DepthImage:
    """RAW_UINT16（毫米）深度图。Agent2Act 观测里的 images['<camera>_depth']。"""

    def __init__(self, width: int, height: int, data: np.ndarray):
        self.width, self.height = int(width), int(height)
        self.mm = np.asarray(data, dtype=np.float64).reshape(self.height, self.width)

    @classmethod
    def from_observation_item(cls, item) -> "DepthImage":
        if not isinstance(item, dict) or item.get("encoding") != "RAW_UINT16":
            raise ValueError("raw depth not supplied")
        w, h, raw = item.get("width"), item.get("height"), item.get("image_data")
        if not isinstance(raw, (bytes, bytearray)) or len(raw) != int(w) * int(h) * 2:
            raise ValueError("invalid RAW_UINT16 depth payload")
        return cls(w, h, np.frombuffer(bytes(raw), dtype="<u2"))

    def valid(self) -> np.ndarray:
        return (self.mm > 0) & (self.mm < 65535)

    def sample(self, u: float, v: float, radius: int = 2, mode: str = "median") -> Optional[float]:
        """像素 (u, v) 邻域（(2r+1)²）里有效深度的中位数（米）；mode=near 取较近的 25% 分位（点在物体边缘时偏向前景）。"""
        ui, vi = int(round(u)), int(round(v))
        if not (0 <= ui < self.width and 0 <= vi < self.height):
            return None
        u0, u1 = max(0, ui - radius), min(self.width, ui + radius + 1)
        v0, v1 = max(0, vi - radius), min(self.height, vi + radius + 1)
        win = self.mm[v0:v1, u0:u1]
        good = win[(win > 0) & (win < 65535)]
        if good.size == 0:
            return None
        val = np.percentile(good, 25) if mode == "near" else np.median(good)
        return float(val) / 1000.0


class Camera:
    """针孔相机（OpenCV 畸变 k1 k2 k3 p1 p2）+ 光学系到 base_link 的外参。"""

    def __init__(self, intrinsics: dict, optical_to_base) -> None:
        k = intrinsics
        self.width, self.height = int(k["width"]), int(k["height"])
        self.fx, self.fy, self.cx, self.cy = float(k["fx"]), float(k["fy"]), float(k["cx"]), float(k["cy"])
        self.dist = [float(k.get(n, 0.0)) for n in ("k1", "k2", "p1", "p2", "k3")]
        self.T = np.asarray(optical_to_base, float)

    def undistort_norm(self, u: float, v: float) -> tuple[float, float]:
        """像素 → 去畸变后的归一化坐标（迭代法）。"""
        x0, y0 = (u - self.cx) / self.fx, (v - self.cy) / self.fy
        k1, k2, p1, p2, k3 = self.dist
        if not any(self.dist):
            return x0, y0
        x, y = x0, y0
        for _ in range(8):
            r2 = x * x + y * y
            radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
            dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
            dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
            x, y = (x0 - dx) / radial, (y0 - dy) / radial
        return x, y

    def ray_base(self, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
        """像素对应的射线（base_link）：(相机原点, 单位方向)。"""
        x, y = self.undistort_norm(u, v)
        d = self.T[:3, :3] @ np.array([x, y, 1.0])
        return self.T[:3, 3].copy(), unit(d)

    def backproject(self, u: float, v: float, z_optical: float) -> np.ndarray:
        """像素 + 光学 z 深度（米）→ base_link 点。"""
        x, y = self.undistort_norm(u, v)
        p = np.array([x * z_optical, y * z_optical, z_optical, 1.0])
        return (self.T @ p)[:3]

    def project(self, p_base) -> Optional[tuple[float, float, float]]:
        """base_link 点 → (u, v, 光学 z)；在相机后面返回 None。不加畸变（只用来在深度图里找邻域，误差可忽略）。"""
        Tinv = np.linalg.inv(self.T)
        q = Tinv @ np.array([*np.asarray(p_base, float), 1.0])
        if q[2] <= 1e-6:
            return None
        return self.fx * q[0] / q[2] + self.cx, self.fy * q[1] / q[2] + self.cy, float(q[2])


def attached_size(width: int, height: int, max_side: Optional[int]) -> tuple[int, int]:
    """模型看到的图片尺寸（Agent2Act 按 image_max_side 等比缩小，不放大）。"""
    if not max_side or max(width, height) <= max_side:
        return width, height
    s = max_side / max(width, height)
    return max(1, round(width * s)), max(1, round(height * s))


def fit_plane(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """最小二乘平面：(质心, 单位法向)。"""
    c = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - c)
    return c, unit(vt[-1])


def surface_normal(cam, depth: DepthImage, u: float, v: float, radius_px: int = 40,
                   exclude_px: int = 4, inlier_m: float = 0.004, gate_m: float = 0.05):
    """像素 (u, v) 周围一圈（去掉中心 exclude_px，把手杆本身凸出来）的深度点拟合平面：(单位法向（朝相机）, 平面上一点)。
    点不够返回 None。u, v 是深度图像素；cam 要有 backproject(u, v, z)（深度图像素）和 T（光学系 → base_link）。"""
    zc = depth.sample(u, v, radius=2)
    if zc is None:
        return None
    pts = []
    step = max(1, radius_px // 8)
    for dv in range(-radius_px, radius_px + 1, step):
        for du in range(-radius_px, radius_px + 1, step):
            if max(abs(du), abs(dv)) < exclude_px:
                continue
            z = depth.sample(u + du, v + dv, radius=0)
            # 只要和中心差不多远的点（±5 cm）：把手常在门边上，一圈里会混进门外的背景 / 柜体侧面；
            # 微波炉门大半是玻璃窗，深度透过玻璃看到炉腔里面（远 10–30 cm），也要排除（12-01 K01 法向偏 8°）
            if z is None or abs(z - zc) > gate_m:
                continue
            pts.append(cam.backproject(u + du, v + dv, z))
    if len(pts) < 12:
        return None
    pts = np.array(pts)
    # RANSAC：把手杆（凸出门面 2–4 cm）、门缝、柜体侧面是少数，取内点最多的平面（6 mm 内）再最小二乘
    rng = np.random.default_rng(0)
    best = None
    for _ in range(200):
        i = rng.choice(len(pts), 3, replace=False)
        nn = np.cross(pts[i[1]] - pts[i[0]], pts[i[2]] - pts[i[0]])
        if np.linalg.norm(nn) < 1e-9:
            continue
        nn = nn / np.linalg.norm(nn)
        inl = np.abs((pts - pts[i[0]]) @ nn) < inlier_m
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 12:
        return None
    pts = pts[best]
    c, n = fit_plane(pts)
    if n @ (cam.T[:3, 3] - c) < 0:
        n = -n
    return n, c


def depth_from_raw(raw: bytes, width: int, height: int) -> DepthImage:
    return DepthImage(width, height, np.frombuffer(raw, dtype="<u2"))


def pack_depth(mm: np.ndarray) -> bytes:
    """测试用：毫米深度数组 → RAW_UINT16 字节。"""
    a = np.clip(np.asarray(mm, float), 0, 65535).astype("<u2")
    return a.tobytes()


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def vertical_surface_normal(cam, depth: DepthImage, u: float, v: float, half_rows: int = 12, half_cols: int = 90,
                            exclude_px: int = 6, gate_m: float = 0.08, inlier_m: float = 0.005):
    """竖直面（左右开的门）的水平法向：取把手所在高度上下一条像素带，反投影后在俯视（xy）里 RANSAC 拟合一条直线，
    法向 = 直线的垂线、朝相机。比整块平面拟合稳：台面、炉腔底板这类水平面不会被拟合成“门面”
    （12-01 K01 L2 平面拟合落到台面上，法向朝外）。返回 (单位法向（z = 0）, 直线上一点) 或 None。u, v 是深度图像素。"""
    zc = depth.sample(u, v, radius=2)
    if zc is None:
        return None
    pts = []
    for dv in range(-half_rows, half_rows + 1, 3):
        for du in range(-half_cols, half_cols + 1, 3):
            if abs(du) < exclude_px:
                continue
            z = depth.sample(u + du, v + dv, radius=0)
            if z is None or abs(z - zc) > gate_m:
                continue
            pts.append(cam.backproject(u + du, v + dv, z))
    if len(pts) < 10:
        return None
    pts = np.array(pts)
    xy = pts[:, :2]
    rng = np.random.default_rng(0)
    best = None
    for _ in range(200):
        i, j = rng.choice(len(xy), 2, replace=False)
        d = xy[j] - xy[i]
        if np.linalg.norm(d) < 0.03:
            continue
        nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        inl = np.abs((xy - xy[i]) @ nrm) < inlier_m
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 8:
        return None
    q = xy[best]
    c = q.mean(axis=0)
    _, _, vt = np.linalg.svd(q - c)
    n2 = vt[-1]
    n = np.array([n2[0], n2[1], 0.0])
    n /= np.linalg.norm(n)
    cen = np.array([c[0], c[1], float(pts[best][:, 2].mean())])
    if n @ (cam.T[:3, 3] - cen) < 0:
        n = -n
    return n, cen

