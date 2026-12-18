"""cuRobo（v2，NVlabs/curobo，Apache-2.0）做 A 轨手臂“自由空间”这一段的避障规划。

分工（不改评测口径）：
  - 模型给点、给原子操作序列；我们自己的联合规划（skills/planner.py）定候选姿态和贴近目标的跟随段（approach / move_hand…）；
  - cuRobo 只接“从当前姿态进到第一个位姿”这一段（entry）：关节空间 → 关节空间，躲开深度相机看到的东西。
障碍物只来自深度相机（头部深度图 → TSDF → ESDF 体素），不读场景 USD、不读任何真值（规则 1）。
深度里机器人自己的手臂用 cuRobo RobotSegmenter 按当前关节去掉；模型给的目标点附近一小块（clear_radius_m）清空，
否则要抓的东西本身就是“障碍”，末端永远到不了（这块只在模型给的点附近，不是真值）。

运行环境：开发机 host env（python3.12 + Isaac 自带 torch）。torch 和 warp 会各自 dlopen 一份 libcuda（rootfs 里一份、
/usr/lib 一份），同一进程里两份驱动 → warp 报 CUDA error 304；启动时 LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libcuda.so.1。
"""
from __future__ import annotations

import copy
import os
import site
import sys
import time
from typing import Optional, Sequence

import numpy as np

SIM = os.environ.get("BMKGEN_SIM", "/data/sim")
CUROBO_DIR = os.environ.get("CUROBO_DIR", f"{SIM}/opt/curobo_py312")
GENIE_DC = os.environ.get("GENIE_DC") or next((d for d in ("/workspace/source/data_collection",
                                                         f"{SIM}/rootfs/workspace/source/data_collection")
                                                if os.path.isdir(d)), "/workspace/source/data_collection")
ROBOT_YML = f"{GENIE_DC}/config/curobo/v2/configs/robot/G2_crsB_90D_dual.yml"
# 躯干碰撞球：genie 配置只有 2 个 r=0.079 的球，实际躯干宽 33 cm、深 35 cm；12-03 K01 L0/L4 左手转过来时夹爪
# 刮到躯干被卡住（cuRobo 模型里离躯干还有 3.9 cm）。用仿真机器人 USD 的躯干凸包拟合的 16 个球替换；
# CUROBO_TORSO_SPHERES=none 关掉
TORSO_SPHERES = os.environ.get("CUROBO_TORSO_SPHERES", str(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                                          "configs/curobo/g2_crsb90d_torso_spheres.json")))

LEFT = [f"idx2{i}_arm_l_joint{i}" for i in range(1, 8)]
RIGHT = [f"idx6{i}_arm_r_joint{i}" for i in range(1, 8)]
BODY = [f"idx0{i}_body_joint{i}" for i in range(1, 6)]
HEAD = [f"idx1{i}_head_joint{i}" for i in range(1, 4)]


class CuroboUnavailable(RuntimeError):
    pass


def _import():
    if CUROBO_DIR not in sys.path:
        sys.path.insert(0, CUROBO_DIR)
        site.addsitedir(CUROBO_DIR)
    try:
        import torch  # noqa: F401
        import curobo  # noqa: F401
    except Exception as e:                                  # noqa: BLE001
        raise CuroboUnavailable(f"cuRobo import failed: {type(e).__name__}: {e}")


def robot_cfg(body: Sequence[float], head: Sequence[float] = (0.0, 0.0, 0.0)) -> dict:
    from curobo.config_io import load_yaml
    y = load_yaml(ROBOT_YML)
    cfg = copy.deepcopy(y.get("robot_cfg", y))
    k = cfg["kinematics"]
    k["urdf_path"] = f"{GENIE_DC}/config/robot_cfg/G2/G2_crsB_90D_from_usd.urdf"
    k["asset_root_path"] = f"{GENIE_DC}/config/robot_cfg/G2"
    k["lock_joints"] = _locks(k["lock_joints"], body, head)
    if TORSO_SPHERES and TORSO_SPHERES != "none" and os.path.exists(TORSO_SPHERES):
        import json
        ts = json.load(open(TORSO_SPHERES))
        k["collision_spheres"]["body_link5"] = ts["body_link5"]
        for extra in ts.get("ignore", []):                  # 和躯干紧挨着、正常姿态就会贴上的连杆
            lst = k["self_collision_ignore"].setdefault("body_link5", [])
            if extra not in lst:
                lst.append(extra)
    return cfg


def _locks(base: dict, body, head) -> dict:
    lj = dict(base)
    for n, v in zip(BODY, body):
        lj[n] = float(v)
    for n, v in zip(HEAD, head):
        if n in lj:
            lj[n] = float(v)
    return lj


class CuroboArmPlanner:
    """一个进程一份（初始化 + 预热约 5 s，显存约 2–3 GB）。所有位姿 / 点都在 base_link 系。"""

    def __init__(self, body: Sequence[float], head: Sequence[float] = (0.0, 0.0, 0.0), device: str = "cuda:0",
                 voxel_m: float = 0.02, extent_m=(2.4, 2.4, 2.0), center=(0.7, 0.0, 1.0),
                 clear_radius_m: float = 0.06, max_attempts: int = 4, image_hw=(480, 640)):
        _import()
        import torch
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo.perception import Mapper, MapperCfg, RobotSegmenter
        from curobo.scene import Scene
        from curobo.types import DeviceCfg
        t0 = time.monotonic()
        self.torch, self.device = torch, torch.device(device)
        self.dcfg = DeviceCfg(device=self.device, dtype=torch.float32)
        self.voxel_m, self.clear_radius_m, self.max_attempts = voxel_m, clear_radius_m, max_attempts
        self.cfg = robot_cfg(body, head)
        self.locks = dict(self.cfg["kinematics"]["lock_joints"])
        self._mapper_args = dict(voxel_size=voxel_m, esdf_voxel_size=voxel_m, extent_meters_xyz=tuple(extent_m),
                                 extent_esdf_meters_xyz=tuple(extent_m),
                                 grid_center=torch.tensor(center, dtype=torch.float32), truncation_distance=voxel_m * 4,
                                 depth_minimum_distance=0.1, depth_maximum_distance=3.0, minimum_tsdf_weight=0.1,
                                 decay_factor=1.0, num_cameras=1, block_size=2, device=device)
        # 障碍物 = 深度 TSDF 抽出的三角网格（Mesh），update_world 换上去。
        # 12-03 试过 ESDF 体素（Scene(voxel=[mapper.compute_esdf()])，planner 零拷贝引用 Mapper 的 ESDF）：
        # 合成深度里一堵墙，IK 目标放进墙里照样成功 —— 体素碰撞没起作用；update_world 换体素后 IK 全失败。改走网格。
        self._mapper_hw = (int(image_hw[0]), int(image_hw[1]))
        self.mapper = Mapper(MapperCfg(image_height=self._mapper_hw[0], image_width=self._mapper_hw[1], **self._mapper_args))
        self.mp = MotionPlanner(MotionPlannerCfg.create(
            robot=copy.deepcopy(self.cfg), scene_model=Scene(), collision_cache={"mesh": 2, "obb": 4}, self_collision_check=True,
            use_cuda_graph=False, position_tolerance=0.005, orientation_tolerance=0.05, device_cfg=self.dcfg,
            optimizer_collision_activation_distance=0.01))
        self.mp.warmup(enable_graph=True, num_warmup_iterations=2)
        # 和 planner 共用一份运动学（锁关节一起更新）；ops 用 float32（缺省 bfloat16 和球体张量对不上）
        self.seg = RobotSegmenter(self.mp.kinematics, distance_threshold=0.03, use_cuda_graph=False, ops_dtype=torch.float32)
        self.joint_names = list(self.mp.joint_names)            # 右臂 7 + 左臂 7
        # 诊断：规划失败时查起点 / 终点各自是不是已经在深度障碍里或自碰（共用 planner 的场景）
        self.cc = None
        try:
            from curobo.collision_checking import RobotCollisionChecker, RobotCollisionCheckerCfg
        except Exception as e:                                  # noqa: BLE001
            RobotCollisionChecker, self.cc_error = None, f"{type(e).__name__}: {e}"[:200]
        if RobotCollisionChecker is not None:
            try:
                from curobo._src.types.robot import RobotCfg as _RC
                self._RC = _RC
                self.cc = RobotCollisionChecker(RobotCollisionCheckerCfg.load_from_config(
                    robot_config=_RC.create(copy.deepcopy(self.cfg), device_cfg=self.dcfg), device_cfg=self.dcfg,
                    collision_activation_distance=0.0, scene_collision_checker=self.mp.scene_collision_checker))
            except Exception as e:                              # noqa: BLE001
                self.cc_error = f"{type(e).__name__}: {e}"[:200]
        self.init_s = round(time.monotonic() - t0, 1)
        self.last_scene = {}

    def _fit(self, depth: np.ndarray, K: np.ndarray):
        """深度图尺寸和 Mapper 预分配的不同：最近邻重采样到固定尺寸，内参跟着缩放。"""
        H, W = depth.shape[-2:]
        h, w = self._mapper_hw
        if (H, W) == (h, w):
            return depth, K
        vi = np.minimum((np.arange(h) + 0.5) * H / h, H - 1).astype(int)
        ui = np.minimum((np.arange(w) + 0.5) * W / w, W - 1).astype(int)
        K2 = np.asarray(K, float).copy()
        K2[0] *= w / W
        K2[1] *= h / H
        return depth[np.ix_(vi, ui)], K2

    # ---- 机器人身体 / 头（锁住的关节）变了要重建运动学：只改 lock_jointstate 不会更新固化的变换（genie update_lock_joints）
    def set_locks(self, body: Sequence[float], head: Sequence[float] = (0.0, 0.0, 0.0)) -> bool:
        from curobo.kinematics import KinematicsCfg
        new = _locks(self.locks, body, head)
        if max(abs(new[k] - self.locks.get(k, 0.0)) for k in new) <= 1e-3:
            return False
        raw = copy.deepcopy(self.cfg)
        raw["kinematics"]["lock_joints"] = new
        kc = KinematicsCfg.from_data_dict({"kinematics": raw["kinematics"]})
        self.mp.kinematics.update_kinematics_config(kc.kinematics_config)
        if self.cc is not None:
            try:
                self.cc.kinematics.update_kinematics_config(kc.kinematics_config)
            except Exception:                                   # noqa: BLE001
                self.cc = None
        self.cfg, self.locks = raw, new
        return True

    # ---- 关节顺序：我们的 q14 = 左 7 + 右 7；cuRobo = 右 7 + 左 7
    def _to_cu(self, q14):
        q = list(q14)
        by = dict(zip(LEFT + RIGHT, q[:7] + q[7:14]))
        return [by[n] for n in self.joint_names]

    def _from_cu(self, qc):
        by = dict(zip(self.joint_names, [float(v) for v in qc]))
        return [by[n] for n in LEFT + RIGHT]

    def _js(self, q14):
        from curobo.types import JointState
        t = self.torch.tensor([self._to_cu(q14)], device=self.device, dtype=self.torch.float32)
        return JointState.from_position(t, joint_names=self.joint_names)

    def tool_poses(self, q14) -> dict:
        """夹爪中心（gripper_*_center_link）在 base_link 的位置，用来和我们自己的 FK 对表。"""
        kin = self.mp.compute_kinematics(self._js(q14))
        return {t: kin.tool_poses.get_link_pose(t).position.view(-1).tolist() for t in self.mp.tool_frames}

    # ---- 场景：只用深度
    def update_scene(self, depth_m: np.ndarray, K: np.ndarray, T_cam_base: np.ndarray, q14,
                     clear_points: Sequence = ()) -> dict:
        """depth_m：H×W 米（0 = 无效）；K：3×3（按深度图分辨率）；T_cam_base：光学系（OpenCV：z 朝前、x 右、y 下）→ base_link。
        clear_points：模型给的目标点，周围 clear_radius_m 的方块清空。"""
        torch = self.torch
        from curobo.scene import Scene
        from curobo.types import CameraObservation, Pose
        t0 = time.monotonic()
        depth_m, K = self._fit(np.nan_to_num(np.asarray(depth_m, np.float32)), K)
        d = torch.tensor(depth_m, device=self.device)
        Kt = torch.tensor(np.asarray(K, np.float32), device=self.device)
        T = np.asarray(T_cam_base, float)
        pose = Pose.from_matrix(torch.tensor(T, dtype=torch.float32, device=self.device).unsqueeze(0))
        obs = CameraObservation(depth_image=d.unsqueeze(0), intrinsics=Kt.unsqueeze(0), pose=pose, depth_to_meter=1.0)
        self.seg._projection_rays = None
        _, filtered = self.seg.get_robot_mask(obs, self._js(q14))
        d_f = filtered[0].to(torch.float32) if filtered is not None else d
        n_valid, n_kept = int((d > 0).sum()), int((d_f > 0).sum())
        H, W = d_f.shape[-2:]
        self.mapper.reset()
        self.mapper.integrate(camera_observation=CameraObservation(
            depth_image=d_f.unsqueeze(0), rgb_image=torch.zeros((1, H, W, 3), dtype=torch.uint8, device=self.device),
            intrinsics=Kt.unsqueeze(0), pose=pose))
        cleared = 0
        r = self.clear_radius_m
        for p in clear_points or ():
            p = np.asarray(p, float)
            cleared += int(self.mapper.clear_region((p - r).tolist(), (p + r).tolist()))
        from curobo.scene import Mesh
        m = self.mapper.extract_mesh()
        V = m.vertices.detach().cpu().numpy() if hasattr(m.vertices, "detach") else np.asarray(m.vertices or [])
        F = m.faces.detach().cpu().numpy() if hasattr(m.faces, "detach") else np.asarray(m.faces or [])
        nv = int(len(V))
        if nv:
            self.mp.update_world(Scene(mesh=[Mesh(name="depth_mesh", pose=[0, 0, 0, 1, 0, 0, 0],
                                                  vertices=V.reshape(-1, 3).tolist(), faces=F.reshape(-1, 3).tolist())]))
        else:
            self.mp.update_world(Scene())
        self.last_scene = {"depth_px": n_valid, "robot_px_removed": n_valid - n_kept, "mesh_vertices": nv,
                           "cleared_blocks": cleared, "scene_s": round(time.monotonic() - t0, 2)}
        return self.last_scene

    def clear_scene(self):
        from curobo.scene import Scene
        self.mp.update_world(Scene())
        self.last_scene = {}

    # ---- 规划：关节 → 关节，另一只手不动
    def plan_joint(self, q_from14, q_to14, dt_out: Optional[float] = None) -> dict:
        """返回 {"rows": [q14…]（不含起点）, "s": 用时, "attempts"}；失败返回 {"rows": None, "reason": …}。"""
        t0 = time.monotonic()
        r = self.mp.plan_cspace(self._js(q_to14), self._js(q_from14), max_attempts=self.max_attempts)
        dt = round(time.monotonic() - t0, 2)
        if r is None or not bool(r.success.any().item()):
            d = {"start": self.check(q_from14), "goal": self.check(q_to14)}
            why = ("start configuration already in collision" if d["start"].get("hit") else
                   "goal configuration in collision" if d["goal"].get("hit") else "no collision-free path found")
            return {"rows": None, "s": dt, "reason": f"cuRobo: {why}", "diag": d}
        plan = r.get_interpolated_plan()
        pos = plan.position.view(-1, plan.position.shape[-1])
        names = list(getattr(plan, "joint_names", None) or self.joint_names)
        idx = [names.index(n) for n in self.joint_names]
        rows = [self._from_cu(row) for row in pos[:, idx].detach().cpu().numpy()]
        return {"rows": rows[1:] if len(rows) > 1 else rows, "s": dt}

    def check(self, q14) -> dict:
        """这个关节配置的场景碰撞 / 自碰（最大穿透代价）。"""
        if self.cc is None:
            return {}
        try:
            q = self.torch.tensor([[self._to_cu(q14)]], device=self.device, dtype=self.torch.float32)
            dw, ds = self.cc.get_scene_self_collision_distance_from_joints(q)
            w, sf = float(dw.max().item()) if dw is not None else 0.0, float(ds.max().item()) if ds is not None else 0.0
            return {"world": round(w, 4), "self": round(sf, 4), "hit": bool(w > 0 or sf > 0)}
        except Exception as e:                                  # noqa: BLE001
            return {"error": f"{type(e).__name__}: {e}"[:160]}

    def in_collision(self, q14) -> bool:
        """这个关节配置和深度障碍 / 自身是否相撞（目标姿态先查一下，省得规划白跑）。"""
        try:
            m = self.mp.ik_solver.compute_metrics(self._js(q14)) if hasattr(self.mp.ik_solver, "compute_metrics") else None
        except Exception:                                       # noqa: BLE001
            m = None
        if m is None or getattr(m, "feasible", None) is None:
            return False
        return not bool(m.feasible.view(-1)[0].item())
