"""cuRobo（v2，NVlabs/curobo@3fd54dc，Apache-2.0）在 G2 · 90d 上的独立探针：不起仿真，只在开发机 GPU 上
  1. 读 genie 的 G2 配置（data_collection/config/curobo/v2/configs/robot/G2_crsB_90D_dual.yml），body 关节锁在我们的站姿
  2. 空场景里右手规划到一个从上往下的预抓取位姿：成功率、用时、关节名顺序
  3. 加一块“台面”长方体，看路径是否绕开

  source $SIM/bin/geniesim-host-env.rc && python3.12 tools/skills/curobo_probe.py
"""
import copy
import os
import site
import sys
import time

SIM = os.environ.get("BMKGEN_SIM", "/data/sim")
CUROBO_DIR = os.environ.get("CUROBO_DIR", f"{SIM}/opt/curobo_py312")
sys.path.insert(0, CUROBO_DIR)
site.addsitedir(CUROBO_DIR)
GENIE_DC = os.environ.get("GENIE_DC") or next((d for d in ("/workspace/source/data_collection",
                                                         f"{SIM}/rootfs/workspace/source/data_collection")
                                                if os.path.isdir(d)), "/workspace/source/data_collection")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg  # noqa: E402
from curobo.types import GoalToolPose, JointState, Pose  # noqa: E402
from curobo.config_io import load_yaml  # noqa: E402

BODY = [-0.85, 1.7, -0.85, 0.0, 0.0]


def robot_cfg(body=BODY):
    y = load_yaml(f"{GENIE_DC}/config/curobo/v2/configs/robot/G2_crsB_90D_dual.yml")
    cfg = y.get("robot_cfg", y)
    k = cfg["kinematics"]
    k["urdf_path"] = f"{GENIE_DC}/config/robot_cfg/G2/G2_crsB_90D_from_usd.urdf"
    k["asset_root_path"] = f"{GENIE_DC}/config/robot_cfg/G2"
    lj = dict(k["lock_joints"])
    for i, v in enumerate(body):
        lj[f"idx0{i + 1}_body_joint{i + 1}"] = float(v)
    k["lock_joints"] = lj
    return cfg


def main():
    t0 = time.time()
    from curobo.scene import Scene  # noqa: E402
    cfg = MotionPlannerCfg.create(robot=robot_cfg(), scene_model=Scene(), collision_cache={"obb": 10, "mesh": 2},
                                  self_collision_check=True, use_cuda_graph=False, position_tolerance=0.005,
                                  orientation_tolerance=0.05)
    mp = MotionPlanner(cfg)
    print("joint_names", mp.joint_names)
    print("tool_frames", mp.tool_frames)
    mp.warmup(enable_graph=False, num_warmup_iterations=2)
    print(f"init+warmup {time.time() - t0:.1f} s")
    q0 = mp.default_joint_state.position.view(1, -1)
    js = JointState.from_position(q0, joint_names=mp.joint_names)
    kin = mp.compute_kinematics(js)
    poses = {t: kin.tool_poses.get_link_pose(t) for t in mp.tool_frames}
    for t, p in poses.items():
        print("start", t, p.position.view(-1).tolist(), p.quaternion.view(-1).tolist())
    # 右手：从上往下，夹爪中心到 (0.55, -0.15, 0.95)（base_link），手指朝下：绕 x 转 180°（wxyz）
    tgt = Pose(position=torch.tensor([[0.55, -0.15, 0.95]], device="cuda"),
               quaternion=torch.tensor([[0.0, 1.0, 0.0, 0.0]], device="cuda"))
    goal = GoalToolPose.from_poses({"gripper_r_center_link": tgt, "gripper_l_center_link": poses["gripper_l_center_link"]},
                                   ordered_tool_frames=mp.tool_frames, num_goalset=1)
    from curobo.scene import Cuboid  # noqa: E402
    BLOCK = [0.615, -0.195, 1.04]                       # 起点—终点直线中点上的 8 cm 方块
    for label in ("empty", "with table", "with blocker", "small blocker"):
        if label == "with table":
            mp.update_world(Scene(cuboid=[Cuboid(name="table", pose=[0.65, 0.0, 0.40, 1, 0, 0, 0],
                                                 dims=[0.5, 1.2, 0.8])]))
        if label == "with blocker":
            mp.update_world(Scene(cuboid=[Cuboid(name="table", pose=[0.65, 0.0, 0.40, 1, 0, 0, 0], dims=[0.5, 1.2, 0.8]),
                                          Cuboid(name="block", pose=BLOCK + [1, 0, 0, 0], dims=[0.08, 0.08, 0.08])]))
        if label == "small blocker":
            mp.update_world(Scene(cuboid=[Cuboid(name="table", pose=[0.65, 0.0, 0.40, 1, 0, 0, 0], dims=[0.5, 1.2, 0.8]),
                                          Cuboid(name="block", pose=BLOCK + [1, 0, 0, 0], dims=[0.04, 0.04, 0.04])]))
        ik = mp.ik_solver.solve_pose(goal, return_seeds=4, current_state=js)
        print(f"[{label}] goal IK collision-free seeds {int(ik.success.sum())}/{ik.success.numel()}")
        t1 = time.time()
        r = mp.plan_pose(goal, js, max_attempts=8)
        ok = r is not None and bool(r.success.any().item())
        print(f"[{label}] success={ok} {time.time() - t1:.2f} s")
        if ok:
            plan = r.get_interpolated_plan()
            pos = plan.position.view(-1, plan.position.shape[-1])
            if pos.shape[-1] != len(mp.joint_names):        # 插值结果带全部关节（含锁住的），按名字挑出规划关节
                idx = [plan.joint_names.index(n) for n in mp.joint_names]
                pos = pos[:, idx]
            kin2 = mp.compute_kinematics(JointState.from_position(pos, joint_names=mp.joint_names))
            xyz = kin2.tool_poses.get_link_pose("gripper_r_center_link").position.view(-1, 3)
            z = xyz[:, 2]
            d = (xyz - torch.tensor(BLOCK, device=xyz.device)).abs().max(dim=1).values
            print(f"   gripper-centre min Chebyshev distance to block centre {float(d.min()):.3f} m (block half-size 0.04)")
            print(f"   {pos.shape[0]} steps, min right-gripper z {float(z.min()):.3f} m, end {kin2.tool_poses.get_link_pose('gripper_r_center_link').position.view(-1, 3)[-1].tolist()}")


if __name__ == "__main__":
    main()
