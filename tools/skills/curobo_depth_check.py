"""skills/curobo_planner.py 离线自检（不起仿真）：
  1. cuRobo 的夹爪中心 FK 和我们自己的 URDF FK（navigation/arm_fk.py）对表：同一个 base_link？
  2. 合成深度：头部虚拟相机看“台面 + 方块”，光线求交出深度图 → update_scene；
     规划右手从起始姿态到方块另一侧，路径要绕开方块；不给深度时（空场景）直线穿过方块。

  source $SIM/bin/geniesim-host-env.rc
  LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libcuda.so.1 python3.12 tools/skills/curobo_depth_check.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from skills.curobo_planner import CuroboArmPlanner  # noqa: E402

BODY = [-0.85, 1.7, -0.85, 0.0, 0.0]
BOXES = [((0.45, -0.6, 0.0), (1.05, 0.6, 0.80)),           # 台面
         ((0.38, -0.28, 0.80), (0.75, -0.22, 1.08))]       # 一堵矮墙（右手路径中间，绕不过去只能翻过去）


def look_at(eye, target):
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, eye
    return T


def render(T, K, W, H):
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    d_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    d = d_cam @ T[:3, :3].T
    o = T[:3, 3]
    best = np.full((H, W), np.inf)
    for lo, hi in BOXES:
        lo, hi = np.asarray(lo), np.asarray(hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (lo - o) / d, (hi - o) / d
        tn, tf = np.nanmax(np.minimum(t1, t2), -1), np.nanmin(np.maximum(t1, t2), -1)
        hit = (tn <= tf) & (tf > 0)
        best = np.where(hit & (tn < best), tn, best)
    z = best * d_cam[..., 2]
    return np.where(np.isfinite(z), z, 0.0).astype(np.float32)


def main():
    pl = CuroboArmPlanner(BODY)
    print("init", pl.init_s, "s; joints", pl.joint_names[:2], "…")
    q0 = [0.0] * 14
    try:
        from navigation.arm_fk import UrdfFK, find_urdf
        fk = UrdfFK(find_urdf())
        ours = fk.arm_points(q0, BODY)
        cu = pl.tool_poses(q0)
        print("FK left  ours", np.round(ours["left"][-1], 4), "cuRobo", np.round(cu["gripper_l_center_link"], 4))
        print("FK right ours", np.round(ours["right"][-1], 4), "cuRobo", np.round(cu["gripper_r_center_link"], 4))
    except Exception as e:                                     # noqa: BLE001
        print("own FK unavailable:", type(e).__name__, e)
    cu0 = pl.tool_poses(q0)
    print("q=0 grippers", {k: np.round(v, 3).tolist() for k, v in cu0.items()})

    # 起止关节：IK 到方块两侧的右手位姿（手指朝下）
    import torch
    from curobo.types import GoalToolPose, Pose
    def ik(p):
        qd = pl._from_cu(pl.mp.default_joint_state.position.view(-1).tolist())
        kin = pl.mp.compute_kinematics(pl._js(qd))
        lp = kin.tool_poses.get_link_pose("gripper_l_center_link")
        tgt = Pose(position=torch.tensor([p], device=pl.device, dtype=torch.float32),
                   quaternion=torch.tensor([[0.0, 1.0, 0.0, 0.0]], device=pl.device))
        g = GoalToolPose.from_poses({"gripper_r_center_link": tgt, "gripper_l_center_link": lp},
                                    ordered_tool_frames=pl.mp.tool_frames, num_goalset=1)
        r = pl.mp.ik_solver.solve_pose(g, return_seeds=1, current_state=pl._js(qd))
        assert bool(r.success.view(-1)[0]), f"IK failed at {p}"
        return pl._from_cu(r.solution.view(-1, 14)[0].tolist())
    pl.clear_scene()
    qa, qb = ik([0.55, -0.42, 0.95]), ik([0.55, -0.08, 0.95])
    qwall = ik([0.55, -0.25, 0.95])                          # 夹爪中心在墙里（场景还空着时求的）
    print("start / goal TCP", np.round(pl.tool_poses(qa)["gripper_r_center_link"], 3),
          np.round(pl.tool_poses(qb)["gripper_r_center_link"], 3))

    W, H = 320, 240
    K = np.array([[250.0, 0, W / 2], [0, 250.0, H / 2], [0, 0, 1]])
    T = look_at(np.array([0.10, 0.0, 1.55]), [0.65, -0.15, 0.85])
    depth = render(T, K, W, H)
    print("depth valid px", int((depth > 0).sum()), "range", float(depth[depth > 0].min()), float(depth.max()))

    for label in ("no depth", "depth"):
        if label == "depth":
            print("scene", pl.update_scene(depth, K, T, qa, clear_points=[]))
        else:
            pl.clear_scene()
        r = pl.plan_joint(qa, qb)
        if r["rows"] is None:
            print(f"[{label}] FAIL {r}")
            continue
        P = np.array([pl.tool_poses(q)["gripper_r_center_link"] for q in r["rows"][::2]])
        lo, hi = np.asarray(BOXES[1][0]), np.asarray(BOXES[1][1])
        inside = np.all((P > lo - 0.02) & (P < hi + 0.02), axis=1)
        print("   path x", np.round([P[:, 0].min(), P[:, 0].max()], 3), "y", np.round([P[:, 1].min(), P[:, 1].max()], 3))
        if label == "depth":
            g = pl.mapper.compute_esdf()
            ft = g.feature_tensor.view(-1)
            shape = [round(x / g.voxel_size) for x in g.dims]
            lo0 = np.asarray(g.pose[:3]) - np.asarray(g.dims) / 2
            for q in ([0.57, -0.25, 0.95], [0.57, -0.25, 1.09], [0.53, -0.25, 1.0], [0.75, 0.0, 0.79], [0.75, 0.0, 0.70], [0.3, 0.3, 1.3]):
                i = np.floor((np.asarray(q) - lo0) / g.voxel_size).astype(int)
                k = (i[0] * shape[1] + i[1]) * shape[2] + i[2]
                print("   esdf at", q, round(float(ft[k]), 3))
        if label == "depth":
            _wall_case(pl, qa, qwall)
        print(f"[{label}] ok {r['s']} s, {len(r['rows'])} rows, max TCP z {P[:, 2].max():.3f}, "
              f"TCP within 2 cm of block: {int(inside.sum())} samples")


def _wall_case(pl, qa, qwall):
    r = pl.plan_joint(qa, qwall)
    print("[goal in wall] rows", None if r["rows"] is None else len(r["rows"]), "reason", r.get("reason"), "diag", r.get("diag"))
    print("[start check]", pl.check(qa))


if __name__ == "__main__":
    main()
