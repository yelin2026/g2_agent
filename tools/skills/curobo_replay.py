"""离线回放 cuRobo 场景（SKILL_CUROBO_DUMP=1 存下的 curobo_dump/scene_*.npz），不起仿真：
  - 按在线的清空方式（模型给的点 / 预抓取点 ±6 cm）和不清空各建一次场景；
  - 每个目标关节配置：场景碰撞 / 自碰穿透，哪些连杆撞了；
  - 夹爪中心下方的深度点最高高度（台面高度估计）。

  source $SIM/bin/geniesim-host-env.rc
  LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libcuda.so.1 python3.12 tools/skills/curobo_replay.py <回合目录>/curobo_dump/*.npz
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from skills.curobo_planner import CuroboArmPlanner  # noqa: E402


def link_hits(pl, q14):
    """场景碰撞穿透 > 0 的球按连杆汇总：{连杆: 最大穿透 m}。"""
    import torch
    cc = pl.cc
    q = torch.tensor([[pl._to_cu(q14)]], device=pl.device, dtype=torch.float32)
    dw, _ = cc.get_scene_self_collision_distance_from_joints(q)
    dw = dw.view(-1)
    kc = cc.kinematics.config.kinematics_config if hasattr(cc.kinematics, "config") else None
    idx_map = getattr(kc, "link_sphere_idx_map", None)
    names = {v: k for k, v in (getattr(kc, "link_name_to_idx_map", None) or {}).items()}
    out = {}
    for i in torch.nonzero(dw > 0).view(-1).tolist():
        ln = names.get(int(idx_map[i])) if idx_map is not None and i < idx_map.numel() else f"sphere{i}"
        out[ln] = max(out.get(ln, 0.0), round(float(dw[i]), 4))
    return out


def support_height(Z, tcp, r=0.08):
    """深度点云里夹爪中心水平 r 内、低于夹爪中心的点的最高 z（台面估计）。"""
    m = (np.abs(Z[:, 0] - tcp[0]) < r) & (np.abs(Z[:, 1] - tcp[1]) < r) & (Z[:, 2] < tcp[2] - 0.01)
    return round(float(Z[m, 2].max()), 3) if m.any() else None


def cloud(dmp):
    d, K, T = dmp["depth_m"], dmp["K"], dmp["T"]
    v, u = np.nonzero(d > 0)
    z = d[v, u]
    P = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z, z], 1)
    return P @ T[:3, :3].T + T[:3, 3]


def main(paths):
    pl = None
    for p in paths:
        dmp = dict(np.load(p))
        if pl is None:
            pl = CuroboArmPlanner(list(dmp["body"]))
        pl.set_locks(list(dmp["body"]))
        Z = cloud(dmp)
        print(f"=== {os.path.basename(p)}: {len(dmp['targets'])} targets, clear points {np.round(dmp['clear'], 3).tolist()}, "
              f"ok {dmp['ok'].tolist()}")
        for label, clear in (("live clear ±6 cm", list(dmp["clear"])), ("no clearing", [])):
            info = pl.update_scene(dmp["depth_m"], dmp["K"], dmp["T"], list(dmp["q14"]), clear_points=clear)
            print(f"  [{label}] mesh {info['mesh_vertices']} verts, robot px removed {info['robot_px_removed']}")
            print(f"    start {pl.check(list(dmp['q14']))} hits {link_hits(pl, list(dmp['q14']))}")
            for k, q in enumerate(dmp["targets"]):
                tp = pl.tool_poses(list(q))
                arm_tool = "gripper_l_center_link" if np.abs(np.asarray(q[:7]) - dmp["q14"][:7]).max() > 1e-3 else "gripper_r_center_link"
                tcp = np.asarray(tp[arm_tool])
                print(f"    target {k}: {arm_tool[8]} tcp {np.round(tcp, 3).tolist()} support z {support_height(Z, tcp)} "
                      f"check {pl.check(list(q))} hits {link_hits(pl, list(q))}")


if __name__ == "__main__":
    main(sys.argv[1:])
