"""躯干碰撞球替换前后对比（离线回放 curobo_dump）：起点 / 目标是否自碰，规划出的路径上夹爪 / 小臂离躯干（拟合的真实凸包球）最近多少。
  CUROBO_TORSO_SPHERES=none python3.12 tools/skills/curobo_torso_check.py <dump.npz>…   # 原配置
  python3.12 tools/skills/curobo_torso_check.py <dump.npz>…                            # 拟合球
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from skills.curobo_planner import CuroboArmPlanner  # noqa: E402

REAL = json.load(open(os.path.join(os.path.dirname(os.path.dirname(HERE)), "configs/curobo/g2_crsb90d_torso_spheres.json")))["body_link5"]


def torso_gap(pl, q14):
    """各连杆球到“真实躯干”（拟合球，放在 body_link5 系，经 cuRobo FK 变到 base_link）的最小间隙。"""
    import torch
    cc = pl.cc
    kc = cc.kinematics.config.kinematics_config
    idx = kc.link_sphere_idx_map.cpu().numpy()
    names = {v: k for k, v in kc.link_name_to_idx_map.items()}
    st = cc.get_kinematics(torch.tensor([[pl._to_cu(q14)]], device=pl.device, dtype=torch.float32))
    S = st.robot_spheres.view(-1, 4).cpu().numpy()
    tor = [i for i in range(len(S)) if names.get(int(idx[i]), "") == "body_link5" and S[i, 3] > 0]
    # 身体俯仰 j1+j2+j3 = 0、转腰 0 时躯干竖直不转：body_link5 系到 base_link 只差平移。由 cuRobo 自己的躯干球反推平移
    k0 = int(np.argmin([abs(S[i, 3] - REAL[0]["radius"]) + abs(S[i, 3] - 0.0792) * 0 for i in tor]))
    if len(tor) == len(REAL):                                   # 已经换成拟合球：直接用
        C, r = S[tor, :3], S[tor, 3]
    else:                                                      # 原配置 2 个球，局部中心 (0, 0, 0.065)
        t = S[tor[0], :3] - np.array([0.0, 0.0, 0.065])
        C = np.array([s["center"] for s in REAL]) + t
        r = np.array([s["radius"] for s in REAL])
    best = (9.0, "")
    for i, (x, y, z, rad) in enumerate(S):
        n = names.get(int(idx[i]), "")
        if rad <= 0 or not any(k in n for k in ("arm_l_link4", "arm_l_link5", "arm_l_link6", "arm_l_link7", "gripper_l",
                                                  "arm_r_link4", "arm_r_link5", "arm_r_link6", "arm_r_link7", "gripper_r")):
            continue
        g = float((np.linalg.norm(C - [x, y, z], axis=1) - r - rad).min())
        if g < best[0]:
            best = (g, n)
    return round(best[0], 3), best[1]


def main(paths):
    pl = None
    for p in paths:
        d = dict(np.load(p))
        if pl is None:
            pl = CuroboArmPlanner(list(d["body"]))
        pl.set_locks(list(d["body"]))
        pl.update_scene(d["depth_m"], d["K"], d["T"], list(d["q14"]), clear_points=list(d["clear"]))
        print(f"=== {p.split('/out/')[-1]}")
        print("  start", pl.check(list(d["q14"])), "torso gap", torso_gap(pl, list(d["q14"])))
        for q in d["targets"]:
            print("  target", pl.check(list(q)), "torso gap", torso_gap(pl, list(q)))
            r = pl.plan_joint(list(d["q14"]), list(q))
            if r["rows"] is None:
                print("  plan FAIL", r["reason"], r.get("diag"))
                continue
            gaps = [torso_gap(pl, row) for row in r["rows"]]
            g = min(gaps)
            print(f"  plan ok {r['s']} s, {len(r['rows'])} rows; min gap to real torso along path {g}")


if __name__ == "__main__":
    main(sys.argv[1:])
