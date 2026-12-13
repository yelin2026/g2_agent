"""机型（SKILL_ROBOT）：技能代码里和本体有关的少数几处按这里取，其余（原子操作、规划、规则）各机型共用。

  g2crsb90d（缺省）智元 G2 移动版：轮式底盘、5 自由度躯干（升降 / 前倾 / 转腰）、平行夹爪
  g1_dex1          宇树 G1 29 自由度 + Dex1 夹爪，腿式（GEAR-SONIC 全身控制），经 Agent2FootAct 的桥接到 G1 运行器
                   （maxinsights_sim_self tools/g1/a2a/）。和 G2 的差别：
                   - 底盘：腿走路。技能执行时不发“守底盘”的 POSE_DELTA（G1 上那会变成一个 base_goal、机器人迈步），
                     站稳交给全身控制器；navigate_to 把目标交给运行器自己的导航（nav_goal，按场景碰撞体 A* 绕障）
                   - 身体：只有腰（yaw / roll / pitch），没有升降 → 没有 set_posture；不推车 → 没有 push_base
                   - 相机：每帧的内外参由桥随图像给（observation images[*].calibration），不用静态标定
                   - URDF / 连杆名：Agent2FootAct robots/g1_dex1/g1_dex1_fixed.urdf（base_link = 骨盆），SKILL_URDF 给路径
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass(frozen=True)
class RobotProfile:
    name: str
    skill_config: str                      # configs/skills/ 下的缺省技能参数
    waist_yaw_joint: str                   # look_at 转的关节
    legged: bool = False
    # 这个机型没有的原子操作 → 给模型的原因
    unsupported: Dict[str, str] = field(default_factory=dict)
    base_hold: bool = True                 # 技能执行时每块带 POSE_DELTA 把底盘拉回（只对轮式有意义）
    # 严格模式下单个 base_move 路点的平移上限。G2 的 0.3 m 是轮式的限速保护（12-03 过门槛翻车）；G1 的 base_move 到桥那边
    # 变成运行器的 base_goal / nav_goal，由运行器闭环走、按场景碰撞体绕障并限速，所以放宽到 1.5 m（再远才要求用 navigate_to）
    base_move_max_m: float = 0.3
    static_calibration: bool = True        # 相机标定来自 Agent2Act 配置的 rgb_camera_calibration（否则用每帧观测里的）
    calib_from: Optional[str] = None       # 脚本规划器（参考解）没有标定时从哪个模型配置取


PROFILES = {
    "g2crsb90d": RobotProfile("g2crsb90d", "configs/skills/g2crsb90d.json", "idx05_body_joint5",
                              calib_from="configs/agent2act/g2crsb90d_gemini4argon.json"),
    "g1_dex1": RobotProfile(
        "g1_dex1", "configs/skills/g1_dex1.json", "waist_yaw_joint", legged=True,
        unsupported={"set_posture": "this robot has no body lift; squat is not available as a skill",
                     "push_base": "this robot does not push carts"},
        base_hold=False, static_calibration=False, base_move_max_m=1.5),
}


def current(name: Optional[str] = None) -> RobotProfile:
    n = name or os.environ.get("SKILL_ROBOT") or "g2crsb90d"
    if n not in PROFILES:
        raise ValueError(f"SKILL_ROBOT={n!r}: unknown robot (known: {', '.join(PROFILES)})")
    return PROFILES[n]
