"""G1（SKILL_ROBOT=g1_dex1）相关的部分：机型表、技能参数、给模型的说明、腿式 navigate_to 的跳步判断、按机型的 URDF FK。
不需要仿真 / Agent2Act。"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from navigation import legged as LEG
from navigation.arm_fk import ARM_PROFILES, UrdfFK
from skills import robot as RB
from skills.instructions import ATOM_LIST, SKILL_INSTRUCTIONS, skills_context
from skills.library import SkillConfig

ROOT = Path(__file__).resolve().parents[1]


def test_profiles():
    g2, g1 = RB.current("g2crsb90d"), RB.current("g1_dex1")
    assert not g2.legged and g2.base_hold and g2.static_calibration and not g2.unsupported
    assert g1.legged and not g1.base_hold and not g1.static_calibration
    assert set(g1.unsupported) == {"set_posture", "push_base"}
    assert g1.waist_yaw_joint == "waist_yaw_joint"
    with pytest.raises(ValueError):
        RB.current("nope")


def test_default_profile_is_g2(monkeypatch):
    monkeypatch.delenv("SKILL_ROBOT", raising=False)
    assert RB.current().name == "g2crsb90d"
    monkeypatch.setenv("SKILL_ROBOT", "g1_dex1")
    assert RB.current().legged


def test_g1_skill_config_loads():
    d = json.loads((ROOT / RB.current("g1_dex1").skill_config).read_text())
    c = SkillConfig.from_dict(d)
    assert c.gripper_open == 0.0 and c.gripper_closed == 1.0
    assert c.tcp_offset["left"] == [0.0, 0.0, 0.12]
    assert len(c.retract_joints["left"]) == 7 and len(c.carry_free_arm_joints["right"]) == 7
    assert c.is_empty(0.98) and not c.is_empty(0.6) and c.is_open(0.02)
    assert c.ik_joint_margin == {}


def test_instructions_drop_unsupported():
    g1 = RB.current("g1_dex1")
    txt = SKILL_INSTRUCTIONS(True, True, unsupported=g1.unsupported)
    assert "  set_posture:" not in txt and "  push_base:" not in txt and "  reach:" in txt
    full = SKILL_INSTRUCTIONS(True, True)
    assert "  set_posture:" in full and "  push_base:" in full


class _State:
    def __init__(self, calib=None, sizes=None):
        self.cfg = SkillConfig()
        self.calib = calib
        self.image_sizes = sizes or {}
        self.calls = self.failures = 0
        self.last = None


def test_skills_context_g1_sizes_and_available():
    g1 = RB.current("g1_dex1")
    ctx = skills_context(_State(sizes={"head": (1280, 720)}), True, True, 20, unsupported=g1.unsupported)
    assert ctx["image_sizes"]["head"] == [640, 360]
    assert "set_posture" not in ctx["available"] and "push_base" not in ctx["available"]
    assert set(ctx["available"]) == (set(ATOM_LIST) - {"set_posture", "push_base"}) | {"base_move"}


# ---- 腿式 navigate_to 的跳步判断
P = LEG.LeggedNavParams()


def test_legged_first_hop_far_faces_travel():
    what, d, _ = LEG.decide((0.0, 0.0, 0.0), (2.0, 2.0, None), 0, None, P)
    assert what == "move"
    assert math.isclose(d[0], 2.0, abs_tol=1e-6) and math.isclose(d[1], 2.0, abs_tol=1e-6)   # 当前骨盆系：前 2、左 2
    assert math.isclose(d[2], math.pi / 4, abs_tol=1e-6)


def test_legged_near_keeps_heading_and_given_yaw():
    what, d, _ = LEG.decide((0.0, 0.0, 0.3), (0.2, 0.1, None), 0, None, P)
    assert what == "move" and abs(d[2]) < 1e-9
    what, d, _ = LEG.decide((0.0, 0.0, 0.0), (1.0, 0.0, math.radians(90)), 0, None, P)
    assert math.isclose(d[2], math.pi / 2, abs_tol=1e-9)


def test_legged_arrival_blocked_and_budget():
    g = (1.0, 0.0, None)
    assert LEG.decide((0.9, 0.02, 0.0), g, 1, (0.0, 0.0, 0.0), P)[0] == "arrived"
    # 一跳下来几乎没动 → blocked
    assert LEG.decide((0.02, 0.0, 0.0), g, 1, (0.0, 0.0, 0.0), P)[:3:2] == ("failed", "blocked")
    # 动了但还远、跳数用完 → not_reached
    assert LEG.decide((0.5, 0.0, 0.0), g, P.max_hops, (0.2, 0.0, 0.0), P)[:3:2] == ("failed", "not_reached")
    # 给了终点朝向：位置到了朝向没到 → 再发一跳，只转身
    what, d, _ = LEG.decide((1.0, 0.0, 0.0), (1.0, 0.0, math.radians(90)), 1, (0.0, 0.0, 0.0), P)
    assert what == "move" and abs(d[0]) < 1e-9 and math.isclose(d[2], math.pi / 2, abs_tol=1e-9)
    # 第一跳定下的朝向后面不变
    what, d, _ = LEG.decide((0.5, 0.3, 0.0), (1.0, 0.0, None), 1, (0.0, 0.0, 0.0), P, fixed_yaw=0.0)
    assert what == "move" and abs(d[2]) < 1e-9
    assert LEG.decide(None, g, 0, None, P)[:3:2] == ("failed", "no_localization")


# ---- 按机型的 URDF FK（G1 连杆名；合成一条直链 URDF，不依赖 Agent2FootAct）
def _chain_urdf(tmp_path):
    names = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
    links = ['<link name="base_link"/>']
    joints = []
    for s, y in (("left", 0.1), ("right", -0.1)):
        parent = "base_link"
        for i, n in enumerate(names):
            links.append(f'<link name="{s}_{n}_link"/>')
            xyz = f"0 {y} 0.3" if i == 0 else "0.1 0 0"
            joints.append(f'<joint name="{s}_{n}_joint" type="revolute"><parent link="{parent}"/><child link="{s}_{n}_link"/>'
                          f'<origin xyz="{xyz}" rpy="0 0 0"/><axis xyz="0 1 0"/></joint>')
            parent = f"{s}_{n}_link"
        links.append(f'<link name="{s}_ee_link"/>')
        # ee 系 +z 指向手指方向（这里让它朝前：绕 y 转 +90°）
        joints.append(f'<joint name="{s}_ee_joint" type="fixed"><parent link="{parent}"/><child link="{s}_ee_link"/>'
                      f'<origin xyz="0.05 0 0" rpy="0 1.5707963 0"/></joint>')
    p = tmp_path / "g1_chain.urdf"
    p.write_text('<robot name="t">' + "".join(links + joints) + "</robot>")
    return p


def test_g1_arm_points(tmp_path):
    fk = UrdfFK(_chain_urdf(tmp_path), robot="g1_dex1")
    pts = fk.arm_points([0.0] * 14, [0.0, 0.0, 0.0])
    for side, y in (("left", 0.1), ("right", -0.1)):
        p = pts[side]
        assert len(p) == 8                                   # 肩 roll … 腕 yaw、ee、夹爪中心
        assert np.allclose(p[2], [0.3, y, 0.3])              # 下标 2 = 肘
        assert np.allclose(p[-2], [0.65, y, 0.3])            # ee
        assert np.allclose(p[-1], [0.77, y, 0.3], atol=1e-6)  # 夹爪中心 = ee +z 0.12（朝前）
    # 肘弯 90°：肘以后的点下移
    q = [0.0, 0.0, 0.0, math.pi / 2, 0.0, 0.0, 0.0] * 2
    p = fk.arm_points(q, [0.0] * 3)["left"]
    assert np.allclose(p[2], [0.3, 0.1, 0.3]) and p[3][2] < 0.25


def test_legged_open_loop_without_localization():
    """回合开头还没有位姿文件：相对目标开环发一跳，由运行器闭环走完；再被调用就算走完。"""
    what, d, why = LEG.decide(None, None, 0, None, P, open_loop=[1.2, 0.0, 0.3])
    assert (what, d, why) == ("move", [1.2, 0.0, 0.3], "open_loop")
    assert LEG.decide(None, None, 1, None, P, open_loop=[1.2, 0.0, 0.3])[0] == "arrived"
    # 一跳之后定位出现了（钩子开始写位姿文件）：开环任务没有世界系目标，照样算走完，不去算剩余距离
    assert LEG.decide((1.0, 0.1, 0.3), None, 1, (0.0, 0.0, 0.0), P, open_loop=[1.2, 0.0, 0.3])[0] == "arrived"
    assert LEG.decide((0.0, 0.0, 0.0), None, 0, None, P, open_loop=[1.2, 0.0, 0.3])[1] == [1.2, 0.0, 0.3]
    # 没有定位、也不是相对目标：照旧失败
    assert LEG.decide(None, (1.0, 0.0, None), 0, None, P)[:3:2] == ("failed", "no_localization")


def test_base_move_cap_per_robot():
    assert RB.current("g2crsb90d").base_move_max_m == 0.3
    assert RB.current("g1_dex1").base_move_max_m == 1.5
    txt = SKILL_INSTRUCTIONS(True, True, base_move_max_m=1.5)
    assert "at most 1.50 m per waypoint" in txt
    ctx = skills_context(_State(), True, True, 0, base_move_max_m=1.5)
    assert ctx["base_move_max_m"] == 1.5
    assert "base_move_max_m" not in skills_context(_State(), True, False, 0)


def test_truth_localizer_waits_once(tmp_path, monkeypatch):
    from navigation.sources import TruthLocalizer
    f = tmp_path / "targets.json"
    loc = TruthLocalizer(str(f), first_wait_s=0.5)
    assert loc.pose() is None                      # 一直没有文件：等满就放弃
    f.write_text(json.dumps({"base": {"pos": [1.0, 2.0, 0.8], "rot": [[0, -1, 0], [1, 0, 0], [0, 0, 1]]}}))
    p = loc.pose()
    assert p is not None and abs(p[0] - 1.0) < 1e-9 and abs(p[2] - math.pi / 2) < 1e-6


def test_arm_profiles_keys():
    assert set(ARM_PROFILES) == {"g2crsb90d", "g1_dex1"}
    assert len(ARM_PROFILES["g1_dex1"]["left"]) == 7 and len(ARM_PROFILES["g1_dex1"]["body"]) == 3
