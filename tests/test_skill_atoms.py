"""A 轨原子操作（skills/atoms.py）离线测试：一串原子操作的组合（抓、放、开门）、失败时停在第几步、跨决策记忆、联合规划。
假仿真同 tests/test_skills.py。"""
import math

import numpy as np
import pytest

from skills import atoms as A
from skills import geometry as Gm
from skills import library as L
from tests.test_skills import (LIM, UP, FakeCtx, PlannedCtx, World, door_world, execute, execute_planned, fake_elbow,
                               fake_ik)


def run_seq(ctx, w, steps, planned=False, max_chunks=300):
    obs = w.obs()
    try:
        job = A.SequenceJob(ctx, obs, steps)
    except L.SkillFailure as f:
        return A.failed_job(ctx, steps, f)
    n = 0
    while True:
        ch = job.next_chunk(w.obs())
        if ch is None:
            return job
        if planned:
            execute_planned(w, ctx, ch)
        else:
            execute(w, ch)
        n += 1
        assert n < max_chunks


GRASP = lambda p, **kw: [("reach", {"arm": "right", "point": {"base": p}, "approach": "top", **kw}), ("approach", {}),
                         ("close_gripper", {}), ("move_hand", {"direction": "up", "distance_m": 0.10})]


def test_grasp_is_reach_approach_close_lift():
    w = World()
    w.objects["orange"] = np.array([0.55, -0.1, 0.9])
    ctx = FakeCtx(w)
    job = run_seq(ctx, w, GRASP([0.55, -0.1, 0.9]))
    assert job.result["result"] == "executed", job.result
    assert [s["skill"] for s in job.steps] == ["reach", "approach", "close_gripper", "move_hand"]
    assert w.held["right"] == "orange"
    assert w.objects["orange"][2] == pytest.approx(1.0, abs=1e-6)


def test_place_is_reach_above_lower_open_lift():
    w = World()
    w.objects["orange"] = np.array([0.55, -0.1, 0.9])
    ctx = FakeCtx(w)
    run_seq(ctx, w, GRASP([0.55, -0.1, 0.9]))
    # 放：夹爪中心对准台面点上方 5 cm（insert_m −0.05 = 停在点的上方），先停在再上方 10 cm，下放，松手，抬手
    job = run_seq(ctx, w, [("reach", {"point": {"base": [0.6, 0.1, 0.72]}, "approach": "top", "standoff_m": 0.10,
                                      "insert_m": -0.05, "arm": "right"}),
                           ("approach", {}), ("open_gripper", {}), ("move_hand", {"direction": "up", "distance_m": 0.1})])
    assert job.result["result"] == "executed", job.result
    assert w.held["right"] is None
    assert np.allclose(w.objects["orange"], [0.6, 0.1, 0.77], atol=1e-6)
    assert w.grip_meas[1] == pytest.approx(0.0)                       # reach 时拿着东西，没张开（松手在 open_gripper）


def test_failure_stops_at_that_step():
    w = World()
    w.objects["orange"] = np.array([0.55, -0.1, 0.9])
    ctx = FakeCtx(w)
    job = run_seq(ctx, w, GRASP([0.55, -0.2, 0.9]))                    # 指偏了：合空
    assert job.result["result"] == "failed" and job.result["reason"] == "closed_empty"
    assert job.result["failed_step"] == 3 and job.result["completed_steps"] == 2
    assert job.result["message"].startswith("step 3 (close_gripper)")
    assert [s["result"] for s in job.steps] == ["executed", "executed", "failed"]
    assert w.tcp["right"][2] == pytest.approx(0.9)                     # 第 4 步（抬起）没执行


def test_reach_unreachable_and_resolve_errors():
    w = World()
    ctx = FakeCtx(w)
    job = run_seq(ctx, w, [("reach", {"arm": "right", "point": {"base": [1.6, -0.1, 0.9]}})])
    assert job.result["reason"] == "ik_unreachable"
    job = run_seq(ctx, w, [("approach", {"arm": "left"})])            # 前面没有 reach，也没给 distance_m
    assert job.result["reason"] == "invalid_args"
    job = run_seq(ctx, w, [("move_hand", {"arm": "left", "direction": "sideways"})])
    assert job.result["reason"] == "invalid_args"
    job = run_seq(ctx, w, [("reach", {"point": {"base": [0.5, 0, 1]}, "speed": 3})])
    assert job.result["reason"] == "invalid_args"


def test_approach_remembers_reach_across_decisions():
    w = World()
    w.objects["orange"] = np.array([0.55, -0.1, 0.9])
    ctx = FakeCtx(w)
    run_seq(ctx, w, [("reach", {"arm": "right", "point": {"base": [0.55, -0.1, 0.9]}, "approach": "top"})])
    assert w.tcp["right"][2] == pytest.approx(0.9 + 0.12)
    job = run_seq(ctx, w, [("approach", {}), ("close_gripper", {})])  # 下一次决策：手默认上次那只，距离默认 reach 的 standoff
    assert job.result["result"] == "executed", job.result
    assert w.held["right"] == "orange"
    w.base = [0.2, 0.0, 0.0]                                          # 底盘动过：记忆作废
    run_seq(ctx, w, [("open_gripper", {"arm": "right"})])
    job = run_seq(ctx, w, [("approach", {"arm": "right"})])
    assert job.result["reason"] == "invalid_args"


def _door_steps(w, direction="left", target=80):
    u, v, _ = w.cam.project(w.door["handle0"])
    return [("reach", {"arm": "left", "point": {"camera": "head", "pixel": [u, v]}, "approach": "normal"}),
            ("approach", {}), ("close_gripper", {}), ("pull_arc", {"direction": direction, "target_deg": target})]


def test_open_door_as_atoms():
    w = door_world()
    ctx = FakeCtx(w)
    job = run_seq(ctx, w, _door_steps(w))
    assert job.result["result"] == "executed", job.result
    assert 70 <= w.door["angle"] <= 92
    reach = job.steps[0]
    assert reach["surface"]["kind"] == "vertical" and np.allclose(reach["surface"]["normal_base"], [-1, 0, 0], atol=0.03)
    assert job.steps[3]["radius_prior_source"] == "depth_edge"
    assert "door_angle" not in str(job.result)                        # 技能不报门的角度


def test_open_door_wrong_direction_fails_and_pull_needs_grasp():
    w = door_world()
    ctx = FakeCtx(w)
    job = run_seq(ctx, w, _door_steps(w, "right"))
    assert job.result["result"] == "failed" and job.result["failed_step"] == 4
    assert job.result["reason"] in ("slipped", "blocked", "no_progress")
    assert w.door["angle"] < 45
    w2 = door_world()
    job = run_seq(FakeCtx(w2), w2, [("pull_arc", {"arm": "left", "direction": "left"})])
    assert job.result["reason"] == "not_holding"


def test_pull_arc_in_a_later_decision_uses_remembered_surface():
    w = door_world()
    w.door["H"] = np.array([0.8, 0.3, 1.05])                           # 真半径 0.55，门面延伸到看不到门边：用先验，靠反馈修正
    from tests.test_skills import render_plane_scene
    w.depth = render_plane_scene(w.cam, plane_x=0.8, y_range=(-0.3, 0.9), z_range=(0.85, 1.25))
    ctx = FakeCtx(w)
    steps = _door_steps(w, target=70)
    run_seq(ctx, w, steps[:3])
    job = run_seq(ctx, w, steps[3:])
    assert job.result["result"] == "executed", job.result
    assert w.door["angle"] >= 60


def test_retract_carry_look_at_shake_and_both_hands():
    w = World()
    w.objects["orange"] = np.array([0.55, -0.1, 0.9])
    ctx = FakeCtx(w)
    run_seq(ctx, w, GRASP([0.55, -0.1, 0.9]))
    job = run_seq(ctx, w, [("shake", {"arm": "right", "angle_deg": 20, "times": 2})])
    assert job.result["result"] == "executed", job.result
    job = run_seq(ctx, w, [("retract", {"arm": "both"})])
    assert job.result["result"] == "executed" and job.steps[0]["carry"] == ["right"]
    assert np.allclose(w.tcp["right"], ctx.cfg.carry_tcp["right"])
    job = run_seq(ctx, w, [("look_at", {"yaw_deg": 30})])
    assert job.result["result"] == "executed"
    job = run_seq(ctx, w, [("look_at", {"yaw_deg": 200})])
    assert job.result["reason"] == "out_of_range"
    job = run_seq(ctx, w, [("move_both_hands", {"direction": "up", "distance_m": 0.1})])
    assert job.result["reason"] == "not_holding"                       # 左手没拿东西


def test_push_base():
    w = World()
    w.grip_meas = [-0.6, -0.6]
    ctx = FakeCtx(w)
    job = run_seq(ctx, w, [("push_base", {"goal": (1.0, 0.5, 0.0)})])
    assert job.result["result"] == "executed", job.result
    assert math.hypot(w.base[0] - 1.0, w.base[1] - 0.5) < ctx.cfg.cart_tol_m
    w3 = World()
    job = run_seq(FakeCtx(w3), w3, [("push_base", {"goal": (1.0, 0.0, 0.0)})])
    assert job.result["reason"] == "not_holding"


# ================================================================= 联合规划（带规划器）
def test_joint_plan_whole_grasp_sequence():
    w = World()
    w.objects["orange"] = np.array([0.55, -0.1, 0.9])
    ctx = PlannedCtx(w)
    w.rot["right"] = L.grasp_rotation([0, 0, -1], [0.55, -0.1, 0.9])   # 假仿真不算姿态
    job = run_seq(ctx, w, GRASP([0.55, -0.1, 0.9]), planned=True)
    assert job.result["result"] == "executed", job.result
    assert job.steps[0]["plan"]["jointly_planned"] == ["approach", "move_hand"]
    assert w.held["right"] == "orange"
    assert w.objects["orange"][2] == pytest.approx(1.0, abs=1e-6)


def test_joint_plan_rejects_sequence_whose_later_step_is_unreachable():
    w = World()
    ctx = PlannedCtx(w)
    # 抓得到，但之后往前推 50 cm 超出（假逆解够 0.9 m）：整串解不通，一步都不执行
    steps = GRASP([0.55, -0.1, 0.9])
    steps[-1] = ("move_hand", {"direction": "forward", "distance_m": 0.5})
    tcp0 = w.tcp["right"].copy()
    job = run_seq(ctx, w, steps, planned=True)
    assert job.result["reason"] == "ik_unreachable" and job.result["failed_step"] == 1
    assert job.chunks == 0 and np.allclose(w.tcp["right"], tcp0)


def test_single_reach_reserves_approach_and_lift():
    w = World()
    ctx = PlannedCtx(w)
    # 单独给 reach：按“贴近 + 抬起”预留可行性规划，但只执行 reach 本身
    w.rot["right"] = L.grasp_rotation([0, 0, -1], [0.6, -0.1, 0.9])
    job = run_seq(ctx, w, [("reach", {"arm": "right", "point": {"base": [0.6, -0.1, 0.9]}, "approach": "top"})],
                  planned=True)
    assert job.result["result"] == "executed", job.result
    assert job.steps[0]["plan"]["jointly_planned"] == []
