"""A 轨原子操作（skills/atoms.py）离线测试：一串原子操作的组合（抓、放、开门）、失败时停在第几步、跨决策记忆、联合规划。
假仿真同 tests/test_skills.py。"""
import math

import numpy as np
import pytest

from skills import atoms as A
from skills import geometry as Gm
from skills import library as L
from skills.planner import ArmPlanner
from tests.test_skills import (LIM, UP, FakeCtx, PlannedCtx, World, door_world, execute, execute_planned, fake_elbow,
                               fake_ik)


def run_seq(ctx, w, steps, planned=False, max_chunks=300, on_chunk=None):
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
        if isinstance(ch, dict) and ch.get("kind") == "body":            # set_posture
            w.body = list(ch["target"])
            n += 1
            continue
        for c in (ch["items"] if isinstance(ch, dict) and ch.get("kind") == "pair" else [ch]):   # both_arms 合成的一块
            if planned:
                execute_planned(w, ctx, c)
            else:
                execute(w, c)
        if on_chunk is not None:
            on_chunk(w, ch)
        if getattr(w, "floor_z", None) is not None:                      # 假的“插不进去”：手到不了这个高度以下
            for a in L.ARMS:
                if w.tcp[a][2] < w.floor_z:
                    w.tcp[a][2] = w.floor_z
                    if w.held[a]:
                        w.objects[w.held[a]] = w.tcp[a].copy()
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
    w.grip_cmd = [-0.91, -0.91]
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


# ================================================================= 四条规则
def test_rule1_skills_cannot_read_ground_truth(tmp_path, monkeypatch):
    from skills import truth_guard as TG
    TG.install()
    f = tmp_path / "states.jsonl"
    f.write_text("{}\n")
    open(f).close()                                                    # 技能外：放行
    with TG.active():
        with pytest.raises(TG.TruthAccessError):
            open(f)
        tg = tmp_path / "targets.json"
        tg.write_text("{}")
        monkeypatch.setenv("BMK_TARGET_FILE", str(tg))
        with pytest.raises(TG.TruthAccessError):
            open(tg)
        monkeypatch.setattr(TG, "ALLOWED_CALLERS", ("tests/test_skill_atoms.py",))   # 导航定位那样的白名单调用方
        open(tg).close()
    from skills.oracle import GtProvider
    gt = GtProvider({}, str(tg), str(tmp_path), set())
    with TG.active():
        with pytest.raises(TG.TruthAccessError):
            gt.targets(wait_s=0)


def test_rule1_static_no_truth_interfaces_in_skill_code():
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1] / "skills"
    banned = ("get_object_pose", "get_object_size", "get_articulation_joint_info", "grasp_annotation", "states.jsonl",
              "BMK_TARGET_FILE", "from .oracle", "import oracle", "GtProvider", "extra_checkers")
    for name in ("atoms.py", "library.py", "planner.py", "geometry.py", "instructions.py"):
        src = (root / name).read_text(encoding="utf-8")
        for b in banned:
            assert b not in src, f"{name} mentions {b}"


def _planned_reach(x, P_z=0.763):
    w = World()
    ctx = PlannedCtx(w)
    R = A.resolve_atom(ctx, w.obs(), "reach", {"arm": "right", "point": {"base": [x, 0.0, P_z]}, "approach": "top"}, [])
    return ctx, w, R


def test_rule2_candidates_only_near_the_given_point():
    # 假逆解够到离 (0,0,1) 0.9 m；整串（进入点 / 预抓取 / 接触 / 抬起）离它最远约 sqrt(r² + 0.1²)
    ctx, w, R = _planned_reach(0.8995)                                 # 差 0.5 cm 够不着：±1 cm 偏移能修正
    plan = A.plan_reach_group(ctx, w.obs(), R, A._virtual_followers(R))
    assert np.linalg.norm(plan["offset"]) == pytest.approx(0.01)
    ctx, w, R = _planned_reach(0.95)                                   # 差 5 cm：不修正，失败
    with pytest.raises(L.SkillFailure) as e:
        A.plan_reach_group(ctx, w.obs(), R, A._virtual_followers(R))
    assert e.value.reason == "ik_unreachable"
    ctx, w, R = _planned_reach(0.80)                                   # 够得着：用模型给的点本身
    plan = A.plan_reach_group(ctx, w.obs(), R, A._virtual_followers(R))
    assert np.linalg.norm(plan["offset"]) == 0.0


def test_rule2_rotation_candidates():
    cfg = L.SkillConfig()
    top = {"rot": L.grasp_rotation([0, 0, -1], [0.5, 0, 0.9]), "z": np.array([0, 0, -1.0]), "yaw_given": False}
    assert len(A._reach_rotations(cfg, top)) == 12                    # 0–165°，每 15°
    given = dict(top, yaw_given=True)
    angs = sorted(a for a, _ in A._reach_rotations(cfg, given))
    assert min(angs) == -30 and max(a for a in angs if a < 100) == 30  # 给了朝向：只在 ±30° 内（加 180° 翻转）


def test_rule3_failures_do_not_say_how_to_fix():
    w = World()
    ctx = PlannedCtx(w)
    job = run_seq(ctx, w, [("reach", {"arm": "right", "point": {"base": [1.4, 0.0, 0.8]}})], planned=True)
    msg = job.result["message"].lower()
    assert job.result["reason"] == "ik_unreachable"
    for hint in ("closer", "instead", "try", "should", "other arm", "choose"):
        assert hint not in msg, msg


def test_rule4_pull_arc_does_not_report_door_angle_to_the_model():
    w = door_world()
    ctx = FakeCtx(w)
    job = run_seq(ctx, w, _door_steps(w))
    step = job.steps[3]
    assert set(step) - {"skill", "result", "pull_steps", "skipped_arc_points", "radius_prior_source", "trace"} == set()
    # trace（手绕估计转轴走过的角度）只进日志：启动器给模型的 skill_finished 里去掉 trace


def test_sensitivity_noise_moves_gt_point_and_flips_direction():
    from skills.oracle import GtProvider
    gt = GtProvider({"task": "x"}, "", "", set(), noise="reach.point=0.05,pull_arc.direction=flip", seed=3)
    args, used = gt._apply_noise("reach", {"point": {"base": [0.5, 0.0, 0.9]}, "approach": "top"}, ["reach.point"])
    p = np.array(args["point"]["base"])
    assert np.linalg.norm(p - [0.5, 0, 0.9]) == pytest.approx(0.05, abs=1e-4) and p[2] == pytest.approx(0.9)
    assert "reach.point~0.05" in used
    args, used = gt._apply_noise("pull_arc", {"direction": "left"}, ["pull_arc.direction"])
    assert args["direction"] == "right"
    args, used = gt._apply_noise("reach", {"point": {"base": [0.5, 0, 0.9]}}, [])   # 没换成真值的参数不加噪声
    assert args["point"]["base"] == [0.5, 0, 0.9]


def test_reach_falls_back_to_straight_moves_only_when_every_pose_is_reachable():
    w = World()
    ctx = PlannedCtx(w)
    # 规划器约束全部不满足（肘部永远内收），但每个位姿都有逆解：退回直线移动，结果里标出来
    ctx.planner = lambda obs, arm: ArmPlanner(fake_ik, lambda q, side: 0.0, LIM, ctx.cfg.tcp_offset)
    w.rot["right"] = L.grasp_rotation([0, 0, -1], [0.55, -0.1, 0.9])
    job = run_seq(ctx, w, [("reach", {"arm": "right", "point": {"base": [0.55, -0.1, 0.9]}, "approach": "top"})],
                  planned=True)
    assert job.result["result"] == "executed", job.result
    assert job.steps[0]["plan"]["tier"] == "cartesian_fallback"


def test_retract_reports_blocked_free_arm():
    w = World()
    ctx = PlannedCtx(w)
    job = run_seq(ctx, w, [("retract", {"arm": "left"})], planned=True)   # 假仿真不动关节：没收回来
    assert job.result["reason"] == "blocked"


def test_holding_uses_command_not_just_measured_opening():
    w = World()
    ctx = FakeCtx(w)
    w.grip_cmd, w.grip_meas = [0.0, -0.91], [0.0, -0.001]            # 右手指令合着、夹着粗东西读数接近全开：算握着
    assert A.holding(ctx, w.obs(), "right")
    assert not A.holding(ctx, w.obs(), "left")                         # 指令张开：没握
    w.grip_meas = [0.0, -0.91]                                         # 合到底：空的
    assert not A.holding(ctx, w.obs(), "right")


def test_planning_budget_stops_search():
    ctx, w, R = _planned_reach(0.80)
    ctx.cfg.plan_budget_s = 0.0                                        # 预算用完：不再试候选，直接报 ik_unreachable
    with pytest.raises(L.SkillFailure) as e:
        A.plan_reach_group(ctx, w.obs(), R, A._virtual_followers(R))
    assert e.value.reason == "ik_unreachable" and "budget" in " ".join(e.value.details["tried"])


def test_one_pass_prefers_strict_tier():
    ctx, w, R = _planned_reach(0.80)
    plan = A.plan_reach_group(ctx, w.obs(), R, A._virtual_followers(R))
    assert plan["tier"] == "strict"                                   # 严格档解得出就用严格档



# ================================================================= 搬运保持姿态、圆弧容忍、insert、both_arms
def _side_grasped_orange(w, ctx):
    """侧抓（手指水平朝前）拿着橘子。"""
    w.objects["orange"] = np.array([0.55, -0.1, 0.9])
    job = run_seq(ctx, w, [("reach", {"arm": "right", "point": {"base": [0.55, -0.1, 0.9]}, "approach": "front"}),
                           ("approach", {}), ("close_gripper", {})])
    assert job.result["result"] == "executed", job.result
    return w.rot["right"].copy()


def test_place_keeps_held_object_orientation():
    w = World()
    ctx = FakeCtx(w)
    rot0 = _side_grasped_orange(w, ctx)
    assert abs(rot0[2, 2]) < 0.1                                        # 夹爪轴水平
    job = run_seq(ctx, w, [("reach", {"point": {"base": [0.6, 0.1, 0.72]}, "standoff_m": 0.10, "insert_m": -0.05}),
                           ("approach", {}), ("open_gripper", {})])
    assert job.result["result"] == "executed", job.result
    assert np.allclose(w.rot["right"], rot0, atol=1e-6)                 # 没转手：东西保持原来的姿态
    assert np.allclose(w.objects["orange"], [0.6, 0.1, 0.77], atol=1e-6)   # 竖直下放到台面点上方 5 cm


def test_keep_orientation_candidates_turn_about_vertical_only():
    cfg = L.SkillConfig()
    rot = L.grasp_rotation([1, 0, 0], [0.5, 0, 0.9])
    R = {"rot": rot, "z": np.array([0, 0, -1.0]), "yaw_given": False, "keep_orientation": True}
    rots = A._reach_rotations(cfg, R)
    assert len(rots) == 13                                              # 0 和 ±15…±90
    for _, r in rots:
        assert abs(r[2, 2] - rot[2, 2]) < 1e-9                          # 绕竖直轴转：夹爪轴的高度分量不变


def test_pull_arc_skips_a_few_unsolvable_points():
    w = door_world()
    ctx = FakeCtx(w)
    steps = _door_steps(w)
    run_seq(ctx, w, steps[:3])
    orig, calls = ctx.compile, {"n": 0}

    def flaky(obs, wps):
        calls["n"] += 1
        if calls["n"] in (2, 3):                                        # 圆弧上第 2、3 个点解不出
            raise L.SkillFailure("ik_unreachable", "no IK")
        return orig(obs, wps)
    ctx.compile = flaky
    job = run_seq(ctx, w, steps[3:])
    assert job.result["result"] == "executed", job.result
    assert job.steps[0]["skipped_arc_points"] == 2
    w2 = door_world()
    ctx2 = FakeCtx(w2)
    run_seq(ctx2, w2, steps[:3])
    o2 = ctx2.compile
    ctx2.compile = lambda obs, wps: (_ for _ in ()).throw(L.SkillFailure("ik_unreachable", "no IK"))
    job = run_seq(ctx2, w2, steps[3:])
    assert job.result["reason"] == "ik_unreachable"                     # 连续 3 次解不出才停


def test_insert_goes_straight_and_reports_depth():
    w = World()
    ctx = FakeCtx(w)
    w.objects["peg"] = np.array([0.55, -0.1, 0.9])
    run_seq(ctx, w, GRASP([0.55, -0.1, 0.9]))
    rot0 = w.rot["right"].copy()
    job = run_seq(ctx, w, [("insert", {"point": {"base": [0.6, 0.0, 0.85]}, "depth_m": 0.04})])
    assert job.result["result"] == "executed", job.result
    assert job.steps[0]["inserted_m"] == pytest.approx(0.04, abs=1e-6)
    assert np.allclose(w.objects["peg"], [0.6, 0.0, 0.81], atol=1e-6) and np.allclose(w.rot["right"], rot0)
    w.floor_z = 0.83                                                    # 插到一半被挡
    job = run_seq(ctx, w, [("move_hand", {"direction": "up", "distance_m": 0.1}),
                           ("insert", {"point": {"base": [0.6, 0.0, 0.85]}, "depth_m": 0.04})])
    assert job.result["reason"] == "blocked" and job.result["failed_step"] == 2
    assert job.result["inserted_m"] == pytest.approx(0.02, abs=1e-6)     # 停在插入口下 2 cm，差 2 cm 没插到位
    w3 = World()
    job = run_seq(FakeCtx(w3), w3, [("insert", {"arm": "right", "point": {"base": [0.6, 0.0, 0.85]}})])
    assert job.result["reason"] == "not_holding"


def test_both_arms_move_together_and_report_which_arm_failed():
    w = World()
    ctx = FakeCtx(w)
    def merge(a, b):                                                    # 同启动器：每只手的夹爪取自己那一块
        if a["kind"] == "grip" and b["kind"] == "grip":
            return {"kind": "grip", "grips": [a["grips"][0], b["grips"][1]]}
        return {"kind": "pair", "items": [a, b]}
    ctx.merge_arm_chunks = merge
    w.objects["box_l"] = np.array([0.5, 0.2, 0.9])
    w.objects["box_r"] = np.array([0.5, -0.2, 0.9])
    job = run_seq(ctx, w, [("both_arms", {"left": {"reach": {"point": {"base": [0.5, 0.2, 0.9]}, "approach": "top"}},
                                          "right": {"reach": {"point": {"base": [0.5, -0.2, 0.9]}, "approach": "top"}}}),
                           ("both_arms", {"left": {"approach": {}}, "right": {"approach": {}}}),
                           ("both_arms", {"left": {"close_gripper": {}}, "right": {"close_gripper": {}}})])
    assert job.result["result"] == "executed", job.result
    assert w.held == {"left": "box_l", "right": "box_r"}
    assert set(job.steps[0]["arms"]) == {"left", "right"}
    job = run_seq(ctx, w, [("both_arms", {"left": {"move_hand": {"direction": "up", "distance_m": 0.1}},
                                          "right": {"reach": {"point": {"base": [1.7, -0.2, 0.9]}}}})])
    assert job.result["reason"] == "ik_unreachable" and job.result["arm"] == "right"
    job = run_seq(ctx, w, [("both_arms", {"left": {"pull_arc": {"direction": "left"}}})])
    assert job.result["reason"] == "invalid_args"



# ================================================================= set_gripper、push_arc、wipe、give、set_posture
def test_set_gripper_partial_closure():
    w = World()
    ctx = FakeCtx(w)
    job = run_seq(ctx, w, [("set_gripper", {"arm": "right", "closure": 0.4})])
    assert job.result["result"] == "executed", job.result
    assert w.grip_cmd[1] == pytest.approx(0.4 * ctx.cfg.gripper_closed)
    job = run_seq(ctx, w, [("set_gripper", {"arm": "right", "closure": 1.5})])
    assert job.result["reason"] == "invalid_args"


def test_push_arc_pushes_along_the_arc_away_from_the_robot():
    # 往外开的门（推开）：手贴到门面（reach normal + approach，不合爪），沿圆弧往离开机器人的方向推
    w = door_world()
    w.reach = 1.3                                                      # 往外推时手要伸得更远
    ctx = FakeCtx(w)
    u, v, _ = w.cam.project(w.door["handle0"])
    run_seq(ctx, w, [("reach", {"arm": "left", "point": {"camera": "head", "pixel": [u, v]}, "approach": "normal"}),
                     ("approach", {})])
    w.door["grasped_by"] = "left"                                      # 假仿真：手贴着门推时门跟着手走
    x0 = w.tcp["left"][0]
    job = run_seq(ctx, w, [("push_arc", {"arm": "left", "direction": "left", "target_deg": 40})])
    assert job.result["result"] == "executed", job.result
    assert w.tcp["left"][0] > x0 + 0.1                                 # 往前推（离开机器人）
    assert 30 <= w.door["angle"] <= 50


def test_wipe_rasters_the_area():
    w = World()
    ctx = FakeCtx(w)
    seen = []
    c0 = w.tcp["right"].copy()
    job = run_seq(ctx, w, [("wipe", {"arm": "right", "size_m": [0.2, 0.1], "passes": 3, "press_m": 0.01})],
                  on_chunk=lambda ww, ch: seen.append(ww.tcp["right"].copy()))
    assert job.result["result"] == "executed", job.result
    assert job.steps[0]["strokes_done"] == 3
    pts = np.array(seen)
    assert pts[:, 1].max() - pts[:, 1].min() == pytest.approx(0.2, abs=1e-6)   # 左右擦满 20 cm
    assert pts[:, 2].min() == pytest.approx(c0[2] - 0.01, abs=1e-6)          # 往下压 1 cm
    assert np.allclose(w.tcp["right"], c0)                                    # 回到起点


def test_give_releases_when_pulled_and_fails_when_nobody_takes():
    w = World()
    ctx = FakeCtx(w)
    w.objects["cup"] = np.array([0.55, -0.1, 0.9])
    run_seq(ctx, w, GRASP([0.55, -0.1, 0.9]))
    polls = {"n": 0}

    def person(ww, ch):
        if ch.get("kind") == "grip" and ch["grips"][1] < -0.5:            # 等人接的那几拍
            polls["n"] += 1
            if polls["n"] == 3:
                ww.tcp["right"] = ww.tcp["right"] + np.array([0.03, 0, 0])   # 第 3 拍对方拉了一下
    job = run_seq(ctx, w, [("give", {"point": {"base": [0.6, -0.2, 1.0]}, "timeout_s": 10})], on_chunk=person)
    assert job.result["result"] == "executed", job.result
    assert job.steps[0]["handed_over"] and w.held["right"] is None
    w2 = World()
    ctx2 = FakeCtx(w2)
    w2.objects["cup"] = np.array([0.55, -0.1, 0.9])
    run_seq(ctx2, w2, GRASP([0.55, -0.1, 0.9]))
    job = run_seq(ctx2, w2, [("give", {"point": {"base": [0.6, -0.2, 1.0]}, "timeout_s": 2})])
    assert job.result["reason"] == "not_taken" and w2.held["right"] == "cup"


def test_set_posture_height_and_lean():
    w = World()
    w.body = [-0.85, 1.7, -0.85, 0.0, 0.3]
    ctx = FakeCtx(w)
    ctx.body_now = lambda obs: list(w.body)
    ctx.body_limits = lambda: [(-1.06, 0.0), (0.0, 2.65), (-1.91, 1.57), (-0.43, 0.43), (-3.05, 3.05)]
    ctx.body_chunk = lambda obs, target, dur: {"kind": "body", "target": list(target)}
    job = run_seq(ctx, w, [("set_posture", {"height": "low", "lean_deg": 20})])
    assert job.result["result"] == "executed", job.result
    a = -w.body[0]
    assert w.body[1] == pytest.approx(2 * a) and w.body[2] == pytest.approx(-a + math.radians(20))
    assert w.body[4] == 0.3                                            # 转腰不动
    assert job.steps[0]["hip_height_m"] == pytest.approx(0.144 + 0.74 * math.cos(0.85) - 0.12, abs=1e-3)
    job = run_seq(ctx, w, [("set_posture", {"height_delta_m": -0.15})])  # 比最低还低：越界
    assert job.result["reason"] == "out_of_range"
