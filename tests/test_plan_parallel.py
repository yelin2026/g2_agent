"""reach 候选并行（12-06）：fork 子进程里解出的规划和串行时完全一样（每个候选的随机初值相同）；预算到点子进程被杀、
判 ik_unreachable；开 cuRobo（free_path）时自动串行。"""
import time

import numpy as np
import pytest

import skills.atoms as A
import skills.library as L
from skills.planner import ArmPlanner
from tests.test_skills import LIM, PlannedCtx, World, fake_elbow, fake_ik


def _plan(x, workers, z=0.763, ik=fake_ik, **cfg):
    w = World()
    ctx = PlannedCtx(w)
    ctx.cfg.plan_workers = workers
    ctx.cfg.reach_fast_fail_miss_m = 0.0
    for k, v in cfg.items():
        setattr(ctx.cfg, k, v)
    if ik is not fake_ik:
        ctx.planner = lambda obs, arm: ArmPlanner(ik, fake_elbow, LIM, ctx.cfg.tcp_offset)
    R = A.resolve_atom(ctx, w.obs(), "reach", {"arm": "right", "point": {"base": [x, 0.0, z]}, "approach": "top"}, [])
    return A.plan_reach_group(ctx, w.obs(), R, A._virtual_followers(R))


def _same(a, b):
    assert a["yaw"] == b["yaw"] and a["tier"] == b["tier"] and a["cost"] == pytest.approx(b["cost"])
    np.testing.assert_allclose(a["offset"], b["offset"])
    assert len(a["entry"]) == len(b["entry"])
    np.testing.assert_allclose(np.asarray(a["entry"]), np.asarray(b["entry"]))
    for ra, rb in zip(a["follower_rows"], b["follower_rows"]):
        np.testing.assert_allclose(np.asarray(ra), np.asarray(rb))


def test_parallel_matches_serial_on_given_point(monkeypatch):
    monkeypatch.delenv("SKILL_PLAN_WORKERS", raising=False)
    _same(_plan(0.5, workers=1), _plan(0.5, workers=4))


def test_parallel_matches_serial_on_offset_candidates(monkeypatch):
    monkeypatch.delenv("SKILL_PLAN_WORKERS", raising=False)
    a, b = _plan(0.8995, workers=1), _plan(0.8995, workers=4)     # 差 0.5 cm：要靠 ±1 cm 偏移
    assert np.linalg.norm(b["offset"]) == pytest.approx(0.01)
    _same(a, b)


def test_env_overrides_workers(monkeypatch):
    monkeypatch.setenv("SKILL_PLAN_WORKERS", "1")
    assert A._plan_workers(L.SkillConfig()) == 1
    monkeypatch.setenv("SKILL_PLAN_WORKERS", "8")
    assert A._plan_workers(L.SkillConfig()) == 8


def slow_ik(pose, q, side):
    time.sleep(0.05)
    raise RuntimeError("no IK")


def test_budget_kills_workers_and_fails(monkeypatch):
    monkeypatch.delenv("SKILL_PLAN_WORKERS", raising=False)
    t0 = time.monotonic()
    with pytest.raises(L.SkillFailure) as e:
        _plan(0.5, workers=4, ik=slow_ik, plan_budget_s=1.0)
    assert e.value.reason == "ik_unreachable"
    assert time.monotonic() - t0 < 4.0                     # 串行时每个转角 61 × 0.05 s，12 个转角要 ~37 s
    assert any("budget" in t for t in e.value.details["tried"]) or e.value.details["planning_s"] >= 1.0


def test_unreachable_parallel_is_faster_than_serial(monkeypatch):
    monkeypatch.delenv("SKILL_PLAN_WORKERS", raising=False)

    def ik(pose, q, side):
        time.sleep(0.002)
        raise RuntimeError("no IK")
    t = []
    for w in (1, 4):
        t0 = time.monotonic()
        with pytest.raises(L.SkillFailure):
            _plan(0.5, workers=w, ik=ik, plan_budget_s=60.0)
        t.append(time.monotonic() - t0)
    assert t[1] < t[0] * 0.6, t


def test_random_seeds_use_quick_ik_home_seed_uses_full_ik():
    calls = {"full": 0, "quick": 0}

    def full(pose, q, side):
        calls["full"] += 1
        return fake_ik(pose, q, side)

    def quick(pose, q, side):
        calls["quick"] += 1
        return fake_ik(pose, q, side)
    pl = ArmPlanner(full, fake_elbow, LIM, {"right": [0, 0, 0.1], "left": [0, 0, 0.1]})
    pl.quick_ik = quick
    rot = np.diag([1.0, -1.0, -1.0])
    pl.branches(np.array([0.5, -0.2, 0.9]), rot, [np.array([0.5, -0.2, 1.0])], [0.0] * 14, "right", n=10)
    assert calls["quick"] == 10 and calls["full"] >= 1     # 当前姿态那个初值 + 直线反解每一步用完整逆解
