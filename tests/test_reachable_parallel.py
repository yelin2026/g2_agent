"""ik_unreachable 之后的“整串有没有逆解”检查（atoms._group_reachable）按转角并行（12-07）：结果和串行一样，够不着时更快。"""
import time

import numpy as np

import skills.atoms as A
from skills.planner import ArmPlanner
from tests.test_skills import LIM, PlannedCtx, World, fake_elbow, fake_ik


def _check(x, workers, ik=fake_ik, z=0.763):
    w = World()
    ctx = PlannedCtx(w)
    ctx.cfg.plan_workers = workers
    if ik is not fake_ik:
        ctx.planner = lambda obs, arm: ArmPlanner(ik, fake_elbow, LIM, ctx.cfg.tcp_offset)
    R = A.resolve_atom(ctx, w.obs(), "reach", {"arm": "right", "point": {"base": [x, 0.0, z]}, "approach": "top"}, [])
    return A._group_reachable(ctx, w.obs(), R, A._virtual_followers(R))


def test_reachable_same_as_serial(monkeypatch):
    monkeypatch.delenv("SKILL_PLAN_WORKERS", raising=False)
    for x in (0.5, 0.95, 1.2):
        assert _check(x, 1) == _check(x, 4), x
    assert _check(0.5, 4) is True and _check(1.2, 4) is False


def test_unreachable_parallel_is_faster(monkeypatch):
    monkeypatch.delenv("SKILL_PLAN_WORKERS", raising=False)

    def ik(pose, q, side):
        time.sleep(0.003)
        raise RuntimeError("no IK")
    t = []
    for w in (1, 4):
        t0 = time.monotonic()
        assert _check(0.5, w, ik=ik) is False
        t.append(time.monotonic() - t0)
    assert t[1] < t[0] * 0.6, t
