"""reach 快速失败（12-04）：位置都到不了时不搜满规划预算；结果和搜满时一样（ik_unreachable），能靠 ±1–2 cm 偏移修正的点不误判。"""
import time

import numpy as np
import pytest

import skills.atoms as A
import skills.library as L
from skills.planner import ArmPlanner, position_miss
from tests.test_skills import LIM, PlannedCtx, World, fake_elbow, fake_ik

C = np.array([0.0, 0.0, 1.0])     # 假逆解：末端位置离 C 0.9 m 以内可达


def fake_tcp(q14, side, center=C):
    """和 fake_ik 一致的假正运动学：关节 0–2 映射成离球心 0.9·tanh(r/0.9) 的点（可达区域 = 0.9 m 的球，导数处处不为 0）。"""
    s = slice(0, 7) if side == "left" else slice(7, 14)
    d = np.asarray(q14[s][:3], float) - C
    n = float(np.linalg.norm(d)) or 1e-9
    return center + d / n * 0.9 * np.tanh(n / 0.9)


class FastCtx(PlannedCtx):
    def planner(self, obs, arm):
        pl = ArmPlanner(fake_ik, fake_elbow, LIM, self.cfg.tcp_offset)
        d = float(self.cfg.tcp_offset[arm][2])
        # 从上往下抓：夹爪中心在末端下方 d，夹爪中心的可达区域 = 球心下移 d 的同半径球
        pl.tcp_pos = lambda q, side: fake_tcp(q, side, center=C - np.array([0.0, 0.0, d]))
        return pl


def _reach(x, z=0.763):
    w = World()
    ctx = FastCtx(w)
    R = A.resolve_atom(ctx, w.obs(), "reach", {"arm": "right", "point": {"base": [x, 0.0, z]}, "approach": "top"}, [])
    return ctx, w, R


def test_position_miss_matches_reachable_ball():
    home = [0.0] * 14
    assert position_miss(fake_tcp, home, "right", [0.5, 0.0, 1.0], LIM) < 0.02
    assert position_miss(fake_tcp, home, "right", [1.5, 0.0, 1.0], LIM) == pytest.approx(0.6, abs=0.02)


def test_far_point_fails_fast_with_same_reason():
    ctx, w, R = _reach(1.6)
    t0 = time.monotonic()
    with pytest.raises(L.SkillFailure) as e:
        A.plan_reach_group(ctx, w.obs(), R, A._virtual_followers(R))
    assert e.value.reason == "ik_unreachable" and "no collision-free configuration" in e.value.message
    assert e.value.details["_fast_fail"] and time.monotonic() - t0 < 5.0
    assert not any(k.startswith("_") for k in L._clean({k: v for k, v in e.value.details.items() if not k.startswith("_")}))


def test_point_fixed_by_offset_is_not_fast_failed():
    ctx, w, R = _reach(0.8995)            # 差 0.5 cm：±1 cm 偏移能修正（同 test_rule2_candidates_only_near_the_given_point）
    plan = A.plan_reach_group(ctx, w.obs(), R, A._virtual_followers(R))
    assert np.linalg.norm(plan["offset"]) == pytest.approx(0.01)


def test_fast_fail_off_keeps_old_behaviour():
    ctx, w, R = _reach(1.6)
    ctx.cfg.reach_fast_fail_miss_m = 0.0
    ctx.cfg.plan_budget_s = 0.0
    with pytest.raises(L.SkillFailure) as e:
        A.plan_reach_group(ctx, w.obs(), R, A._virtual_followers(R))
    assert "_fast_fail" not in e.value.details
