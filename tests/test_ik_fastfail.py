"""reach 规划失败后跳过整串可达性检查（12-09，SKILL_IK_FASTFAIL）：接触点在每个候选转角下规划用的初值一个都解不出时
不再做 _group_reachable（每次约 10 s），直接判 ik_unreachable；能退回直线移动的情况不受影响。"""
import numpy as np
import pytest

from skills import atoms as A
from skills import library as L
from skills.planner import ArmPlanner, PlanError
from tests.test_skill_atoms import run_seq
from tests.test_skills import LIM, PlannedCtx, World, fake_elbow, fake_ik


def _far(w, x=1.6):
    return [("reach", {"arm": "right", "point": {"base": [x, 0.0, 0.763]}, "approach": "top"}),
            ("approach", {"arm": "right"})]


def _count_group(monkeypatch):
    n = {"calls": 0}
    orig = A._group_reachable

    def wrapped(*a, **k):
        n["calls"] += 1
        return orig(*a, **k)
    monkeypatch.setattr(A, "_group_reachable", wrapped)
    return n


def test_planner_counts_anchor_ik():
    pl = ArmPlanner(fake_ik, fake_elbow, LIM, {"left": [0, 0, 0.1], "right": [0, 0, 0.1]})
    rot = np.diag([1.0, -1.0, -1.0])
    with pytest.raises(PlanError):
        pl.plan_poses([(np.array([2.0, 0.0, 1.0]), rot)], 0, [0.0] * 14, "right", np.zeros(3), rot, 1.0, n=5)
    assert pl.last_anchor_ik_ok == 0


def test_skip_predicate():
    f = L.SkillFailure("ik_unreachable", "x", _anchor_ik_ok=[0, 0, 0])
    assert A._skip_group_check(f)
    for st in ([0, 3, 0], [0, None, 0], [], None):
        assert not A._skip_group_check(L.SkillFailure("ik_unreachable", "x", _anchor_ik_ok=st))
    assert A._skip_group_check(L.SkillFailure("ik_unreachable", "x", _fast_fail=True, _miss_in_seq=True))
    assert not A._skip_group_check(L.SkillFailure("ik_unreachable", "x", _fast_fail=True, _miss_in_seq=False))


def test_default_is_on(monkeypatch):
    monkeypatch.delenv("SKILL_IK_FASTFAIL", raising=False)
    n = _count_group(monkeypatch)
    w = World()
    r = run_seq(PlannedCtx(w), w, _far(w), planned=True).result
    assert r["reason"] == "ik_unreachable" and n["calls"] == 0 and r["_group_check"] == "skipped"


@pytest.mark.parametrize("mode,calls", [("0", 1), ("shadow", 1), ("1", 0)])
def test_far_point_same_failure_in_every_mode(monkeypatch, mode, calls):
    monkeypatch.setenv("SKILL_IK_FASTFAIL", mode)
    n = _count_group(monkeypatch)
    w = World()
    job = run_seq(PlannedCtx(w), w, _far(w), planned=True)
    r = job.result
    assert r["result"] == "failed" and r["reason"] == "ik_unreachable"
    assert n["calls"] == calls
    if mode == "shadow":
        sh = r["_ff_shadow"]
        assert sh["pred_unreachable"] is True and sh["group_reachable"] is False
    if mode == "1":
        assert r["_group_check"] == "skipped"


def test_reachable_point_untouched(monkeypatch):
    monkeypatch.setenv("SKILL_IK_FASTFAIL", "1")
    n = _count_group(monkeypatch)
    w = World()
    job = run_seq(PlannedCtx(w), w, _far(w, x=0.5), planned=True)
    # 规划成功（假仿真执行时可能被判 blocked，与本改动无关）：不走失败分支、不做整串检查
    assert job.result.get("reason") != "ik_unreachable" and n["calls"] == 0
