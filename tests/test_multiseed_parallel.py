"""ik_unreachable 后备的多初值逆解（A2ACtx._multiseed）并行（12-07）：和串行挑出的解逐位相同，且更快。"""
import importlib.util
import math
import pathlib
import time
import types

import pytest

pytest.importorskip("agent2act")


def _load():
    p = pathlib.Path(__file__).resolve().parents[1] / "tools/skills/a2a_skill_serve.py"
    spec = importlib.util.spec_from_file_location("a2a_skill_serve_ms", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


LIMS = [(-3.0, 3.0), (-2.0, 2.0), (-3.0, 3.0), (-2.5, 1.0), (-3.0, 3.0), (-1.0, 1.0), (-1.5, 1.5)] * 2


class FakeIK:
    """确定性：解 = 初值往一个固定目标收一半；初值第 1 个关节 > 0.5 的判“不收敛”。每次睡一会儿模拟数值逆解耗时。"""

    def __init__(self, delay):
        self.delay = delay

    def solve(self, target, joints, body, side):
        from agent2act.domain.models import ContractError
        time.sleep(self.delay)
        off = 0 if side == "left" else 7
        if joints[off] > 0.5:
            raise ContractError("local IK did not converge")
        q = list(joints)
        for j in range(7):
            q[off + j] = 0.5 * q[off + j] + 0.5 * (0.1 * (j - 3))
        return q


def _ctx(m, workers, delay):
    ctx = object.__new__(m.A2ACtx)
    ex = types.SimpleNamespace(ik=FakeIK(delay), spec=types.SimpleNamespace(joint_limits=LIMS),
                               _bounded_start=lambda obs: ([0.0] * 14,))
    ctx.base_exec = types.SimpleNamespace(executor=ex)
    ctx.spec = types.SimpleNamespace(left_joints=list(range(7)), max_chunk_steps=256, dt_s=1 / 30)
    ctx.cfg = types.SimpleNamespace(retract_joints={"left": [0.0] * 7, "right": [0.0] * 7}, ik_joint_margin={},
                                    plan_workers=workers)
    got = {}

    def joint_chunk(obs, targets, dur):
        got.update(targets=targets, dur=dur)
        return types.SimpleNamespace(metadata={}, grippers=[[0, 0]], steps=1)

    ctx.joint_chunk = joint_chunk
    return ctx, got


def _run(monkeypatch, workers, delay=0.0):
    m = _load()
    import agent2act.domain.actions as acts
    import agent2act.domain.models as models
    monkeypatch.setattr(acts, "body_start", lambda obs, spec: [0.0] * 5)
    monkeypatch.setattr(models, "normalized_pose", lambda p, name: list(p))
    monkeypatch.delenv("SKILL_PLAN_WORKERS", raising=False)
    ctx, got = _ctx(m, workers, delay)
    t0 = time.monotonic()
    ctx._multiseed(types.SimpleNamespace(joints=[0.0] * 14), [{"right_pose": [0.5, 0, 1, 1, 0, 0, 0]}], "orig")
    return got, time.monotonic() - t0


def test_parallel_multiseed_matches_serial(monkeypatch):
    a, _ = _run(monkeypatch, workers=1)
    b, _ = _run(monkeypatch, workers=6)
    assert a["targets"]["right"] == b["targets"]["right"]          # 逐位相同
    assert a["dur"] == b["dur"]


def test_parallel_multiseed_is_faster(monkeypatch):
    _, ts = _run(monkeypatch, workers=1, delay=0.02)               # 49 个初值 × 20 ms ≈ 1 s
    _, tp = _run(monkeypatch, workers=6, delay=0.02)
    assert tp < ts * 0.6, (ts, tp)
