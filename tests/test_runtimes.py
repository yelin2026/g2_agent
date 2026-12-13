"""runtimes/：分层规划与代码生成两种运行方式（假模型、假执行层，不需要仿真 / Agent2Act）。"""
import json
import time
from dataclasses import dataclass, field

import pytest

from runtimes import load_sidecar, sidecar_path
from runtimes.code_policy import CodePolicyPlanner
from runtimes.common import completion_answers, extract_code, extract_json
from runtimes.hierarchical import HierarchicalPlanner, strip_task_done


@dataclass
class Obs:
    instruction: str = "Open the microwave door."
    images: dict = field(default_factory=dict)


class FakeClient:
    """按 role 依次回放回复。"""

    def __init__(self, replies):
        self.replies = {k: list(v) for k, v in replies.items()}
        self.calls = []

    def generate(self, parts, role="runtime"):
        self.calls.append((role, parts[0]["text"] if parts and "text" in parts[0] else ""))
        q = self.replies.get(role)
        if not q:
            raise AssertionError(f"unexpected model call {role}")
        return q.pop(0)


class FakeInner:
    def __init__(self, decisions):
        self.decisions = list(decisions)
        self.seen = []
        self.reset_calls = 0

    def decide(self, obs, ctx):
        self.seen.append(obs.instruction)
        return dict(self.decisions.pop(0))

    def reset(self):
        self.reset_calls += 1


def ident(d):
    return d


def images(obs, cams=None):
    return [{"text": f"<images {cams or 'all'}>"}]


CONT = {"status": "continue", "mode": "motion", "motion": {"waypoints": [{"reach": {}}]}}
DONE = {"status": "complete", "mode": "motion", "answers": {"task_done": True}}
PLAN2 = json.dumps({"subtasks": [{"instruction": "grasp the handle", "done_when": "gripper on handle"},
                                 {"instruction": "pull the door open", "done_when": "door open"}]})
CTX = {"answers": {"keys": {"task_done": "bool"}, "submitted": {}}}


def V(sub, task, reason="seen"):
    return json.dumps({"subtask_done": sub, "task_done": task, "reason": reason})


# ---------------------------------------------------------------- 公共件

def test_extractors():
    assert extract_json('blah ```json\n{"a": {"b": "}"}}\n``` x') == {"a": {"b": "}"}}
    assert extract_json('ok {"x": [1, 2], "s": "a{b"} trailing') == {"x": [1, 2], "s": "a{b"}
    assert extract_code("text\n```python\ndef main(robot):\n    pass\n```") == "def main(robot):\n    pass\n"
    assert completion_answers(CTX) == {"task_done": True}
    from runtimes.common import decision
    d = decision(ident, instruction="x", reason="y", waypoints=[{"reach": {}}])
    assert d["motion"] == {"frame": "base_link", "waypoints": [{"reach": {}}]}      # Agent2Act 要求 frame
    assert "motion" not in decision(ident, instruction="x", reason="y", status="complete")
    assert completion_answers({"answers": {"keys": {"task_done": 1}, "submitted": {"task_done": True}}}) is None
    assert completion_answers({}) is None


def test_sidecar(tmp_path):
    cfg = tmp_path / "x_skill.json"
    cfg.write_text("{}")
    assert load_sidecar(str(cfg)) is None
    sidecar_path(str(cfg)).write_text(json.dumps({"runtime": "hierarchical"}))
    assert load_sidecar(str(cfg))["runtime"] == "hierarchical"
    sidecar_path(str(cfg)).write_text(json.dumps({"runtime": "nope"}))
    with pytest.raises(ValueError):
        load_sidecar(str(cfg))


# ---------------------------------------------------------------- 分层规划

def test_hier_runs_subtasks_in_order_and_completes_after_verification():
    client = FakeClient({"hier_plan": [PLAN2], "hier_verify": [V(True, False), V(True, True)]})
    inner = FakeInner([CONT, DONE, CONT, DONE])
    p = HierarchicalPlanner(inner, client, images, ident)
    obs = Obs()
    assert p.decide(obs, CTX)["status"] == "continue"          # 子任务 1 进行中
    assert "Current subtask (1/2): grasp the handle" in inner.seen[0]
    assert p.decide(obs, CTX)["status"] == "continue"          # 子任务 1 宣布完成 → 核验通过 → 子任务 2
    assert "Current subtask (2/2): pull the door open" in inner.seen[2]
    d = p.decide(obs, CTX)                                     # 子任务 2 宣布完成 → 核验 task_done
    assert d["status"] == "complete" and d["answers"] == {"task_done": True}


def test_hier_retries_with_feedback_then_replans():
    client = FakeClient({"hier_plan": [PLAN2, PLAN2],
                         "hier_verify": [V(False, False, "handle not held"), V(False, False, "still not"),
                                         V(False, False, "no")]})
    inner = FakeInner([DONE, DONE, DONE, CONT])
    p = HierarchicalPlanner(inner, client, images, ident, max_retries=2)
    d = p.decide(Obs(), CTX)
    assert d["status"] == "continue" and p.replans == 1
    assert "NOT done yet: handle not held" in inner.seen[1]
    assert [r for r, _ in client.calls].count("hier_plan") == 2


def test_hier_never_forwards_controller_task_done():
    inner_cont = dict(CONT, answers={"task_done": True, "count": 3})
    assert strip_task_done(dict(inner_cont))["answers"] == {"count": 3}
    client = FakeClient({"hier_plan": [PLAN2]})
    p = HierarchicalPlanner(FakeInner([inner_cont]), client, images, ident)
    assert p.decide(Obs(), CTX)["answers"] == {"count": 3}


def test_hier_falls_back_to_single_subtask_and_abandons_when_exhausted():
    client = FakeClient({"hier_plan": ["not json", "still not"], "hier_verify": []})
    inner = FakeInner([{"status": "abandon", "mode": "motion"}, {"status": "abandon", "mode": "motion"}])
    p = HierarchicalPlanner(inner, client, images, ident, max_replans=1)
    d = p.decide(Obs(), CTX)
    assert d["status"] == "abandon"
    assert inner.seen[0].startswith("Overall task: Open the microwave door.")


def test_hier_resets_on_new_episode():
    client = FakeClient({"hier_plan": [PLAN2, PLAN2]})
    inner = FakeInner([CONT, CONT])
    p = HierarchicalPlanner(inner, client, images, ident)
    p.decide(Obs("task A"), CTX)
    p.decide(Obs("task B"), CTX)
    assert p.task == "task B" and [r for r, _ in client.calls] == ["hier_plan", "hier_plan"]


# ---------------------------------------------------------------- 代码生成

PROG_OK = """```python
def main(robot):
    p = robot.point("the door handle")
    r = robot.sequence([("reach", {"arm": "left", "point": p, "approach": "normal"}), ("approach", {"arm": "left"})])
    if r["result"] != "executed":
        robot.abandon("reach failed")
    robot.close_gripper(arm="left")
    if robot.check("is the door open?"):
        robot.done()
    robot.pull_arc(arm="left", direction="left", target_deg=90)
    robot.done()
```"""


class LastResult:
    def __init__(self):
        self.value = None

    def set(self, **kw):
        self.value = dict(kw)

    def __call__(self):
        return self.value


SKILLS = {n: "" for n in ("navigate_to", "reach", "approach", "close_gripper", "pull_arc", "open_gripper")}


def test_cap_program_drives_skills_and_completes():
    client = FakeClient({"cap_write": [PROG_OK], "cap_point": ['{"pixel": [320.4, 200.6]}'],
                         "cap_check": ['{"answer": false, "reason": "closed"}']})
    last = LastResult()
    p = CodePolicyPlanner(client, images, ident, SKILLS, last_result=last, wait_s=5)
    d = p.decide(Obs(), CTX)
    assert d["motion"]["waypoints"] == [{"reach": {"arm": "left", "point": {"camera": "head", "pixel": [320, 201]},
                                                   "approach": "normal"}}, {"approach": {"arm": "left"}}]
    last.set(result="executed")
    d = p.decide(Obs(), CTX)
    assert d["motion"]["waypoints"] == [{"close_gripper": {"arm": "left"}}]
    last.set(result="executed")
    d = p.decide(Obs(), CTX)
    assert d["motion"]["waypoints"] == [{"pull_arc": {"arm": "left", "direction": "left", "target_deg": 90}}]
    last.set(result="executed")
    d = p.decide(Obs(), CTX)
    assert d["status"] == "complete" and d["answers"] == {"task_done": True}


def test_cap_rewrites_after_error_with_history():
    bad = "```python\ndef main(robot):\n    robot.reach(arm='left', point={'base': [0.5, 0, 0.8]})\n    1/0\n```"
    good = "```python\ndef main(robot):\n    robot.done()\n```"
    client = FakeClient({"cap_write": [bad, good]})
    last = LastResult()
    p = CodePolicyPlanner(client, images, ident, SKILLS, last_result=last, wait_s=5)
    assert p.decide(Obs(), CTX)["motion"]["waypoints"][0]["reach"]["arm"] == "left"
    last.set(result="executed")
    d = p.decide(Obs(), CTX)
    assert d["status"] == "complete" and p.rewrites == 1
    assert "ZeroDivisionError" in client.calls[-1][1] and "Skill calls so far" in client.calls[-1][1]


def test_cap_reports_not_executed_when_skill_result_did_not_change():
    prog = "```python\ndef main(robot):\n    r = robot.reach(arm='x')\n    robot.log(r['reason'])\n    robot.abandon(r['reason'])\n```"
    client = FakeClient({"cap_write": [prog]})
    last = LastResult()
    last.set(result="executed")                                  # 上一回合残留的结果
    p = CodePolicyPlanner(client, images, ident, SKILLS, last_result=last, wait_s=5)
    p.decide(Obs(), CTX)
    d = p.decide(Obs(), {"last_error": "unknown arm 'x'"})       # 被拒后立刻又问：结果没变
    assert d["status"] == "abandon" and d["reason"] == "not_executed"


def test_cap_sandbox_has_no_imports_and_gives_up_after_max_rewrites():
    prog = "```python\nimport os\ndef main(robot):\n    robot.done()\n```"
    client = FakeClient({"cap_write": [prog] * 3})
    p = CodePolicyPlanner(client, images, ident, SKILLS, max_rewrites=2, wait_s=5)
    d = p.decide(Obs(), CTX)
    assert d["status"] == "abandon" and p.rewrites == 2


def test_cap_reset_stops_a_waiting_program():
    prog = "```python\ndef main(robot):\n    robot.reach(arm='left')\n    robot.done()\n```"
    client = FakeClient({"cap_write": [prog]})
    p = CodePolicyPlanner(client, images, ident, SKILLS, wait_s=5)
    p.decide(Obs(), CTX)
    t = p._thread
    p.reset()
    time.sleep(0.1)
    assert t is not None and not t.is_alive()


def test_hook_skill_descriptions_cover_every_atom():
    from runtimes.agent2act_hook import skill_descriptions
    from skills.instructions import ATOM_LIST
    d = skill_descriptions()
    assert list(d) == list(ATOM_LIST) and all(d.values())
