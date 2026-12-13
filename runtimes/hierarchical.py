"""分层规划-执行（Gemini Robotics-ER / Hi Robot / AgentVLA 的模式）。

高层（planner 模型）：看任务和当前画面，拆成 2–6 个子任务；每个子任务被执行层宣布完成后，看新画面核验。
执行层（inner）：原来的 A 轨规划器，只看到"当前子任务"作为指令，照常用原子技能。

  子任务宣布完成 → 核验：task_done → 宣布整个任务完成；subtask_done → 下一个子任务；否则带着核验理由重做
  同一子任务连续 max_retries 次核验不过、或执行层放弃 → 重新规划剩下的部分（最多 max_replans 次），再不行放弃
  核验通过之前，执行层的"完成"不会传给环境（避免 BMK 判错误宣布完成 false_claim）

不读真值：高层只看相机画面和执行层的技能结果。
"""
from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional

from .common import completion_answers, decision, extract_json, text

PLAN_PROMPT = """You are the high-level planner of a mobile bimanual robot (two arms with parallel grippers, a waist and a
wheeled base). A low-level controller executes one subtask at a time with atomic skills (navigate, reach, grasp, move
the hand, pull a door along an arc, place, ...). Split the task into 2 to 6 short, concrete subtasks in order, each
something the controller can finish and you can check in a camera image.

Task: {task}
{extra}
Reply with JSON only: {{"subtasks": [{{"instruction": "<imperative subtask>", "done_when": "<what the image shows when it is done>"}}, ...]}}"""

VERIFY_PROMPT = """You check a robot's progress from its cameras. Overall task: {task}
Plan: {plan}
The controller says this subtask is done: "{subtask}" (done when: {done_when}).
Last skill result: {last}
Look at the images. Reply with JSON only:
{{"subtask_done": true|false, "task_done": true|false, "reason": "<what you see that decides it>"}}
task_done is true only if the whole task's goal state is visible now."""


def strip_task_done(d):
    """执行层只做子任务，不能替整个任务交 task_done（交了环境就判"宣布完成"）；其他答案照常提交。"""
    ans = getattr(d, "answers", None) if not isinstance(d, dict) else d.get("answers")
    if isinstance(ans, dict) and "task_done" in ans:
        rest = {k: v for k, v in ans.items() if k != "task_done"} or None
        if isinstance(d, dict):
            d["answers"] = rest
        else:
            d.answers = rest
    return d


class HierarchicalPlanner:
    def __init__(self, inner, client, images: Callable[[Any], List[dict]], make_decision: Callable[[dict], Any],
                 *, max_subtasks: int = 6, max_retries: int = 2, max_replans: int = 2,
                 log: Callable[..., None] = lambda **kw: None, last_result: Callable[[], Any] = lambda: None):
        self.inner, self.client, self.images, self.make = inner, client, images, make_decision
        self.max_subtasks, self.max_retries, self.max_replans = max_subtasks, max_retries, max_replans
        self.log, self.last_result = log, last_result
        self.reset()

    # ---- Agent2Act 规划器接口
    def reset(self) -> None:
        self.task: Optional[str] = None
        self.plan: List[Dict[str, str]] = []
        self.index = 0
        self.retries = 0
        self.replans = 0
        self.feedback = ""
        if hasattr(self.inner, "reset"):
            self.inner.reset()

    def close(self) -> None:
        if hasattr(self.inner, "close"):
            self.inner.close()

    def decide(self, observation, context: Dict[str, Any]):
        if self.task is None or observation.instruction != self.task:
            self.task = observation.instruction
            self._make_plan(observation, done=[])
        for _ in range(self.max_subtasks * (self.max_retries + 2) + 4):     # 有界：每轮都会推进或用掉次数
            if self.index >= len(self.plan):
                v = self._verify(observation, final=True)
                if v.get("task_done"):
                    return self._complete(context, v.get("reason", "all subtasks done"))
                if not self._replan(observation, why=f"all subtasks done but task not: {v.get('reason')}"):
                    return self._abandon(context, "plan exhausted and the task is not done")
                continue
            sub = self.plan[self.index]
            d = strip_task_done(self.inner.decide(replace(observation, instruction=self._sub_instruction(sub)),
                                                  context))
            status = getattr(d, "status", None) or (d.get("status") if isinstance(d, dict) else None)
            if status == "continue":
                return d
            if status == "abandon":
                self.log(event="hier_sub_abandon", index=self.index, subtask=sub["instruction"])
                if not self._replan(observation, why=f"controller gave up on '{sub['instruction']}'"):
                    return self._abandon(context, "controller gave up and replanning is exhausted")
                continue
            # status == complete：核验
            v = self._verify(observation, sub=sub)
            self.log(event="hier_verify", index=self.index, subtask=sub["instruction"], **v)
            if v.get("task_done"):
                return self._complete(context, v.get("reason", ""))
            if v.get("subtask_done"):
                self.index, self.retries, self.feedback = self.index + 1, 0, ""
                continue
            self.retries += 1
            self.feedback = v.get("reason", "")
            if self.retries > self.max_retries:
                if not self._replan(observation, why=f"'{sub['instruction']}' failed verification: {self.feedback}"):
                    return self._abandon(context, "subtask keeps failing verification")
            # 带着核验理由，同一子任务重做：继续循环，让执行层给新的决策
        return self._abandon(context, "hierarchical planner made no progress")

    # ---- 内部
    def _sub_instruction(self, sub: Dict[str, str]) -> str:
        done = "; ".join(s["instruction"] for s in self.plan[:self.index]) or "none"
        s = (f"Overall task: {self.task}\nAlready done: {done}\nCurrent subtask ({self.index + 1}/{len(self.plan)}): "
             f"{sub['instruction']}\nIt is done when: {sub.get('done_when', '')}\n"
             "Work only on the current subtask. When it is done, return status complete; a supervisor checks it "
             "before the next subtask.")
        if self.feedback:
            s += f"\nThe supervisor checked and it is NOT done yet: {self.feedback}"
        return s

    def _make_plan(self, observation, done: List[str], why: str = "") -> None:
        extra = ""
        if done:
            extra += "Already done: " + "; ".join(done) + "\n"
        if why:
            extra += "Replanning because: " + why + "\nPlan only what remains.\n"
        parts = [text(PLAN_PROMPT.format(task=self.task, extra=extra))] + self.images(observation)
        try:
            raw = extract_json(self.client.generate(parts, role="hier_plan")).get("subtasks") or []
            plan = [{"instruction": str(s["instruction"]), "done_when": str(s.get("done_when", ""))}
                    for s in raw if isinstance(s, dict) and s.get("instruction")][:self.max_subtasks]
        except Exception as e:                             # noqa: BLE001 — 规划失败：整个任务当一个子任务
            self.log(event="hier_plan_error", error=f"{type(e).__name__}: {e}")
            plan = []
        self.plan = plan or [{"instruction": self.task, "done_when": "the task's goal state"}]
        self.index, self.retries, self.feedback = 0, 0, ""
        self.log(event="hier_plan", task=self.task, replans=self.replans, plan=self.plan)

    def _replan(self, observation, why: str) -> bool:
        if self.replans >= self.max_replans:
            return False
        self.replans += 1
        done = [s["instruction"] for s in self.plan[:self.index]]
        self._make_plan(observation, done=done, why=why)
        return True

    def _verify(self, observation, sub: Optional[Dict[str, str]] = None, final: bool = False) -> dict:
        sub = sub or {"instruction": "(all subtasks)", "done_when": "the whole task's goal state"}
        prompt = VERIFY_PROMPT.format(task=self.task, plan=json.dumps([s["instruction"] for s in self.plan]),
                                      subtask=sub["instruction"], done_when=sub.get("done_when", ""),
                                      last=json.dumps(self.last_result(), ensure_ascii=False, default=str)[:1500])
        try:
            v = extract_json(self.client.generate([text(prompt)] + self.images(observation), role="hier_verify"))
            return {"subtask_done": bool(v.get("subtask_done")), "task_done": bool(v.get("task_done")),
                    "reason": str(v.get("reason", ""))[:500]}
        except Exception as e:                             # noqa: BLE001 — 核验失败按"没完成"，不假装成功
            return {"subtask_done": False, "task_done": False, "reason": f"verifier error: {type(e).__name__}"}

    def _complete(self, context, reason: str):
        self.log(event="hier_complete", reason=reason)
        return decision(self.make, instruction=f"Task complete: {self.task}", reason=reason or "verified",
                        status="complete", answers=completion_answers(context))

    def _abandon(self, context, reason: str):
        self.log(event="hier_abandon", reason=reason)
        return decision(self.make, instruction=f"Give up: {self.task}", reason=reason, status="abandon")
