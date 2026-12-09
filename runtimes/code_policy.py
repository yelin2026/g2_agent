"""代码生成（Code as Policies / ProgPrompt 的模式）。

模型看任务和画面，写一个 `def main(robot):` 程序。程序在后台线程里跑，robot 的每个技能调用（reach、approach、
navigate_to …，或 robot.sequence([...]) 一串联合规划）变成一次技能决策交给仿真执行，执行结果作为返回值回到程序：

  r = robot.reach(arm="left", point=robot.point("the microwave door handle"), approach="normal")
  if r["result"] == "failed": ...

感知：robot.point(描述, camera="head") 让视觉模型在当前画面里给出像素点（直接可作技能的 point 参数）；
robot.check(问题) 让视觉模型看当前画面回答是 / 否。robot.done() 宣布完成，robot.abandon(原因) 放弃。
程序抛异常或返回而没宣布完成 → 带着报错与已执行的技能记录重写（最多 max_rewrites 次）。
程序只能用 robot 和少量内置函数，不能 import，看不到真值。
"""
from __future__ import annotations

import json
import queue
import threading
import traceback
from typing import Any, Callable, Dict, List, Optional

from .common import completion_answers, decision, extract_code, extract_json, text

SAFE_BUILTINS = {n: __builtins__[n] if isinstance(__builtins__, dict) else getattr(__builtins__, n) for n in (
    "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "isinstance", "len", "list", "max", "min",
    "range", "round", "sorted", "str", "sum", "tuple", "zip", "Exception", "ValueError", "RuntimeError", "KeyError")}
SAFE_BUILTINS["print"] = lambda *a, **k: None          # 程序里的 print 不报错；要留痕用 robot.log

WRITE_PROMPT = """You control a mobile bimanual robot by writing a Python program. Task: {task}

Write `def main(robot):` that does the task. Every skill call blocks until the skill has run in the world and returns
its result dict ({{"result": "executed" | "failed", "reason": ..., "message": ..., "steps": [...]}}). "executed" only means
the motions were carried out; check the effect with robot.check(...) before relying on it.

API (all arguments by keyword):
{skills}
  robot.sequence([("reach", {{...}}), ("approach", {{...}}), ("close_gripper", {{...}})])  run several skills as one plan
  robot.point(description, camera="head") -> a <point> for skill arguments (a vision model finds it in the current image)
  robot.check(question) -> True / False (a vision model answers from the current images)
  robot.done()       the task is finished (call it only after robot.check confirms the goal)
  robot.abandon(reason)
  robot.log(message)
Only `robot` and basic builtins (len, range, min, max, abs, round, dict, list, ...) are available; no imports.
{history}
Reply with one ```python code block containing the whole program."""

POINT_PROMPT = """Find "{what}" in the image of camera "{camera}". Give the pixel exactly on it, in that image's own
coordinates (u to the right, v down, origin top-left; image size {size}). Reply with JSON only: {{"pixel": [u, v]}}
or {{"pixel": null}} if it is not visible."""

CHECK_PROMPT = """Answer from the robot's current camera images. Question: {q}
Reply with JSON only: {{"answer": true | false, "reason": "<what you see>"}}"""


class _Abort(BaseException):
    """reset / close：让程序线程退出（BaseException，程序里的 except Exception 拦不住）。"""


class ProgramFinished(Exception):
    pass


class RobotAPI:
    def __init__(self, planner: "CodePolicyPlanner"):
        self._p = planner

    def __getattr__(self, name):
        if name in self._p.skills:
            return lambda **args: self._p._run([(name, args)])
        raise AttributeError(f"robot has no skill or method {name!r} (skills: {', '.join(self._p.skills)})")

    def sequence(self, steps):
        clean = []
        for s in steps:
            name, args = s
            if name not in self._p.skills:
                raise ValueError(f"unknown skill {name!r}")
            clean.append((name, dict(args or {})))
        return self._p._run(clean)

    def point(self, description, camera="head"):
        return self._p._point(str(description), str(camera))

    def check(self, question):
        return self._p._check(str(question))

    def done(self):
        self._p._request(("done", None))
        raise ProgramFinished()

    def abandon(self, reason=""):
        self._p._request(("abandon", str(reason)))
        raise ProgramFinished()

    def log(self, message):
        self._p.log(event="cap_log", message=str(message)[:500])


class CodePolicyPlanner:
    def __init__(self, client, images: Callable[[Any], List[dict]], make_decision: Callable[[dict], Any],
                 skills: Dict[str, str], *, image_size: Callable[[Any, str], Optional[list]] = lambda o, c: None,
                 last_result: Callable[[], Any] = lambda: None, max_rewrites: int = 3, wait_s: float = 900,
                 log: Callable[..., None] = lambda **kw: None):
        self.client, self.images, self.make, self.skills = client, images, make_decision, skills
        self.image_size, self.last_result, self.max_rewrites, self.wait_s, self.log = \
            image_size, last_result, max_rewrites, wait_s, log
        self._thread: Optional[threading.Thread] = None
        self._to_prog: "queue.Queue" = queue.Queue()
        self._from_prog: "queue.Queue" = queue.Queue()
        self.reset()

    # ---- Agent2Act 规划器接口
    def reset(self) -> None:
        self._stop_thread()
        self.task: Optional[str] = None
        self.obs = None
        self.rewrites = 0
        self.history: List[str] = []
        self.calls: List[dict] = []
        self.program = ""
        self._waiting_result = False
        self._issued_after = None

    def close(self) -> None:
        self._stop_thread()

    def decide(self, observation, context: Dict[str, Any]):
        self.obs, self.context = observation, context
        if self.task is None or observation.instruction != self.task:
            self.reset()
            self.obs, self.context = observation, context
            self.task = observation.instruction
            self._start_program()
        elif self._waiting_result:                          # 上一个技能跑完了：把结果交回程序
            self._waiting_result = False
            res = self.last_result()
            if res is None or id(res) == self._issued_after:
                # 技能结果没变：决策在执行前就被拒（参数 / 格式 / 预算），Agent2Act 立刻又来问
                err = (context or {}).get("last_error") or (context or {}).get("error") or "rejected before execution"
                res = {"result": "failed", "reason": "not_executed", "message": str(err)[:500]}
            self.calls[-1]["result"] = {k: res.get(k) for k in ("result", "reason", "message", "failed_step")}
            self._to_prog.put(("result", res))
        while True:
            try:
                kind, payload = self._from_prog.get(timeout=self.wait_s)
            except queue.Empty:
                kind, payload = "error", f"program produced no action for {self.wait_s:.0f} s"
            if kind == "skills":
                self._waiting_result = True
                self._issued_after = id(self.last_result())
                self.calls.append({"skills": [n for n, _ in payload]})
                return decision(self.make, instruction=f"program step {len(self.calls)}: "
                                + "+".join(n for n, _ in payload), reason="code policy",
                                waypoints=[{n: a} for n, a in payload])
            if kind == "done":
                self.log(event="cap_done", calls=len(self.calls))
                return decision(self.make, instruction=f"Task complete: {self.task}", reason="program called done()",
                                status="complete", answers=completion_answers(context))
            if kind == "abandon":
                self.log(event="cap_abandon", reason=payload)
                return decision(self.make, instruction=f"Give up: {self.task}", reason=payload or "program abandoned",
                                status="abandon")
            # error / returned without done：重写
            self.history.append(payload)
            self.log(event="cap_program_error", rewrite=self.rewrites, error=payload[-1500:])
            if self.rewrites >= self.max_rewrites:
                return decision(self.make, instruction=f"Give up: {self.task}",
                                reason=f"program failed {self.rewrites + 1} times", status="abandon")
            self.rewrites += 1
            self._start_program()

    # ---- 程序线程一侧
    def _request(self, item):
        self._from_prog.put(item)

    def _run(self, steps):
        self._request(("skills", steps))
        kind, res = self._to_prog.get()
        if kind == "abort":
            raise _Abort()
        return res

    def _point(self, what: str, camera: str):
        size = self.image_size(self.obs, camera)
        parts = [text(POINT_PROMPT.format(what=what, camera=camera, size=size or "as attached"))] + \
            self.images(self.obs, [camera])
        p = extract_json(self.client.generate(parts, role="cap_point")).get("pixel")
        self.log(event="cap_point", what=what, camera=camera, pixel=p)
        if not p:
            raise ValueError(f"{what!r} not visible in camera {camera}")
        return {"camera": camera, "pixel": [int(round(p[0])), int(round(p[1]))]}

    def _check(self, question: str) -> bool:
        v = extract_json(self.client.generate([text(CHECK_PROMPT.format(q=question))] + self.images(self.obs),
                                              role="cap_check"))
        self.log(event="cap_check", question=question, answer=v.get("answer"), reason=v.get("reason"))
        return bool(v.get("answer"))

    def _start_program(self):
        self._stop_thread()
        skills = "\n".join(f"  robot.{n}(...)  {d}" for n, d in self.skills.items())
        history = ""
        if self.history:
            history = ("Earlier programs failed. Skill calls so far (the world has changed accordingly): "
                       + json.dumps(self.calls, default=str)[-3000:] + "\nLast error:\n" + self.history[-1][-3000:]
                       + "\nWrite a new program that continues from the CURRENT state shown in the images.")
        parts = [text(WRITE_PROMPT.format(task=self.task, skills=skills, history=history))] + self.images(self.obs)
        try:
            self.program = extract_code(self.client.generate(parts, role="cap_write"))
        except Exception as e:                             # noqa: BLE001
            self._from_prog.put(("error", f"model call failed: {type(e).__name__}: {e}"))
            return
        self.log(event="cap_program", rewrite=self.rewrites, program=self.program[:6000])
        self._to_prog, self._from_prog = queue.Queue(), queue.Queue()
        out = self._from_prog
        self._thread = threading.Thread(target=self._exec, args=(self.program, out), daemon=True)
        self._thread.start()

    def _exec(self, program: str, out: "queue.Queue"):
        try:
            g = {"__builtins__": SAFE_BUILTINS}
            exec(compile(program, "<policy>", "exec"), g)       # noqa: S102 — 模型写的策略程序，只给 robot 与安全内置
            if "main" not in g:
                raise NameError("the program must define main(robot)")
            g["main"](RobotAPI(self))
            out.put(("error", "main(robot) returned without robot.done() or robot.abandon()"))
        except ProgramFinished:
            pass
        except _Abort:
            pass
        except Exception:                                  # noqa: BLE001 — 报错交给模型重写
            out.put(("error", traceback.format_exc(limit=4)))

    def _stop_thread(self):
        t = getattr(self, "_thread", None)
        if t is not None and t.is_alive():
            self._to_prog.put(("abort", None))
            t.join(timeout=5)
        self._thread = None
