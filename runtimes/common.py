"""运行方式共用的小件：模型客户端（Gemini GenerateContent，经与 A 轨相同的代理与 HTTP 通道，用量照常记进
llm_usage.jsonl）、从模型回复里取 JSON、决策的拼装。"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from typing import Any, Callable, Dict, List, Optional

JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)
CODE_BLOCK = re.compile(r"```(?:python)?\s*\n(.*?)```", re.S)


def extract_json(text: str) -> dict:
    """回复里的第一个 JSON 对象（```json 代码块优先，否则从第一个 { 到配对的 }）。"""
    m = JSON_BLOCK.search(text or "")
    if m:
        return json.loads(m.group(1))
    s = (text or "").find("{")
    if s < 0:
        raise ValueError("no JSON object in model reply")
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(text[s:], s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[s:i + 1])
    raise ValueError("unterminated JSON object in model reply")


def extract_code(text: str) -> str:
    m = CODE_BLOCK.search(text or "")
    return m.group(1) if m else (text or "")


class GeminiClient:
    """最小的 GenerateContent 客户端。send 缺省用 urllib；启动器注入 Agent2Act 规划器的 _send_http（带用量记录）。"""

    def __init__(self, endpoint: str, model: str, timeout_s: float = 300, retries: int = 3,
                 send: Optional[Callable[[urllib.request.Request, dict], dict]] = None,
                 max_output_tokens: int = 16384):
        self.endpoint, self.model, self.timeout_s, self.retries = endpoint, model, timeout_s, retries
        self.max_output_tokens = max_output_tokens
        self._send = send or self._urlopen

    def _urlopen(self, request, event):
        with urllib.request.urlopen(request, timeout=event["timeout_s"]) as r:
            return json.loads(r.read().decode("utf-8"))

    def generate(self, parts: List[Dict[str, Any]], role: str = "runtime") -> str:
        body = {"contents": [{"role": "user", "parts": parts}],
                "generationConfig": {"maxOutputTokens": self.max_output_tokens}}
        data = json.dumps(body).encode("utf-8")
        last = None
        for attempt in range(self.retries):
            req = urllib.request.Request(self.endpoint, data=data, method="POST",
                                         headers={"Content-Type": "application/json"})
            try:
                res = self._send(req, {"timeout_s": self.timeout_s, "role": role, "attempt": attempt})
                return self.text_of(res)
            except Exception as e:                       # noqa: BLE001 — 网络 / 配额：退避重试
                last = e
                time.sleep(min(30, 2 ** attempt))
        raise RuntimeError(f"model call failed after {self.retries} attempts: {type(last).__name__}: {last}")

    @staticmethod
    def text_of(res: dict) -> str:
        out = []
        for c in (res or {}).get("candidates") or []:
            for p in ((c.get("content") or {}).get("parts")) or []:
                if p.get("text") and not p.get("thought"):
                    out.append(p["text"])
        if not out:
            raise ValueError(f"empty model reply: {str(res)[:300]}")
        return "\n".join(out)


def text(t: str) -> Dict[str, Any]:
    return {"text": t}


def decision(make, *, instruction: str, reason: str, status: str = "continue",
             waypoints: Optional[list] = None, answers: Optional[dict] = None):
    """拼 Agent2Act 的 Decision。make = Decision.from_dict（测试里换成 dict 透传）。"""
    d = {"mode": "motion", "instruction": instruction or "-", "reason": reason or "-", "status": status,
         "success_condition": "Verify from the next observation."}
    if status == "continue":
        # Agent2Act 要求动作决策写明坐标系（12-09 实跑：缺 frame 时三次都被拒，规划预算用完、回合结束）
        d["motion"] = {"frame": "base_link", "waypoints": waypoints or []}
    if answers:
        d["answers"] = answers
    return make(d)


def completion_answers(context: dict) -> Optional[dict]:
    """任务用 answers 宣布完成时（BMK 的 task_done 键，Agent2Act context["answers"]["keys"]），完成决策带上它；
    已经交过就不再交。"""
    a = (context or {}).get("answers")
    if not isinstance(a, dict):
        return None
    keys, submitted = a.get("keys") or {}, a.get("submitted") or {}
    return {"task_done": True} if "task_done" in keys and "task_done" not in submitted else None
