"""每次大模型调用的用量：输入 / 输出 token、思考 token、用时、成败，一行一条写进 LLM_USAGE_LOG（回合目录 llm_usage.jsonl）。

Agent2Act 自己的 llm_http_finished 日志只认 OpenAI / Anthropic 的 usage 字段，Gemini 的 usageMetadata（promptTokenCount /
candidatesTokenCount / thoughtsTokenCount）记不下来；这里在进程里包一层 ResponsesPlanner._send_http（所有规划器的父类），
两种格式都认，不改 Agent2Act 源码。汇总见 tools/tracks/track_summary.py（步数、输入 / 输出 token、用时）。

口径：
  input_tokens   提示 token（Anthropic 另加缓存读写的 token：它的 input_tokens 不含缓存部分）
  output_tokens  模型生成的全部 token，含思考 token（Gemini = candidates + thoughts；OpenAI / Anthropic 的 output 本来就含）
  thinking_tokens 其中的思考 token（拿得到时）
"""
from __future__ import annotations

import json
import os
import threading
import time

_lock = threading.Lock()
_installed = False


def normalize(result) -> dict:
    """模型响应 → {"input_tokens", "output_tokens", "thinking_tokens", "cached_tokens"}（拿不到的键不出现）。"""
    out = {}
    if not isinstance(result, dict):
        return out
    um = result.get("usageMetadata")
    if isinstance(um, dict):                                   # Gemini（Vertex / AI Studio）
        cand, th = um.get("candidatesTokenCount") or 0, um.get("thoughtsTokenCount") or 0
        if isinstance(um.get("promptTokenCount"), int):
            out["input_tokens"] = um["promptTokenCount"]
        out["output_tokens"] = int(cand) + int(th)
        if th:
            out["thinking_tokens"] = int(th)
        if isinstance(um.get("cachedContentTokenCount"), int):
            out["cached_tokens"] = um["cachedContentTokenCount"]
        return out
    u = result.get("usage")
    if isinstance(u, dict):
        if "prompt_tokens" in u or "completion_tokens" in u:   # OpenAI chat completions
            inp, outp = u.get("prompt_tokens"), u.get("completion_tokens")
            det = u.get("completion_tokens_details") or {}
        else:                                                  # Anthropic messages / OpenAI responses
            inp, outp = u.get("input_tokens"), u.get("output_tokens")
            det = u.get("output_tokens_details") or {}
            cache = sum(int(u.get(k) or 0) for k in ("cache_read_input_tokens", "cache_creation_input_tokens"))
            if isinstance(inp, int) and cache:
                inp += cache
                out["cached_tokens"] = int(u.get("cache_read_input_tokens") or 0)
        if isinstance(inp, int):
            out["input_tokens"] = inp
        if isinstance(outp, int):
            out["output_tokens"] = outp
        if isinstance(det, dict) and isinstance(det.get("reasoning_tokens"), int):
            out["thinking_tokens"] = det["reasoning_tokens"]
    return out


def _write(path, rec):
    line = json.dumps(rec, ensure_ascii=False)
    with _lock:
        with open(path, "a") as f:
            f.write(line + "\n")


def install(path: str | None = None) -> bool:
    """包一层 ResponsesPlanner._send_http；path 缺省取环境变量 LLM_USAGE_LOG，没有就不装。"""
    global _installed
    path = path or os.environ.get("LLM_USAGE_LOG")
    if _installed or not path:
        return False
    from agent2act.adapters.planners import responses as R
    orig = R.ResponsesPlanner._send_http

    def send(self, request, event):
        t0, wall0 = time.monotonic(), time.time()
        rec = {"wall": round(wall0, 3), "model": getattr(self, "model", None),
               "effort": getattr(self, "reasoning_effort", None), "outcome": "ok"}
        try:
            result = orig(self, request, event)
        except BaseException as e:
            rec.update(outcome="failed", error=type(e).__name__)
            raise
        else:
            rec.update(normalize(result))
            return result
        finally:
            rec["duration_s"] = round(time.monotonic() - t0, 3)
            try:
                _write(path, rec)
            except OSError:
                pass

    R.ResponsesPlanner._send_http = send
    _installed = True
    return True
