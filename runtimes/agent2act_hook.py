"""把运行方式接进 Agent2Act（由 tools/skills/a2a_skill_serve.py 在 _patch() 末尾调用）。

AgentRuntime 构造完以后，把它的规划器换成包了一层的规划器；运行时只调规划器的 decide / reset / close。
模型调用走原规划器的 _send_http（同一代理、同一份 llm_usage.jsonl 记录），取图用 Agent2Act 的 append_camera_inputs
（与 A 轨模型看到的图同尺寸，技能的像素点参数因此一致）。
"""
from __future__ import annotations

import io
import re
from typing import Callable, Optional

from . import common as RC

_LINE = re.compile(r"^  ([a-z_]+): (.*)$")


def skill_descriptions() -> dict:
    """技能名 → 说明，取自 A 轨模型看到的同一段技能说明（skills/instructions.py）。"""
    from skills.instructions import ATOM_LIST, SKILL_INSTRUCTIONS
    desc = {}
    for line in SKILL_INSTRUCTIONS(True, True).splitlines():
        m = _LINE.match(line)
        if m and m.group(1) not in desc:
            desc[m.group(1)] = m.group(2).strip()
    return {n: desc.get(n, "") for n in ATOM_LIST}


def install(rtmod, rt: dict, *, log: Callable[..., None], last_result: Callable[[], object]) -> None:
    from agent2act.adapters.planners.gemini import GeminiPlanner
    from agent2act.adapters.planners.vision import append_camera_inputs
    from agent2act.domain.models import Decision

    from .code_policy import CodePolicyPlanner
    from .hierarchical import HierarchicalPlanner

    kind = rt["runtime"]
    orig_init = rtmod.AgentRuntime.__init__

    def init(self, *a, **kw):
        orig_init(self, *a, **kw)
        inner = self.planner
        if not isinstance(inner, GeminiPlanner) and not rt.get("endpoint"):
            raise SystemExit(f"runtime {kind}: the Agent2Act planner is {type(inner).__name__}; these runtimes call "
                             "Gemini GenerateContent — use a Gemini config or give endpoint/model in the .runtime.json")
        endpoint = rt.get("endpoint") or inner.endpoint
        model = rt.get("model") or inner.model
        send = inner._send_http if isinstance(inner, GeminiPlanner) else None
        client = RC.GeminiClient(endpoint, model, timeout_s=getattr(inner, "timeout_s", 300), send=send,
                                 max_output_tokens=int(rt.get("max_output_tokens", 16384)))
        max_side = getattr(inner, "image_max_side", None) or 640
        quality = getattr(inner, "image_quality", None) or 85

        def images(obs, cameras: Optional[list] = None):
            src = obs.images or {}
            if cameras is not None:
                src = {c: src.get(c) for c in cameras}
            content: list = []
            append_camera_inputs(content, src, "current", max_side, quality, False)
            return GeminiPlanner._parts(content)

        def image_size(obs, camera):
            item = (obs.images or {}).get(camera)
            if not isinstance(item, dict) or not isinstance(item.get("image_data"), bytes):
                return None
            from PIL import Image
            from skills.geometry import attached_size
            with Image.open(io.BytesIO(item["image_data"])) as im:
                return list(attached_size(im.width, im.height, max_side))

        if kind == "hierarchical":
            self.planner = HierarchicalPlanner(
                inner, client, images, Decision.from_dict, log=log, last_result=last_result,
                max_subtasks=int(rt.get("max_subtasks", 6)), max_retries=int(rt.get("max_retries", 2)),
                max_replans=int(rt.get("max_replans", 2)))
        elif kind == "code_policy":
            p = CodePolicyPlanner(client, images, Decision.from_dict, skill_descriptions(), image_size=image_size,
                                  last_result=last_result, max_rewrites=int(rt.get("max_rewrites", 3)), log=log)
            p.close_inner = getattr(inner, "close", None)
            self.planner = p
        log(event="runtime_installed", runtime=kind, model=model, endpoint=endpoint)

    rtmod.AgentRuntime.__init__ = init
