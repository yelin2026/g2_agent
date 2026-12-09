"""A 轨之外的运行方式：替换 Agent2Act 的"规划器给出决策"这一环，执行仍走原子技能（tools/skills/a2a_skill_serve.py）。

  hierarchical  分层规划-执行（Gemini Robotics-ER / Hi Robot / AgentVLA 的模式）：高层模型拆子任务、看图核验进度，
                原 A 轨规划器逐个执行子任务
  code_policy   代码生成（Code as Policies / ProgPrompt 的模式）：模型写一个调用原子技能的 Python 程序，
                程序里每次技能调用 = 一次技能决策，出错带报错重写

开关：Agent2Act 配置 <名字>.json 旁边放 <名字>.runtime.json（{"runtime": "hierarchical" | "code_policy", ...}）。
没有这个文件时什么都不变。核心逻辑不依赖 Agent2Act（决策工厂、模型客户端、取图函数由启动器注入），可以单测。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

RUNTIMES = ("hierarchical", "code_policy")


def sidecar_path(config_path: str) -> Path:
    p = Path(config_path)
    return p.with_name(p.stem + ".runtime.json")


def load_sidecar(config_path: Optional[str]) -> Optional[dict]:
    """配置旁边的运行方式声明；没有返回 None。runtime 不认识就报错（宁可起不来，也不要悄悄按 A 轨跑）。"""
    if not config_path:
        return None
    p = sidecar_path(config_path)
    if not p.is_file():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    if d.get("runtime") not in RUNTIMES:
        raise ValueError(f"{p}: runtime must be one of {RUNTIMES}, got {d.get('runtime')!r}")
    return d
