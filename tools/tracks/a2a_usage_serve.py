"""在任何 Agent2Act 启动脚本外面包一层：先装用量记录（tools/tracks/llm_usage.py，写 LLM_USAGE_LOG），再照常运行目标脚本。

  cd <genie_sim>/source/agent2act && LLM_USAGE_LOG=$W/llm_usage.jsonl PYTHONPATH=src \\
    python3.12 $CODE/tools/tracks/a2a_usage_serve.py <scripts/serve_llm.py | $CODE/tools/skills/a2a_skill_serve.py | …> --config … --port …

A / B 两轨（以及 D2 的 a2a_oracle_serve.py）都经这里起，模型回合都有步数、输入 / 输出 token 和用时。
"""
import os
import runpy
import sys

if __name__ == "__main__":
    sys.path.insert(0, "src")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import llm_usage  # noqa: E402

    llm_usage.install()
    target = sys.argv[1]
    sys.argv = [target] + sys.argv[2:]
    runpy.run_path(target, run_name="__main__")
