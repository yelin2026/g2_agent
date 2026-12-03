# g2_agent

智元 G2（G2_crsB_90D 移动版，双臂 + 平行夹爪）的大模型 Agent 端：大模型通过 Agent2Act 调**原子技能**完成任务。
从评测仓库 `yelin2026/evaluate_sim_bmk` 拆出来（2026-12-03，保留了相关文件的提交历史），评测仓库以 git 子模块引用本仓库、固定提交号。

| 目录 | 内容 |
|---|---|
| `skills/` | 原子技能（reach / approach / close_gripper / move_hand / pull_arc / insert / both_arms / set_posture … 共 19 个，`atoms.py`）、共用几何和感知（`library.py`、`geometry.py`）、联合规划（`planner.py`，MoveIt Task Constructor 式整串规划）、cuRobo 避障进入（`curobo_planner.py`）、给模型看的技能说明（`instructions.py`） |
| `navigation/` | 2.5D 占据栅格、按外形的 A*、本地避障、分步 POSE_DELTA（`navigate_to` 技能） |
| `tools/skills/a2a_skill_serve.py` | Agent2Act 启动器：在 Agent2Act 进程里打补丁接上技能（不改 Agent2Act / genie_sim 源码） |
| `tools/nav/a2a_nav_serve.py` | 只有导航时的启动器，也被技能启动器加载 |
| `tools/tracks/llm_usage.py`、`a2a_usage_serve.py` | 每次模型调用记输入 / 输出 token、思考 token、用时（认 Gemini / Anthropic / OpenAI） |
| `configs/agent2act/g2*.json` | 模型配置（Gemini 4 Argon / Opus 5.5 / 参考解脚本 / 冒烟脚本） |
| `configs/skills/`、`configs/nav/`、`configs/curobo/` | 技能参数、导航地图和地名、G2 躯干碰撞球 |
| `tools/skills/install_curobo.sh` 等 | cuRobo 安装、自检、离线回放 |

## 跑起来

依赖：genie_sim 里的 Agent2Act（`source/agent2act/src` 进 `PYTHONPATH`）、python3.12、numpy、scipy；cuRobo 可选（`SKILL_CUROBO=1`，装法 `bash tools/skills/install_curobo.sh`）。

```bash
PYTHONPATH=<agent2act>/src:$PYTHONPATH SKILL_LOG=/tmp/skill_log.jsonl LLM_USAGE_LOG=/tmp/llm_usage.jsonl \
  python3.12 tools/tracks/a2a_usage_serve.py tools/skills/a2a_skill_serve.py \
  --config configs/agent2act/g2crsb90d_gemini4argon_skill.json --port 18700 --log-file /tmp/a2a.jsonl
```

仿真、任务和判定在评测仓库；接口（环境变量、文件约定、评测插件）见 [docs/INTERFACE.md](docs/INTERFACE.md)。

## 测试

```bash
python3.12 -m pytest -q        # 78 个，不需要仿真 / GPU / Agent2Act
```

## 规则（评测口径的一部分，改技能前看）

技能不读真值、候选只在模型给的点附近展开（±1–2 cm、十几个转角）、失败只说什么失败不说怎么改、技能不判任务成功。
`tests/test_skill_atoms.py::test_rule1_static_no_truth_interfaces_in_skill_code` 静态检查技能代码里没有真值接口；
运行时检查由评测插件的 `truth_guard` 做。技能一改，评测成绩就不能和旧版直接比：评测仓库按子模块提交号记版本。
