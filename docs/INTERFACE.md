# eval_agent 和评测 / 仿真的接口

Agent 进程（`tools/skills/a2a_skill_serve.py`，Agent2Act + 技能）和外部只通过**环境变量**和**几个文件**打交道，不 import 评测代码。

## 1. 评测插件（真值）

本仓库**不含任何读真值的代码**。真值相关的两件事由评测仓库以 Python 模块提供：`SKILL_EVAL_PLUGIN=<模块名>`（模块要在 `PYTHONPATH` 上），模块里要有：

| 属性 | 用途 |
|---|---|
| `truth_guard` | `install()`、`active()`（上下文管理器）：技能解析参数 / 执行时一读真值就报错（规则 1） |
| `oracle.GtProvider` | `from_env(nav)`、`substitute(name, args, obs, allow_all)`、`navigate_goal(goal)`、`feedback`、`truth_feedback()`：诊断层 D2 / 参考解的真值替换 |

不设插件：不装检查、不能用 `SKILL_GT` / 参考解（设了会直接退出并提示）。评测仓库的插件是 `skill_eval`。

## 2. 环境变量

| 变量 | 含义 |
|---|---|
| `SKILL_LOG` | 技能日志（jsonl：issued / finished / sequence_finished / arrival / curobo_* …） |
| `LLM_USAGE_LOG` | 每次模型调用的 token / 用时（jsonl） |
| `SKILL_MAX_CALLS` | 每回合技能决策上限（到了写 `POLICY_DONE_FILE` 放弃） |
| `SKILL_CONFIG` | 技能参数 json（缺省 `configs/skills/g2crsb90d.json`） |
| `SKILL_STRICT`、`SKILL_ALLOW_BASE_MOVE`、`SKILL_BASE_MOVE_MAX_M`（严格模式 base_move 单步平移上限）、`SKILL_BASE_HOLD`、`SKILL_BASE_HOLD_MAX_M/_DEG` | 参数检查、push_base、技能执行时守住底盘 |
| `SKILL_CALIB_FROM` | 相机标定从哪个 Agent2Act 配置取 |
| `SKILL_CUROBO`、`SKILL_CUROBO_DUMP`、`CUROBO_DIR`、`CUROBO_TORSO_SPHERES`、`BMKGEN_SIM`、`GENIE_DC` | cuRobo 开关、输入存盘、安装目录、躯干球、genie 的 G2 cuRobo 配置位置 |
| `NAV_MAP`、`NAV_PLACES`、`NAV_PARAMS`、`NAV_TUCK`、`NAV_LOG`、`NAV_TRACE` | 导航地图、地名表、参数、收手、日志 |
| `NAV_GOAL_POINT` | 任务指令里说的 goal point（评测按清单 goal_stance 给，`navigate_to` 用 "goal_point" 引用）|
| `SKILL_EVAL_PLUGIN`、`SKILL_GT`、`SKILL_GT_NOISE`、`SKILL_ALLOW_GT_ARGS` | 评测插件和真值替换（见第 1 节） |

## 3. 文件约定

| 文件（环境变量给路径） | 方向 | 含义 |
|---|---|---|
| `POLICY_DONE_FILE` | Agent 写 | 模型宣布完成 / 放弃（`complete` / `abandon`），评测据此再等几秒判定 |
| `NAV_FAST_FILE` | Agent 写 | 导航 / 技能执行期间存在：仿真可以不取图、加速 |
| `BMK_TARGET_FILE` | Agent 读 | **定位**：底盘世界位姿（`navigation/sources.py` 的 `TruthLocalizer`，等价于真机里程计 / 定位）；导航外形判断手里有没有东西也读它的夹爪接触（`navigation/footprint.py`）。换到真机或别的评测要替换这两处 |
| `NAV_ACTORS_FILE` | Agent 读 | 动态障碍（行人）位置，导航避让用 |

## 4. 版本

评测仓库以子模块引用本仓库并固定提交号；每个 run 的 `run_config.json` 记 `eval_agent_commit`。技能改动会改变评测成绩，跨版本比较前先看这个字段。
