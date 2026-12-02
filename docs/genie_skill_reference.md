# genie_sim 动作原语 ↔ A 轨原子操作对照（2026-12-02）

来源（genie_sim 源码，MPL 2.0）：
- `source/data_collection/client/llm_gen/robot_api.py`（`RobotAPI`，约 3900 行）+ `client/planner/action/*.py`（各原语的分阶段实现）
- `source/geniesim_scene_agent/examples/tasks/*/data_gen.py`：101 个数据生成脚本（69 个 G2），全部是 `execute_task(robot: RobotAPI)` 组合原语
- `source/data_collection/config/curobo/v2/configs/G2_crsB_90D_dual.yml`：我们这台 G2 · 90d 的 cuRobo 机器人配置

## 1. genie 的做法（和 A 轨的根本差别）

| | genie 数据生成脚本 | A 轨原子操作 |
|---|---|---|
| 目标从哪来 | **仿真真值**：`get_object_pose` 489 次、`get_object_size_*` 204 次、资产标注的抓取位姿（USD grasp annotation）、货架 `layers.json`、按资产量好的常数 | **模型给**：图像像素（读深度反投影）或 base_link 点、接近方向；不读真值 |
| 目标形式 | 一组候选位姿（名义位置 × 1 mm–3 cm 网格 × 12–36 个绕竖直轴的转角），规划器自己挑一个解得出的 | 一个点 + 方向；技能内部试几个两指朝向 / 多初值逆解 |
| 手臂规划 | **cuRobo**（`motion_type="AvoidObs"`：避开自身 + 场景障碍的运动规划），`path_constraint` 锁定路径上的位置 / 姿态分量（直线贴近、竖直抬起） | 自己的规划器：多初值逆解 + 肘部离躯干 / 关节余量的经验约束 + 直线反解；不知道场景障碍 |
| 分阶段 | 每个原语 = 一个 Stage，内部是 Action 序列（预抓取 → 抓取（合爪）→ 抬起），候选位姿逐个试 | 每个原子操作一段；一次决策给一串时整串联合规划 |
| 成功判断 | `extra_checkers` 读仿真状态（关节角、物体位置）；数据生成需要 | 不判任务成功（测评原则）；只判动作层失败（没到位、合空、滑脱） |
| 开铰链门 | 服务端按**关节真值**算整条圆弧（`GetRevoluteJointTrajectory`，1° 一步）再 `FollowTrajectory` | 深度图估门面 / 门边半径，边拉边用手的实际位置修正半径 |

## 2. 原语对照表

| genie 原语（脚本里用了多少个文件） | 做什么 | 对应 A 轨原子操作 | 能借鉴 / 复用什么 |
|---|---|---|---|
| `pick_actor` + `GraspConfig`（37） | 预抓取（`pre_grasp_offset`）→ 贴近合爪 → 沿 x/y/z 抬 `pick_up_distance`（缺省 0.12） | `reach` → `approach` → `close_gripper` → `move_hand(up)` | 分三段 + 贴近段用 `path_constraint` 锁成直线；`grasp_pose` 参数可传自己给的候选（不用资产标注）；`grasp_pose_filter` 限制接近方向（只要侧抓 / 只要从上抓）；`flip_grasp`（夹爪转 180° 同一抓法） |
| `place_actor_to_target_pose` + `PlaceConfig`（13） | 带着物体到目标位姿上方 `pre_insert_offset`（常用 0.1）→ 下放 → 松手 | `reach(上方)` → `move_hand(down)` → `open_gripper` → `move_hand(up)` | 放置高度 = 支撑面高 + 0.005–0.03 + 物体半高；放下时物体保持当前 / 直立姿态只变绕竖直轴转角 |
| `pick_and_place_actor_to_target_pose`（44） | 上面两个连起来 | 两段原子序列 | — |
| `move_actor_to_target_pose` + `MoveConfig`（34） | 手（或手里的物体）到一组目标位姿；`goal_offset` + `from_current_pose` = 从当前位置相对移动；`gripper_action` 到位后合 / 开 | `reach`（无物体）/ `move_hand`（相对移动） | 按压（按钮、脚踏）= 悬停 5 cm → `goal_offset` z −0.045、只放开 z 方向；推 / 拉 / 插入都是这么组合的（genie 没有单独的推 / 拉原语） |
| `rotate_actor` + `RotateConfig`（1，倒小球） | 绕世界轴转手里的物体（倒：绕 x 转 100–130°，左右手符号相反），约束其余轴 | `rotate_wrist` | 倒的角度范围和“先移到容器上方 15 cm 再转”的流程 |
| `open` + `OpenConfig`（1，开微波炉） | 先 `move_actor_to_target_pose(gripper_action="close")` 抓把手，再按关节真值算的圆弧跟随（`solvable_threshold`、连续 3 次逆解失败停） | `reach` → `approach` → `close_gripper` → `pull_arc` | 跟随圆弧的执行方式（逐点逆解、允许少量点解不出）；把手抓取姿态（把手局部系固定朝向）。圆弧本身靠真值，A 轨仍要用深度估计 + 拉动反馈 |
| `shake` + `ShakeConfig`（3） | 抓着物体按角度范围来回摇 N 次 | 新原子 `shake`（或 `rotate_wrist` 来回） | 角度 15–30°、4 次；摇之前先移到身前空处 |
| `bimanual_rigid_move`（13）、`dual_act`（8）、`attach_obj` | 双手抓同一物体一起移动（锅、箱子） | 新原子 `move_both_hands`（双臂刚性搬运） | 主从臂（`leader_arm`）+ 两手相对位姿固定 |
| `close_gripper` / `open_gripper`（18 / 16） | 开合 | `close_gripper` / `open_gripper` | — |
| `back_to_origin`（125 次） | 手臂回初始姿态 | `retract` | 换手前先收另一只手 |
| `turn_to` / `joint_to` | 转腰 / 关节目标 | `look_at` | — |
| `judge_arm_to_use`（91 次） | 按目标在左 / 右选手 | 原子操作缺省 arm（按目标 y 选） | 同 |
| `follow_trajectory`（1） | 跟随一串位姿 | — | 写字等特殊任务；暂不需要 |

## 3. 怎么借鉴（建议）

1. **原子操作接口照 genie 的阶段划分定**：抓 = 预抓取 / 贴近（直线）/ 合爪 / 抬起；放 = 上方 / 下放 / 松手 / 抬起；按压、推、拉、插入都用“悬停 + 相对直线移动（只放开一个方向）”组合。和我们已定的原子列表一致，再补三个：`shake`、双臂 `move_both_hands`、（按压就是 `move_hand`，不另加）。
2. **参数习惯直接沿用**：预抓取 / 上方距离 0.05–0.12 m、抬起 0.12 m、按压下压 4.5 cm、倒 100–130°、摇 15–30° × 4、放置高度 = 支撑面 + 0.005–0.03 + 物体半高。写进技能缺省值和给模型的说明。
3. **“一个目标 → 一组候选”**：genie 用名义位置 × 小网格 × 转角让规划器挑可行解。A 轨可以在模型给的点附近（±1 cm、绕接近方向 12 个转角）自动展开候选，提高“模型给得基本对、但这个精确位姿解不出”时的成功率。这是技能的执行能力，不读真值，不违反测评原则。
4. **cuRobo 替换自制约束（可选，单独评估）**：genie 已有 G2 · 90d 的 cuRobo 机器人配置（`G2_crsB_90D_dual.yml`）和集成代码，能避开自身和场景障碍。但**我们跑测评的镜像里没装 cuRobo 包**（geniesim4 容器、开发机 rootfs 都 `No module named curobo`；genie 的 data_collection 镜像是从 NVlabs/curobo 固定提交编译安装的）。接入要：在 Agent2Act 的 Python（host python3.12 + torch cu128）里装 cuRobo、用深度图或地图给场景障碍。约 0.5–1 天，并且要确认 cuRobo 许可证是否适合我们的用途。收益：K01 L0/L4 这类“规划器无解 / 路径被挡”可能一并解决。
5. **不能搬的**：所有读真值的部分（物体位姿、尺寸、资产标注抓取位姿、关节信息、`extra_checkers`）。A 轨里这些由模型的感知参数和技能的动作层检查代替。
