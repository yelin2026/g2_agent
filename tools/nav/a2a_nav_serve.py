"""Agent2Act 加导航技能（navigate_to）的启动器：照常起 genie_sim 自带的 Agent2Act（scripts/serve_llm.py），在本进程里打补丁，
genie_sim 和 Agent2Act 的源码都不改（同 tools/kosmo/a2a_oracle_serve.py 的做法）。要求配置里打开了 motion_backend.base_control
（patches/agent2act_base_control.patch 的 base_move）。

模型看到的接口（motion 决策里唯一的 waypoint）：
  {"navigate_to": "booth_table_T10"}                      按地名（context.execution.base_control.navigation.places）
  {"navigate_to": {"place": "water_bar_y-2.4", "yaw_deg": 10}}   地名 + 覆盖终点朝向（世界系，度）
  {"navigate_to": [forward_m, left_m, yaw_rad]}          相对当前底盘的目标（base_link 系，距离不限，绕障碍由技能处理）
  可以再带 "grippers"（拿着东西时保持合爪）。
技能（navigation/navigator.py）：占据栅格上全局规划（外形含伸出的手臂和手里的东西）→ 局部避障 → 按速度 / 加速度限幅拆成小段，
连续下发 POSE_DELTA；途中不调模型。空手时先把手臂收到导航姿态（NAV_TUCK，两臂都在底盘投影里）再走，拿着东西时手臂不动、限速。
结束后在 recent_events 里加一条 navigation_finished（arrived / failed + 原因 + 终点误差），模型据此继续。

环境变量：
  NAV_MAP        栅格前缀（缺省 configs/nav/maps/kosmo_teahouse）
  NAV_PLACES     地名表（缺省 configs/nav/places/kosmo_teahouse.json）
  BMK_TARGET_FILE 钩子写的真值文件（定位用：底盘世界位姿；夹爪接触判断手里有没有东西）
  NAV_ACTORS_FILE 导航道具状态文件（可选，动态障碍）
  NAV_LOG        导航事件 jsonl（缺省不写）
  NAV_TUCK       1（缺省）空手时先收手；0 不收
  NAV_PARAMS     NavParams 覆盖（JSON）
  NAV_BASE_MOVE_CHECK  1（缺省）：base_move 也按地图和外形查，会撞家具就拒绝；0 关
  POLICY_DONE_FILE 规划器宣布完成 / 放弃时写的文件（和仿真端 BMK_POLICY_DONE_FILE 同一个路径）：钩子据此不空转
  NAV_FAST_FILE  导航进行中的标志文件（和仿真端 BMK_NAV_FAST_FILE 同一个路径）：导航期间仿真不取图、不等落稳

  cd /workspace/source/agent2act && PYTHONPATH=src python3.12 $CODE/tools/nav/a2a_nav_serve.py --config ... --port ...
"""
import json
import math
import os
import runpy
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))

from navigation.arm_fk import UrdfFK, find_urdf  # noqa: E402
from navigation.footprint import CHASSIS, Footprint  # noqa: E402
from navigation.grid import OccupancyGrid  # noqa: E402
from navigation.navigator import NavParams, Navigator  # noqa: E402
from navigation.places import Places  # noqa: E402
from navigation.sources import ObstacleSource, TruthLocalizer, TruthObstacles, compose, relative, wrap  # noqa: E402
from navigation import legged as LEG  # noqa: E402
from skills.robot import current as _robot  # noqa: E402

# 腿式（SKILL_ROBOT=g1_dex1）：navigate_to 把目标交给运行器自己的导航（navigation/legged.py），这里不加载栅格、不算外形
LEGGED = _robot().legged
MAP = os.environ.get("NAV_MAP") or str(CODE / "configs/nav/maps/kosmo_teahouse")


def _load_places():
    """NAV_PLACES=-（或文件不在）：没有地名表（G1 的生成场景），navigate_to 只接受坐标 / 相对目标 / goal_point。"""
    p = os.environ.get("NAV_PLACES") or str(CODE / "configs/nav/places/kosmo_teahouse.json")
    if p in ("-", "none") or not os.path.isfile(p):
        return Places({})
    return Places.load(p)


PLACES = _load_places()
# 任务指令里说的“地图上给出的目标点”（12-03：超市 GOTO_POINT / 过门槛 BMK 的指令写“走到地图上的目标点”，但原来模型拿不到这个点）。
# NAV_GOAL_POINT="x,y,yaw_deg"（地图 / 世界系，yaw 可写 none），由 p110_a2a_episode.sh 从清单的 goal_stance 给
_gp = [v.strip() for v in os.environ.get("NAV_GOAL_POINT", "").split(",") if v.strip()]
GOAL_POINT = None
if len(_gp) >= 2:
    GOAL_POINT = (float(_gp[0]), float(_gp[1]),
                  None if len(_gp) < 3 or _gp[2].lower() in ("none", "null", "") else math.radians(float(_gp[2])))
TARGETS = os.environ.get("BMK_TARGET_FILE", "")
LOG = os.environ.get("NAV_LOG", "")
TUCK = os.environ.get("NAV_TUCK", "1") != "0"
PARAMS = NavParams(**json.loads(os.environ["NAV_PARAMS"])) if os.environ.get("NAV_PARAMS") else NavParams()
NAV_TUCK = [2.699052, -1.449331, -1.483798, -1.905969, -1.657605, -0.121615, -1.239675,
            -2.699002, -1.448731, 1.483238, -1.905969, 1.657993, -0.122322, 1.239733]
TUCK_S = 2.5
FAST_FILE = os.environ.get("NAV_FAST_FILE", "")   # 导航进行中时存在的标志文件：仿真端（bmk/adapters/geniesim_nav_fast.py）据此不取图、不等落稳


def _fast(on: bool) -> None:
    if not FAST_FILE:
        return
    try:
        if on:
            open(FAST_FILE, "w").write(str(time.time()))
        elif os.path.exists(FAST_FILE):
            os.remove(FAST_FILE)
    except OSError:
        pass
MAX_REL_M = 15.0

NAV_INSTRUCTIONS = """

NAVIGATION SKILL
context.execution.base_control.navigation is present: besides base_move you can call a navigation skill.
A motion decision whose ONLY waypoint is {"navigate_to": <goal>} drives the base to the goal by itself: it
plans a collision-free path on the store map (the footprint includes the arms and anything held), avoids
obstacles and people, limits speed and acceleration (slower while holding an object), and reports back when
it is done. <goal> is one of:
  "<place name>"  — a named place from navigation.places (a standing spot in front of that furniture,
                    facing it); {"place": "<name>", "yaw_deg": <world heading>} overrides the final heading;
  [forward_m, left_m, yaw_rad] — a target relative to the CURRENT base pose, in the current base_link frame
                    (same convention as base_move, but any distance; the skill finds the way around obstacles).
  {"x": <m>, "y": <m>, "yaw_deg": <world heading or null>} — a pose on the store map (same frame as
                    navigation.pose_world);
  "goal_point"    — when navigation.goal_point is present: the goal point the task instruction refers to.
The waypoint may also carry grippers (keep a grasp closed while carrying). While the skill runs you are not
asked for decisions; afterwards recent_events contains a "navigation_finished" event with status arrived or
failed, the reason and the remaining error. navigation.pose_world is the base pose on the store map
(x, y in metres, heading in degrees) and every place lists its distance and bearing from the robot
(bearing: degrees, positive = to the left of the current heading). Use navigate_to for any trip longer than
about half a metre, around furniture, or out of sight; empty-handed, the skill first tucks both arms close
to the body (re-plan arm motions after arriving). When holding an object, first lift it clear and pull it back
above the base (close to the body): navigation is refused while the held object sticks out beyond the base
footprint, because sideways moves in narrow aisles would scrape it on furniture. Use base_move only for final adjustments of a few
decimetres in front of the target. A failed navigation is not a reason to stop: pick another place, a
relative goal, or a base_move.
"""


NAV_INSTRUCTIONS_LEGGED = """

NAVIGATION SKILL
context.execution.base_control.navigation is present: besides base_move you can call a navigation skill.
A motion decision whose ONLY waypoint is {"navigate_to": <goal>} walks the robot to the goal by itself: the
walking controller plans a path around the furniture in the scene and reports back when it is done. <goal> is one of:
  [forward_m, left_m, yaw_rad] — a target relative to the CURRENT pelvis pose, in the current base_link frame
                    (same convention as base_move, but any distance; the walk goes around obstacles);
  {"x": <m>, "y": <m>, "yaw_deg": <world heading or null>} — a pose in the world frame of navigation.pose_world;
  "<place name>"  — when navigation.places lists places;
  "goal_point"    — when navigation.goal_point is present: the goal point the task instruction refers to.
Without a final heading the robot ends facing the direction it walked (short moves keep the current heading).
The waypoint may also carry grippers (keep a grasp closed while carrying). While the skill runs you are not
asked for decisions; afterwards recent_events contains a "navigation_finished" event with status arrived or
failed (blocked = it could not get closer, not_reached = still too far after several tries), and the remaining
error. navigation.pose_world is the pelvis pose (x, y in metres, heading in degrees). Use navigate_to for any trip
longer than about half a metre; stop with the pelvis about 0.3-0.4 m from a table edge so the arms can reach the
top. Use base_move only for final adjustments of a few decimetres. A failed navigation is not a reason to stop:
pick another goal or a base_move.
"""


def _log(**kw):
    if not LOG:
        return
    kw.setdefault("wall", round(time.time(), 3))
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(kw, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")


class NavState:
    """一个 Agent2Act 进程同时只服务一个仿真（一个回合），导航任务放在模块级。"""

    def __init__(self):
        self.grid = None if LEGGED else OccupancyGrid.load(MAP)
        urdf = None if LEGGED else find_urdf()
        self.fk = UrdfFK(urdf) if urdf else None
        # 回合最初的几次决策可能还没有真值文件（钩子每几个判定步写一次）：第一次读等一会儿（NAV_LOC_WAIT_S，缺省 8 s）
        self.loc = TruthLocalizer(TARGETS, first_wait_s=float(os.environ.get("NAV_LOC_WAIT_S", "8"))) if TARGETS else None
        self.obs_src = TruthObstacles(self.loc, None, os.environ.get("NAV_ACTORS_FILE") or None) if self.loc else ObstacleSource()
        self.job = None
        self.pending = {}          # 本次决策生成的候选导航任务（五候选执行器会对每个候选都生成一次），按下发的那段选
        self.last = None
        self.n_jobs = 0
        self.obs_joints = None
        self.obs_body = None

    def held(self):
        tg = self.loc.last if self.loc else None
        return Footprint.from_targets(tg).held_with_z() if tg else []

    def footprint(self):
        held = self.held()
        if self.fk is not None and self.obs_joints is not None:
            return Footprint.from_arm(self.fk, self.obs_joints, self.obs_body or [-0.85, 1.7, -0.85, 0.0, 0.0], held)
        tg = self.loc.last if self.loc else None
        return Footprint.from_targets(tg) if tg else Footprint()

    def pose(self):
        return self.loc.pose() if self.loc else None

    def _goal_point_ctx(self, p):
        x, y, yaw = GOAL_POINT
        e = {"pose_world": [round(x, 3), round(y, 3), None if yaw is None else round(math.degrees(yaw), 1)],
             "desc": "the goal point given on the map for this task (navigate_to \"goal_point\" drives there)"}
        if p is not None:
            e["distance_m"] = round(math.hypot(x - p[0], y - p[1]), 2)
            e["bearing_deg"] = round(math.degrees(wrap(math.atan2(y - p[1], x - p[0]) - p[2])), 1)
        return e

    def context(self):
        """给模型看的导航上下文（放进 base_control.navigation）。"""
        p = self.pose()
        places = []
        for d in PLACES.describe():
            _, (x, y, yaw) = PLACES.resolve(d["name"])
            e = {"name": d["name"], "desc": d["desc"]}
            if p is not None:
                e["distance_m"] = round(math.hypot(x - p[0], y - p[1]), 2)
                e["bearing_deg"] = round(math.degrees(wrap(math.atan2(y - p[1], x - p[0]) - p[2])), 1)
            places.append(e)
        out = {"skill_waypoint": "navigate_to", "places": places,
               "goal_forms": ["\"<place name>\"", "{\"place\": \"<name>\", \"yaw_deg\": <world heading>}",
                              "{\"x\": <m>, \"y\": <m>, \"yaw_deg\": <world heading|null>} on the store map",
                              *(["\"goal_point\""] if GOAL_POINT is not None else []),
                              "[forward_m, left_m, yaw_rad] relative to the current base pose"],
               "pose_world": None if p is None else [round(p[0], 3), round(p[1], 3), round(math.degrees(p[2]), 1)],
               "holding_object": bool(self.held()),
               **({"goal_point": self._goal_point_ctx(p)} if GOAL_POINT is not None else {}),
               "last_result": self.last}
        return out


NAV = None


class NavJob:
    def __init__(self, state: NavState, goal, label: str, grippers, obs, spec):
        self.state = state
        self.goal = goal
        self.label = label
        self.grippers = grippers
        self.done = False
        self.result = None
        self.chunks = 0
        self.t0 = time.time()
        fp = state.footprint()
        self.carrying = bool(fp.held)
        x0, x1, y0, y1 = CHASSIS
        outside = any(not (x0 <= q[0] <= x1 and y0 <= q[1] <= y1) for pts in fp.links.values() for q in pts) if fp.links else False
        self.tuck = TUCK and not self.carrying and outside
        self.tuck_from = list(obs.joints[:14])
        self.arm_cmd = list(NAV_TUCK) if self.tuck else list(obs.joints[:14])   # 导航期间手臂保持的关节指令
        self.nav = Navigator(state.grid, state.loc, state.footprint, state.obs_src, PARAMS,
                             log=lambda e: _log(job=state.n_jobs, **e))
        self.started = False

    def summary(self):
        return {"goal": self.label,
                "goal_world": None if self.goal is None else
                [round(self.goal[0], 3), round(self.goal[1], 3),
                 None if self.goal[2] is None else round(math.degrees(self.goal[2]), 1)],
                **(self.result or {}), "chunks": self.chunks, "carrying": self.carrying}

    def finish(self, status, reason="", info=None):
        self.done = True
        st = self.nav.stats or {}
        p = self.state.pose()
        err = None
        if p is not None:
            err = {"distance_m": round(math.hypot(self.goal[0] - p[0], self.goal[1] - p[1]), 3)}
            if self.goal[2] is not None:
                err["heading_deg"] = round(abs(math.degrees(wrap(self.goal[2] - p[2]))), 1)
        self.result = {"status": status, "reason": reason, "remaining_error": err,
                       "path_planned_m": st.get("planned_length_m"), "hops": st.get("hops"), "waits": st.get("waits"),
                       "replans": st.get("replans"), "sim_s": st.get("issued_s"), "wall_s": round(time.time() - self.t0, 1)}
        self.state.last = self.summary()
        _fast(False)
        _log(event="job_finished", job=self.state.n_jobs, **self.state.last)

    def next_chunk(self, obs, spec):
        """下一段动作（ActionChunk）；导航结束返回 None。"""
        from agent2act.domain.actions import hold_chunk
        st = self.state
        st.obs_joints, st.obs_body = list(obs.joints[:14]), list(obs.body or [])
        if self.tuck:
            self.tuck = False
            steps = int(math.ceil(TUCK_S / spec.dt_s))
            ch = hold_chunk(obs, spec, steps=steps)
            n = len(spec.left_joints)
            for k in range(steps):
                f = 0.5 - 0.5 * math.cos(math.pi * (k + 1) / steps)
                q = [a + f * (b - a) for a, b in zip(self.tuck_from, NAV_TUCK)]
                ch.left_arm[k], ch.right_arm[k] = q[:n], q[n:]
            self._grip(ch)
            # 零位移的底盘指令：整段下发（runtime 对带 base 的 chunk 不按 execute_steps 截断），底盘原地守住
            ch.base = [[0.0, 0.0, 0.0] for _ in range(steps)]
            ch.metadata.update(compiler="navigate_to", nav_phase="tuck_arms")
            self.chunks += 1
            _log(event="tuck", job=st.n_jobs, steps=steps)
            return ch
        if not self.started:
            self.started = True
            r = self.nav.start(self.goal, label=self.label)
            if r.status == "failed":
                self.finish("failed", r.reason)
                return None
        r = self.nav.step()
        if r.status in ("arrived", "failed"):
            self.finish(r.status, r.reason, r.info)
            return None
        steps = max(1, r.steps)
        ch = hold_chunk(obs, spec, steps=min(steps, spec.max_chunk_steps))
        n = len(spec.left_joints)
        ch.left_arm = [list(self.arm_cmd[:n]) for _ in range(ch.steps)]
        ch.right_arm = [list(self.arm_cmd[n:]) for _ in range(ch.steps)]
        self._grip(ch)
        if r.delta is not None:
            ch.base = [list(r.delta) for _ in range(ch.steps)]
        ch.metadata.update(compiler="navigate_to", nav_phase=r.status, nav_reason=r.reason)
        self.chunks += 1
        return ch

    def _grip(self, ch):
        if self.grippers is not None:
            ch.grippers = [list(self.grippers) for _ in range(ch.steps)]


class LeggedNavJob(NavJob):
    """腿式：每跳发一个 POSE_DELTA 块，桥转成运行器的 base_goal / nav_goal 并等到位（navigation/legged.py）。"""

    def __init__(self, state: NavState, goal, label: str, grippers, obs, spec, open_loop=None):
        self.state, self.goal, self.label, self.grippers = state, goal, label, grippers
        self.open_loop = open_loop     # 没有定位时的相对目标（本体系）：发一跳交给运行器闭环走
        self.done, self.result, self.chunks, self.t0, self.started = False, None, 0, time.time(), False
        self.carrying = bool(state.held())
        self.tuck = False
        self.params = LEG.LeggedNavParams(**json.loads(os.environ["NAV_LEGGED_PARAMS"])) \
            if os.environ.get("NAV_LEGGED_PARAMS") else LEG.LeggedNavParams()
        self.hops, self.hop_start, self.yaw = 0, None, None
        self.sim_s = 0.0
        self.nav = None

    def finish(self, status, reason="", info=None):
        self.done = True
        p = self.state.pose()
        err = None
        if p is not None and self.goal is not None:
            d, e = LEG.remaining(p, self.goal)
            err = {"distance_m": round(d, 3), **({"heading_deg": round(e, 1)} if e is not None else {})}
        self.result = {"status": status, "reason": reason, "remaining_error": err, "hops": self.hops,
                       "wall_s": round(time.time() - self.t0, 1)}
        self.state.last = self.summary()
        _log(event="job_finished", job=self.state.n_jobs, **self.state.last)

    def next_chunk(self, obs, spec):
        from agent2act.domain.actions import hold_chunk
        pose = self.state.pose()
        what, delta, reason = LEG.decide(pose, self.goal, self.hops, self.hop_start, self.params, self.yaw,
                                         open_loop=self.open_loop)
        if what != "move":
            self.finish("arrived" if what == "arrived" else "failed", reason)
            return None
        if pose is not None and self.yaw is None and self.goal is not None:
            self.yaw = LEG.goal_yaw(pose, self.goal, self.params)
        self.started = True
        self.hops += 1
        self.hop_start = tuple(pose) if pose is not None else None
        steps = max(1, min(spec.max_chunk_steps, int(math.ceil(self.params.hop_hold_s / spec.dt_s))))
        ch = hold_chunk(obs, spec, steps=steps)
        self._grip(ch)
        ch.base = [list(delta) for _ in range(ch.steps)]
        ch.metadata.update(compiler="navigate_to", nav_phase="legged_hop", nav_hop=self.hops)
        self.chunks += 1
        _log(event="legged_hop", job=self.state.n_jobs, hop=self.hops, pose=list(pose) if pose is not None else None,
             delta=delta, open_loop=self.open_loop is not None)
        return ch


def _resolve_goal(goal, pose):
    """navigate_to 的目标 → (世界系 (x, y, yaw|None), 标签)。"""
    from agent2act.domain.models import ContractError
    if isinstance(goal, str) and goal.strip().lower().replace(" ", "_") == "goal_point":
        if GOAL_POINT is None:
            raise ContractError("navigate_to: this task has no navigation.goal_point")
        return GOAL_POINT, "goal_point"
    if isinstance(goal, dict) and "x" in goal and "y" in goal and "place" not in goal:
        try:
            x, y = float(goal["x"]), float(goal["y"])
            yaw = None if goal.get("yaw_deg") is None else math.radians(float(goal["yaw_deg"]))
        except (TypeError, ValueError):
            raise ContractError("navigate_to: {\"x\": m, \"y\": m, \"yaw_deg\": deg|null} needs numbers")
        return (x, y, yaw), f"map[{x:.2f},{y:.2f}]"
    if isinstance(goal, str) or (isinstance(goal, dict) and "place" in goal):
        name = goal if isinstance(goal, str) else goal["place"]
        r = PLACES.resolve(str(name))
        if r is None:
            raise ContractError(f"navigate_to: unknown place {name!r}; use one of navigation.places or a relative "
                                "[forward_m, left_m, yaw_rad]")
        key, (x, y, yaw) = r
        if isinstance(goal, dict) and goal.get("yaw_deg") is not None:
            yaw = math.radians(float(goal["yaw_deg"]))
        return (x, y, yaw), key
    if isinstance(goal, (list, tuple)) and len(goal) == 3 and all(isinstance(v, (int, float)) for v in goal):
        if pose is None:
            raise ContractError("navigate_to: base pose unavailable for a relative goal; use base_move")
        if math.hypot(goal[0], goal[1]) > MAX_REL_M:
            raise ContractError(f"navigate_to: relative goal farther than {MAX_REL_M} m")
        x, y, yaw = compose(pose, [float(v) for v in goal])
        return (x, y, yaw), f"relative[{goal[0]:.2f},{goal[1]:.2f},{goal[2]:.2f}]"
    raise ContractError("navigate_to must be a place name, {\"place\": name, \"yaw_deg\": deg}, {\"x\": m, \"y\": m, \"yaw_deg\": deg}, "
                        "\"goal_point\" or [forward_m, left_m, yaw_rad]")


def _check_base_move(observation, bm):
    """base_move 也按地图和外形查一遍：扫过的区域会撞家具就拒绝（2026-11-28 K02 L2：导航到 T09 站位后，
    模型又 base_move 前进 0.5 m，把底盘撞上卡座桌翻倒）。只拦“会比现在更贴近、且贴到 1 cm 以内”的移动，
    已经贴着障碍时往外退不受影响。"""
    from agent2act.domain.models import ContractError
    pose = NAV.pose()
    if pose is None or not isinstance(bm, (list, tuple)) or len(bm) != 3:
        return
    NAV.obs_joints, NAV.obs_body = list(observation.joints[:14]), list(observation.body or [])
    fp = NAV.footprint()
    target = compose(pose, [float(v) for v in bm])
    here = Navigator.motion_clearance(NAV.grid, fp, pose, pose)
    c = Navigator.motion_clearance(NAV.grid, fp, pose, target)
    if c < min(0.01, here) - 1e-6 or (c < 0.01 and c < here - 0.005):
        # 沿这个方向最多还能走多远（按 2 cm 一步试）
        free = 0.0
        d = math.hypot(bm[0], bm[1])
        for k in range(1, int(d / 0.02) + 1):
            f = k * 0.02 / d
            t2 = compose(pose, [f * bm[0], f * bm[1], f * bm[2]])
            if Navigator.motion_clearance(NAV.grid, fp, pose, t2) < min(0.01, here):
                break
            free = k * 0.02
        _log(event="base_move_refused", base_move=list(bm), clearance=c, here=here, free_m=free)
        raise ContractError(
            f"base_move {list(bm)} refused: on the store map the robot (base, arms and anything held) would hit "
            f"furniture along this move (clearance {c:.3f} m). At most about {free:.2f} m is free in that direction; "
            "use a shorter move or reach with the arm instead.")


def _policy_done(rt, ch) -> None:
    """规划器宣布完成 / 放弃（Agent2Act 下发原地保持块，metadata.status = planner_complete_unverified / planner_abandoned）
    时写 POLICY_DONE_FILE（和仿真端 BMK_POLICY_DONE_FILE 同一个路径）：钩子再等几秒判定，没过就判失败结束回合，
    不再一遍遍保持 1000 步空转到 t_max。"""
    path = os.environ.get("POLICY_DONE_FILE")
    st = (ch.metadata or {}).get("status") if ch is not None else None
    if not path or st not in ("planner_complete_unverified", "planner_abandoned") or os.path.exists(path):
        return
    status = "complete" if st == "planner_complete_unverified" else "abandon"
    with open(path + ".tmp", "w") as f:
        json.dump({"status": status, "sequence": rt.sequence, "wall": time.time()}, f)
    os.replace(path + ".tmp", path)
    _log(event="policy_done", status=status, sequence=rt.sequence)


def _patch():
    global NAV
    NAV = NavState()
    from agent2act.adapters.motion import base as basemod
    from agent2act.adapters.planners import responses
    from agent2act.application import runtime as rtmod
    from agent2act.domain.models import ContractError

    responses.BASE_INSTRUCTIONS = responses.BASE_INSTRUCTIONS + (NAV_INSTRUCTIONS_LEGGED if LEGGED else NAV_INSTRUCTIONS)

    orig_describe = basemod.BaseMotionExecutor.describe

    def describe(self):
        d = orig_describe(self)
        try:
            d["base_control"]["navigation"] = NAV.context()
        except Exception as e:                      # 上下文出错不能拖垮规划
            d["base_control"]["navigation"] = {"error": f"{type(e).__name__}: {e}"}
        return d

    basemod.BaseMotionExecutor.describe = describe

    orig_generate = basemod.BaseMotionExecutor.generate

    def generate(self, observation, decision):
        motion = decision.motion
        wps = motion.get("waypoints") if isinstance(motion, dict) else None
        if isinstance(wps, list) and len(wps) == 1 and isinstance(wps[0], dict) and wps[0].get("base_move") is not None \
                and not LEGGED and os.environ.get("NAV_BASE_MOVE_CHECK", "1") != "0":
            _check_base_move(observation, wps[0]["base_move"])
        if not isinstance(wps, list) or not any(isinstance(w, dict) and "navigate_to" in w for w in wps):
            return orig_generate(self, observation, decision)
        if len(wps) != 1:
            raise ContractError("navigate_to must be the only waypoint of its decision")
        w = wps[0]
        extra = set(w) - {"navigate_to", "grippers"}
        if extra:
            raise ContractError(f"a navigate_to waypoint accepts only grippers besides navigate_to, not {sorted(extra)}")
        NAV.obs_joints, NAV.obs_body = list(observation.joints[:14]), list(observation.body or [])
        # 腿式、还没有定位（回合开头判定钩子还没写出位姿文件）、目标是相对本体给的：开环发一跳，由运行器闭环走完
        open_loop = None
        g0 = w["navigate_to"]
        if LEGGED and NAV.pose() is None and isinstance(g0, (list, tuple)) and len(g0) == 3 \
                and all(isinstance(v, (int, float)) for v in g0):
            open_loop = [float(v) for v in g0]
            goal, label = None, f"relative[{g0[0]:.2f},{g0[1]:.2f},{g0[2]:.2f}]"
        else:
            goal, label = _resolve_goal(g0, NAV.pose())
        grippers = [float(v) for v in w["grippers"]] if w.get("grippers") is not None else None
        if grippers is None and observation.issued_gripper_targets is not None:
            grippers = list(observation.issued_gripper_targets)
        if LEGGED:
            NAV.n_jobs += 1
            job = LeggedNavJob(NAV, goal, label, grippers, observation, self.spec, open_loop=open_loop)
            _log(event="job_start", job=NAV.n_jobs, goal=goal, label=label, pose=NAV.pose(), legged=True,
                 carrying=job.carrying)
            ch = job.next_chunk(observation, self.spec)
            if ch is None:
                raise ContractError(f"navigate_to {label}: {job.result['status']} ({job.result['reason']}); "
                                    "choose another goal or base_move")
            NAV.pending[NAV.n_jobs] = job
            ch.metadata["nav_job_id"] = NAV.n_jobs
            return ch
        fp_now = NAV.footprint()
        x0, x1, y0, y1 = CHASSIS
        tol = 0.06      # 允许伸出底盘投影 6 cm（kosmo 收手姿态右手拿橘子时橘子前缘在 0.41 m）
        out = [h for h in fp_now.held if not (x0 - tol <= h[0] - h[2] / 2 and h[0] + h[2] / 2 <= x1 + tol
                                              and y0 - tol <= h[1] - h[3] / 2 and h[1] + h[3] / 2 <= y1 + tol)]
        if out and os.environ.get("NAV_CARRY_CHECK", "1") != "0":
            # 拿着东西、东西伸在底盘投影外面（常见：抓完还举在柜台 / 货架上方）时不走：窄道里横移会让它刮到家具
            #（2026-11-28 K02 L1：橘子举在水吧台上方就开走，在柜台尽头被刮掉）
            h = out[0]
            raise ContractError(
                f"navigate_to refused: the held object is {h[0]:.2f} m forward / {h[1]:.2f} m left of the base centre, outside "
                f"the base footprint (x {x0:.2f}..{x1:.2f}, y {y0:.2f}..{y1:.2f} m). First lift it clear and pull it back "
                "close to the body (above the base, e.g. forward <= 0.35 m and |left| <= 0.3 m), then navigate.")
        NAV.n_jobs += 1
        job = NavJob(NAV, goal, label, grippers, observation, self.spec)
        _log(event="job_start", job=NAV.n_jobs, goal=goal, label=label, pose=NAV.pose(), tuck=job.tuck,
             carrying=job.carrying, footprint=NAV.footprint().describe())
        ch = job.next_chunk(observation, self.spec)
        if ch is None:
            raise ContractError(f"navigate_to {label}: {job.result['status']} ({job.result['reason']}); "
                                "choose another place, a relative goal or base_move")
        NAV.pending[NAV.n_jobs] = job
        ch.metadata["nav_job_id"] = NAV.n_jobs
        return ch

    basemod.BaseMotionExecutor.generate = generate

    orig_step = rtmod.AgentRuntime.step

    def step(self, obs):
        job = NAV.job
        key = (*obs.episode_key, obs.instruction)
        if job is not None and key != self.episode_key:
            NAV.job = job = None
            NAV.last = None
        if job is not None and not job.done and not obs.done:
            from dataclasses import replace
            if self._last_issued is not None:
                obs = replace(obs, issued_gripper_targets=list(self._last_issued.grippers[-1]),
                              issued_body_targets=list(self._last_issued.body[-1]) if self._last_issued.body else None)
            try:
                ch = job.next_chunk(obs, self.spec)
            except Exception as e:
                job.finish("failed", f"error: {type(e).__name__}: {e}")
                ch = None
            if ch is not None:
                self.sequence += 1
                self.validator.validate(ch, obs)
                ch.metadata.update(sequence=self.sequence, mode="motion", planner_status="continue",
                                   issued_steps=ch.steps, generated_steps=ch.steps)
                self._last_issued = ch
                self._last_observed = obs
                self.event_sink({"episode": self.episode_key, "sequence": self.sequence, "status": "navigation_step",
                                 "nav_phase": ch.metadata.get("nav_phase"), "steps": ch.steps,
                                 "base": ch.base[-1] if ch.base else None})
                return ch
            NAV.job = None
            self._record({"status": "navigation_finished", **job.summary(),
                          "meaning": "Result of the navigate_to skill. pose_world and places in "
                                     "base_control.navigation are updated; re-estimate object positions from the "
                                     "new images before reaching."})
        NAV.pending = {}
        ch = orig_step(self, obs)
        _policy_done(self, ch)
        jid = (ch.metadata or {}).get("nav_job_id") if ch is not None else None
        if jid is not None and jid in NAV.pending:
            NAV.job = NAV.pending[jid]               # 真正下发的那个候选
            _fast(True)
            _log(event="job_issued", job=jid, label=NAV.job.label)
        NAV.pending = {}
        return ch

    rtmod.AgentRuntime.step = step

    orig_reset = rtmod.AgentRuntime.reset

    def reset(self):
        NAV.job = None
        NAV.last = None
        _fast(False)
        return orig_reset(self)

    rtmod.AgentRuntime.reset = reset

    # 导航进行中的请求不写 trace（每个请求带 3 路相机 + 深度约 5 MB，导航一段几十个请求全写盘；2026-11-28 K02 L0
    # 导航 34.7 仿真秒用了 1918 s 墙钟）。导航结果照常进 agent2act.jsonl 和 nav_log.jsonl
    from agent2act.service import session as sesmod
    orig_handle = sesmod.AgentSession.handle

    def handle(self, request):
        if NAV.job is not None and not NAV.job.done and os.environ.get("NAV_TRACE", "0") != "1":
            return self._handle(request)
        return orig_handle(self, request)

    sesmod.AgentSession.handle = handle


if __name__ == "__main__":
    # 用法同 scripts/serve_llm.py；当前目录须是 genie_sim 的 source/agent2act（PYTHONPATH=src）
    sys.path.insert(0, "src")
    _patch()
    sys.argv = ["serve_llm.py"] + sys.argv[1:]
    runpy.run_path("scripts/serve_llm.py", run_name="__main__")
