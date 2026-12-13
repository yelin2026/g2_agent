"""A 轨（技能轨，主榜）的 Agent2Act 启动器：照常起 genie_sim 自带的 Agent2Act（scripts/serve_llm.py），在本进程里打补丁，
genie_sim 和 Agent2Act 的源码都不改（同 tools/nav/a2a_nav_serve.py、tools/kosmo/a2a_oracle_serve.py 的做法）。

模型拿到的接口 = 原子操作（skills/atoms.py；2026-12-02 起技能 = 原子操作，任务 = 原子操作的组合）。motion 决策的每个
waypoint 正好一个 {"<原子操作>": {参数}}，几个 waypoint = 一串，按顺序执行、哪一步失败就停：
  navigate_to（单独一次决策，tools/nav/a2a_nav_serve.py 原样复用）、look_at、reach、approach、close_gripper、open_gripper、
  move_hand、rotate_wrist、pull_arc、shake、move_both_hands、retract、push_base（参数见 skills/atoms.py、skills/instructions.py）
  <点> = {"camera": "head" | "hand_left" | "hand_right", "pixel": [u, v]}（模型看到的那张图上的像素）或 {"base": [x, y, z]}
reach 和紧跟其后同一只手的 approach / move_hand / rotate_wrist 整串联合规划（skills/planner.py plan_poses）。
技能执行期间不调模型；结束后 recent_events 里加一条 skill_finished（executed / failed + 原因），模型据此继续。

A 轨严格模式（SKILL_STRICT=1，缺省）：不接受模型直接给末端位姿 / 腰角 / 夹爪（那是 B 轨）；base_move 缺省允许（SKILL_ALLOW_BASE_MOVE=0 关）。

环境变量：
  SKILL_CONFIG     技能参数（缺省 configs/skills/g2crsb90d.json）
  SKILL_LOG        jsonl：issued（一串的参数 / 解析结果）、每个原子操作一条 finished、sequence_finished；报告的技能统计从这里算
  SKILL_STRICT     1（缺省）A 轨严格模式；0 技能和末端位姿混用（调试）
  SKILL_ALLOW_BASE_MOVE 1（缺省）
  SKILL_MAX_CALLS  每回合技能决策上限（一串算一次；A 轨回合脚本缺省 30；到了之后再调用技能被拒，并写 POLICY_DONE_FILE 结束回合）
  SKILL_GT         诊断层 D2：逗号分隔要换成真值的参数，如 reach.point,reach.approach,pull_arc.direction,navigate_to.goal,
                   feedback（真值由评测插件 SKILL_EVAL_PLUGIN 提供，见 docs/INTERFACE.md）；需要 SKILL_TASK + SKILL_MANIFEST + BMK_TARGET_FILE
  SKILL_ALLOW_GT_ARGS 1：参数里写 {"gt": true} 的原子操作全部参数取真值（只给参考解脚本 configs/agent2act/*_skill_ref_*.json 用）
  其余导航相关变量同 tools/nav/a2a_nav_serve.py（NAV_MAP、NAV_PLACES、BMK_TARGET_FILE、POLICY_DONE_FILE、NAV_FAST_FILE…）

  cd /workspace/source/agent2act && PYTHONPATH=src python3.12 $CODE/tools/skills/a2a_skill_serve.py --config ... --port ...
"""
import importlib.util
import json
import logging
import math
import os
import runpy
import sys
import time

import numpy as np
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))

from skills import atoms as A  # noqa: E402
from skills import library as L  # noqa: E402
from skills.geometry import Camera, DepthImage  # noqa: E402
from skills.instructions import SKILL_INSTRUCTIONS, skills_context  # noqa: E402
from skills.robot import current as _robot  # noqa: E402

# 机型（SKILL_ROBOT，skills/robot.py）：G2（缺省）/ G1（腿式，经 Agent2FootAct 的桥）
ROBOT = _robot()

LOG = os.environ.get("SKILL_LOG", "")
STRICT = os.environ.get("SKILL_STRICT", "1") != "0"
ALLOW_BASE_MOVE = os.environ.get("SKILL_ALLOW_BASE_MOVE", "1") != "0"
# base_move 只给小修正：12-03 超市过门槛 BMK 里模型一步 base_move 1.5 m（绕过限速分段的 navigate_to），底盘 0.75 m/s 冲门槛翻车。
# 严格模式下单个路点平移超过 SKILL_BASE_MOVE_MAX_M（缺省按机型，skills/robot.py：G2 0.3 m、G1 1.5 m）就退回，让模型改用 navigate_to
BASE_MOVE_MAX_M = float(os.environ.get("SKILL_BASE_MOVE_MAX_M") or ROBOT.base_move_max_m)
MAX_CALLS = int(os.environ.get("SKILL_MAX_CALLS", "0") or 0)
ALLOW_GT_ARGS = os.environ.get("SKILL_ALLOW_GT_ARGS", "0") == "1"
SKILL_KEYS = set(A.ATOMS)

# 评测插件：真值替换（诊断层 D2、参考解 {"gt": true}）和“技能执行时不能读真值”的检查都由评测仓库提供
# （SKILL_EVAL_PLUGIN=<模块名>，模块里有 oracle.GtProvider 和 truth_guard），这个仓库不带任何读真值的代码。
# 不设插件：没有真值替换，也不装检查（真机 / 别的评测直接用）。
EVAL_PLUGIN = os.environ.get("SKILL_EVAL_PLUGIN", "")


class _NoTruthGuard:
    @staticmethod
    def active():
        import contextlib
        return contextlib.nullcontext()

    @staticmethod
    def install():
        return None


def _eval_plugin():
    if not EVAL_PLUGIN:
        return None
    import importlib
    return importlib.import_module(EVAL_PLUGIN)


EVAL = _eval_plugin()
truth_guard = getattr(EVAL, "truth_guard", None) or _NoTruthGuard()


def _log(**kw):
    if not LOG:
        return
    kw.setdefault("wall", round(time.time(), 3))
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(kw, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")


def _argv_config_path():
    a = sys.argv
    for i, x in enumerate(a):
        if x == "--config" and i + 1 < len(a):
            return a[i + 1]
        if x.startswith("--config="):
            return x.split("=", 1)[1]
    return None


def _argv_config() -> dict:
    a = sys.argv
    for i, x in enumerate(a):
        if x == "--config" and i + 1 < len(a):
            return json.load(open(a[i + 1]))
        if x.startswith("--config="):
            return json.load(open(x.split("=", 1)[1]))
    return {}


def _load_cfg(a2a_cfg: dict) -> L.SkillConfig:
    p = os.environ.get("SKILL_CONFIG") or str(CODE / ROBOT.skill_config)
    d = json.load(open(p)) if os.path.exists(p) else {}
    cfg = L.SkillConfig.from_dict(d)
    ims = (a2a_cfg.get("planner") or {}).get("image_max_side")
    if ims:
        cfg.image_max_side = int(ims)
    return cfg


def _load_nav():
    spec = importlib.util.spec_from_file_location("a2a_nav_serve", CODE / "tools/nav/a2a_nav_serve.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["a2a_nav_serve"] = mod
    spec.loader.exec_module(mod)
    return mod


_FK = []

# cuRobo 接 reach 的“进入”段（skills/curobo_planner.py）：SKILL_CUROBO=1 打开；障碍只来自头部深度。
# 开不起来（没装 / 没卡 / 导入失败）就记一条日志、退回自己的规划，不影响评测继续跑。
CUROBO = os.environ.get("SKILL_CUROBO", "0") == "1"
_CU = []


def _curobo(body):
    if not CUROBO:
        return None
    if not _CU:
        try:
            from skills.curobo_planner import CuroboArmPlanner
            cp = CuroboArmPlanner(body)
            _log(event="curobo_ready", init_s=cp.init_s)
            _CU.append(cp)
        except Exception as e:                                  # noqa: BLE001
            _log(event="curobo_unavailable", error=f"{type(e).__name__}: {e}"[:300])
            _CU.append(None)
    return _CU[0]


def _resample_rows(rows, q0, max_dq=0.06):
    """cuRobo 插值轨迹（每 25 ms 一行，步子很小）按关节最大变化 max_dq 重新取点：行数和自己的关节插值同一量级，
    rows_chunks 每行 joint_row_s，执行时长不会因为行太密被拉长。"""
    if not rows:
        return rows
    out, last = [], list(q0)
    for q in rows:
        if max(abs(a - b) for a, b in zip(q, last)) >= max_dq:
            out.append(list(q))
            last = q
    if not out or out[-1] != list(rows[-1]):
        out.append(list(rows[-1]))
    return out


def _urdf_fk():
    """肘部约束用的 URDF FK（navigation/arm_fk.py，和 Agent2Act 用同一份 G2_crsB_90D.urdf）。"""
    if not _FK:
        try:
            from navigation.arm_fk import UrdfFK, find_urdf
            u = find_urdf(robot=ROBOT.name)
            _FK.append(UrdfFK(u, robot=ROBOT.name) if u else None)
        except Exception:
            _FK.append(None)
    return _FK[0]


class SkillState:
    def __init__(self, cfg, calib, nav, gt):
        self.cfg, self.calib, self.nav, self.gt = cfg, calib, nav, gt
        self.job = None
        self.pending = {}
        self.n_jobs = 0
        self.calls = 0          # 本回合真正下发的技能调用
        self.failures = 0
        self.last = None
        self.t_issue = None
        self.mem = {}           # 原子操作跨决策的记忆（reach 看到的门面 / 目标点；skills/atoms.py）
        self.image_sizes = {}   # 没有静态标定时（G1）：最近一帧观测里各相机的源分辨率（skills_context 的 image_sizes）


STATE: SkillState = None

# 手臂技能执行时守住底盘：ActionChunk.base 缺省为空 = 不发底盘指令，底盘不受控，手臂一动就被带着转
# （12-01 K02 L1 下抓途中底盘转了 -13°、L4 漂了 24°，手按出发时的底座系落到离橘子 18–24 cm 的台面上，合爪抓空）。
# 每块都带 POSE_DELTA（相对块开始时的底盘位姿），把底盘拉回技能开始时的位姿；定位同导航（机器人自身位姿，不是场景真值）。
# G1（腿式）缺省不守：POSE_DELTA 到桥那边会变成 base_goal，机器人会迈步；站稳由全身控制器管
BASE_HOLD = os.environ.get("SKILL_BASE_HOLD", "1" if ROBOT.base_hold else "0") == "1"
BASE_HOLD_MAX_M = float(os.environ.get("SKILL_BASE_HOLD_MAX_M", "0.03"))
BASE_HOLD_MAX_DEG = float(os.environ.get("SKILL_BASE_HOLD_MAX_DEG", "3.0"))


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _hold_base(job, ch):
    if not BASE_HOLD or "push_base" in job.name.split("+") or ch.base:
        return
    try:
        cur = job.ctx.pose_world()
    except Exception:
        cur = None
    if cur is None:
        ch.base = [[0.0, 0.0, 0.0] for _ in range(ch.steps)]
        return
    if getattr(job, "base_anchor", None) is None:
        job.base_anchor = tuple(cur)
    if getattr(job, "base_drift", None) is None:
        job.base_drift = (0.0, 0.0)
    ax, ay, ayaw = job.base_anchor
    dxw, dyw = ax - cur[0], ay - cur[1]
    c, s = math.cos(cur[2]), math.sin(cur[2])
    dx, dy = c * dxw + s * dyw, -s * dxw + c * dyw              # 世界 → 当前底座系
    dyaw = _wrap(ayaw - cur[2])
    d = math.hypot(dx, dy)
    job.base_drift = (max(job.base_drift[0], d), max(job.base_drift[1], abs(math.degrees(dyaw))))
    if d < 0.004 and abs(dyaw) < math.radians(0.3):
        dx = dy = dyaw = 0.0
    if d > BASE_HOLD_MAX_M:
        dx, dy = dx * BASE_HOLD_MAX_M / d, dy * BASE_HOLD_MAX_M / d
    lim = math.radians(BASE_HOLD_MAX_DEG)
    dyaw = max(-lim, min(lim, dyaw))
    ch.base = [[dx, dy, dyaw] for _ in range(ch.steps)]


def _drift_summary(job):
    dr = getattr(job, "base_drift", None)
    return {"base_drift_max": {"m": round(dr[0], 3), "deg": round(dr[1], 1)}} if dr else {}


class A2ACtx:
    """skills/atoms.py、skills/library.py 要的动作接口，落到 Agent2Act 的执行器（BaseMotionExecutor → urdf_joint）上。"""

    def __init__(self, base_exec, spec):
        self.base_exec, self.spec, self.cfg = base_exec, spec, STATE.cfg
        self._cal_cache = {}
        self.memory = STATE.mem

    # ---- 动作块
    def compile(self, obs, waypoints):
        from agent2act.domain.models import ContractError, Decision
        d = Decision(mode="motion", instruction="skill", reason="skill",
                     motion={"frame": "base_link", "waypoints": waypoints})
        try:
            ch = self.base_exec.executor.generate(obs, d)
            bad = self._margin_violation(ch)
            if bad:
                # 逆解落在“肘部内收”的分支：2 号关节贴着限位，仿真里肘部顶到躯干、关节停在 -1.78（指令 -2.06），
                # 手差 9 cm / 16°（2026-12-01 K01 技能参考解 5/5 都这样；参考解 orange_ik.py 同一个坑）→ 多初值换一支
                raise ContractError(f"IK branch too close to joint limits ({bad})")
            STATE.last_cmd = {"left": list(ch.left_arm[-1]), "right": list(ch.right_arm[-1])}
        except ContractError as e:
            # 局部逆解（从当前关节角出发）不收敛：多初值重解，按关节插值走过去（同参考解 tools/kosmo/g2m/orange_ik.py：
            # 从开局 / 收手姿态连续求解够不到“手指朝下”这类大幅转腕的位姿）
            ch = self._multiseed(obs, waypoints, e)
        ch.metadata["compiler"] = "skill:" + str(ch.metadata.get("compiler"))
        return ch

    def _margin_ok(self, q_arm, side):
        lims = self.base_exec.executor.spec.joint_limits
        n = len(self.spec.left_joints)
        lim = lims[:n] if side == "left" else lims[n:2 * n]
        for j, m in (self.cfg.ik_joint_margin or {}).items():
            j = int(j)
            lo, hi = lim[j]
            if q_arm[j] - lo < m or hi - q_arm[j] < m:
                return f"joint{j + 1}={q_arm[j]:.3f} within {m} of [{lo:.3f}, {hi:.3f}]"
        return None

    def _margin_violation(self, ch):
        for side, rows in (("left", ch.left_arm), ("right", ch.right_arm)):
            for row in rows[::max(1, len(rows) // 8)] + rows[-1:]:
                bad = self._margin_ok(row, side)
                if bad:
                    return f"{side} {bad}"
        return None

    def _multiseed(self, obs, waypoints, err):
        from agent2act.domain.actions import body_start
        from agent2act.domain.models import ContractError, normalized_pose
        import random
        ex = self.base_exec.executor
        wp = waypoints[-1] if waypoints else None          # 直线分段时按终点重解（回退成关节插值）
        sides = [s for s in ("left", "right") if wp is not None and f"{s}_pose" in wp]
        if wp is None or len(sides) != 1 or not hasattr(ex, "ik"):
            raise L.SkillFailure("ik_unreachable", str(err))
        side = sides[0]
        target = normalized_pose(wp[f"{side}_pose"], f"{side}_pose")
        body = body_start(obs, self.spec)
        try:
            q0 = list(ex._bounded_start(obs)[0])
        except ContractError:
            q0 = list(obs.joints)
        n = len(self.spec.left_joints)
        sl = slice(0, n) if side == "left" else slice(n, 2 * n)
        lims = ex.spec.joint_limits
        rng = random.Random(1234)
        seeds = []
        r = list(q0)
        r[sl] = self.cfg.retract_joints[side]
        seeds.append(r)
        for _ in range(int(os.environ.get("SKILL_IK_SEEDS", "48"))):
            s = list(q0)
            s[sl] = [rng.uniform(lo + 0.05, hi - 0.05) for lo, hi in lims[sl]]
            seeds.append(s)
        def _solve(seed):
            try:
                return list(ex.ik.solve(target, list(seed), body, side))
            except ContractError:
                return None

        # 49 个初值的逆解互不相关、逆解本身确定（数值 IK 自带固定种子的重启）：在 fork 子进程里分组并行算（同 reach 候选并行，
        # plan_workers / SKILL_PLAN_WORKERS），全部算完后按原来的初值顺序、原来的规则挑 —— 和串行逐位相同。
        # 12-07 n27 最终集：low 档 302 次 ik_unreachable 每次约 101 s，其中约 40 s 在这里串行。子进程没按时算完的组回到本进程补算
        workers = A._plan_workers(self.cfg)
        if workers > 1 and not CUROBO and len(seeds) > 1:
            import time as _time
            groups = [list(range(k, len(seeds), workers)) for k in range(min(workers, len(seeds)))]
            res = A._parallel_attempts(groups, lambda g: ([(i, _solve(seeds[i])) for i in groups[g]], []), workers,
                                       _time.monotonic() + float(os.environ.get("SKILL_MULTISEED_DEADLINE_S", "300")))
            sols, done = [None] * len(seeds), set()
            for r in res:
                if r and r[0]:
                    for i, q in r[0]:
                        sols[i] = q
                        done.add(i)
            for i in range(len(seeds)):
                if i not in done:
                    sols[i] = _solve(seeds[i])
        else:
            sols = [_solve(seed) for seed in seeds]
        best = None
        for q in sols:
            if q is None:
                continue
            margin = min(min(v - lo, hi - v) for v, (lo, hi) in zip(q[sl], lims[sl]))
            if margin < 0.03 or self._margin_ok(q[sl], side):
                continue
            cost = sum(abs(a - b) for a, b in zip(q[sl], q0[sl])) - 2.0 * min(margin, 0.3)
            if best is None or cost < best[0]:
                best = (cost, q)
        if best is None:
            raise L.SkillFailure("ik_unreachable", f"{err} (also no solution from {len(seeds)} IK seeds)")
        q = best[1]
        dq = max(abs(a - b) for a, b in zip(q[sl], q0[sl]))
        dur = max(float(wp.get("duration_s") or 0.0), dq / 0.6, 1.0)
        ch = self.joint_chunk(obs, {side: q[sl]}, min(dur, self.max_chunk_s()))
        if wp.get("grippers") is not None:
            g0, g1 = list(ch.grippers[0]), list(wp["grippers"])
            for k in range(ch.steps):
                f = min(1.0, (k + 1) / max(1, ch.steps // 3))
                ch.grippers[k] = [a + f * (b - a) for a, b in zip(g0, g1)]
        ch.metadata.update(compiler="multiseed_ik", ik_fallback={"seeds": len(seeds), "max_joint_delta": round(dq, 3)})
        return ch

    def max_chunk_s(self):
        return self.spec.max_chunk_steps * self.spec.dt_s * 0.9

    def _hold(self, obs, steps):
        from agent2act.domain.actions import hold_chunk
        return hold_chunk(obs, self.spec, steps=max(1, min(int(steps), self.spec.max_chunk_steps)))

    def grip_chunk(self, obs, grips, ramp_s, hold_s):
        ramp = max(1, math.ceil(ramp_s / self.spec.dt_s))
        hold = max(0, math.ceil(hold_s / self.spec.dt_s))
        ch = self._hold(obs, ramp + hold)
        g0 = list(ch.grippers[0])
        lo = [b[0] for b in self.spec.gripper_bounds]
        hi = [b[1] for b in self.spec.gripper_bounds]
        g1 = [min(h, max(l, v)) for v, l, h in zip(grips, lo, hi)]
        for k in range(ch.steps):
            f = min(1.0, (k + 1) / ramp)
            ch.grippers[k] = [a + f * (b - a) for a, b in zip(g0, g1)]
        ch.metadata.update(compiler="skill:grippers")
        return ch

    def joint_chunk(self, obs, targets: dict, dur_s):
        steps = max(1, math.ceil(dur_s / self.spec.dt_s))
        ch = self._hold(obs, steps)
        n = len(self.spec.left_joints)
        q0 = list(obs.joints[:2 * n])
        q1 = list(q0)
        if "left" in targets:
            q1[:n] = targets["left"]
        if "right" in targets:
            q1[n:] = targets["right"]
        if self.spec.joint_limits:
            q1 = [min(h, max(l, v)) for v, (l, h) in zip(q1, self.spec.joint_limits)]
        for k in range(ch.steps):
            f = 0.5 - 0.5 * math.cos(math.pi * (k + 1) / ch.steps)
            q = [a + f * (b - a) for a, b in zip(q0, q1)]
            ch.left_arm[k], ch.right_arm[k] = q[:n], q[n:]
        ch.metadata.update(compiler="skill:joints")
        return ch

    def base_chunk(self, obs, delta, dur_s):
        steps = max(1, math.ceil(dur_s / self.spec.dt_s))
        ch = self._hold(obs, steps)
        ch.base = [list(delta) for _ in range(ch.steps)]
        ch.metadata.update(compiler="skill:base")
        return ch

    # ---- 传感器 / 本体
    def issued_grippers(self, obs):
        from agent2act.domain.actions import gripper_start
        return gripper_start(obs, self.spec)[0]

    def measured_grippers(self, obs):
        return obs.command_grippers(self.spec)

    def eef(self, obs, arm):
        return obs.eef(arm, "base_link")

    # ---- 规划（skills/planner.py，照参考解 orange_ik.py）
    def q14(self, obs):
        from agent2act.domain.models import ContractError
        try:
            return list(self.base_exec.executor._bounded_start(obs)[0])
        except (ContractError, AttributeError):
            return list(obs.joints[:2 * len(self.spec.left_joints)])

    def planner(self, obs, arm):
        from agent2act.domain.actions import body_start
        from skills.planner import ArmPlanner
        ex = self.base_exec.executor
        body = body_start(obs, self.spec)
        fk = _urdf_fk()

        def ik(pose, q, side):
            return ex.ik.solve(pose, list(q), body, side)

        def quick_ik(pose, q, side):
            # 随机初值：不做 Agent2Act 逆解内部的扰动重启（skills/planner.ArmPlanner.quick_ik）
            keep = getattr(ex.ik, "restarts", None)
            if keep is None:
                return ik(pose, q, side)
            ex.ik.restarts = self.cfg.plan_seed_ik_restarts
            try:
                return ik(pose, q, side)
            finally:
                ex.ik.restarts = keep

        def elbow(q, side):
            if fk is None:
                return None
            return float(fk.arm_points(list(q), body)[side][2][1])      # arm_*_link4（列表从 link2 起）

        def tcp_z(q, side):
            if fk is None:
                return None
            return float(fk.arm_points(list(q), body)[side][-1][2])     # 最后一个点 = gripper_*_center_link

        def tcp_pos(q, side):
            return fk.arm_points(list(q), body)[side][-1]               # gripper_*_center_link（base_link xyz）

        c = self.cfg
        pl = ArmPlanner(ik, elbow, ex.spec.joint_limits[:2 * len(self.spec.left_joints)], c.tcp_offset, tcp_z=tcp_z,
                        n_arm=len(self.spec.left_joints), elbow_min_y=c.elbow_min_y,
                        joint_margin=c.plan_joint_margin, extra_margin=c.ik_joint_margin)
        pl.tcp_pos = tcp_pos if fk is not None else None                # reach 快速失败（skills/atoms.plan_reach_group）
        if c.plan_seed_ik_restarts >= 0:
            pl.quick_ik = quick_ik
        return pl

    # ---- 身体（set_posture）：body 关节 = 升降 / 前倾 / 侧倾 / 转腰（Agent2Act 的路点只开放 waist_yaw，这里直接给 body 行）
    def free_path(self, obs, arm, clear_points=()):
        """cuRobo 的“从当前姿态进到目标关节配置”：先用这一帧头部深度更新障碍（模型给的点附近清空），返回
        fn(home14, q_target14) -> 行（失败抛 PlanError）；cuRobo 没开 / 没深度时返回 None（用自己的进入方式）。"""
        from skills.planner import PlanError
        cp = _curobo(self.body_now(obs))
        if cp is None:
            return None
        cam, depth = self.camera(obs, "head"), self.depth(obs, "head")
        if cam is None or depth is None:
            _log(event="curobo_scene", arm=arm, skipped="no head depth / calibration")
            return None
        try:
            cp.set_locks(self.body_now(obs))
            sx, sy = depth.width / cam.width, depth.height / cam.height
            K = np.array([[cam.fx * sx, 0, cam.cx * sx], [0, cam.fy * sy, cam.cy * sy], [0, 0, 1.0]])
            d = np.where(depth.valid(), depth.mm / 1000.0, 0.0)
            info = cp.update_scene(d, K, cam.T, self.q14(obs), clear_points=[np.asarray(p, float) for p in clear_points if p is not None])
        except Exception as e:                                  # noqa: BLE001
            _log(event="curobo_scene", arm=arm, error=f"{type(e).__name__}: {e}"[:300])
            return None
        _log(event="curobo_scene", arm=arm, **info)
        stats = {"calls": 0, "ok": 0, "s": 0.0}
        # 调试回放：SKILL_CUROBO_DUMP=<目录> 时把这一帧的输入（深度、内外参、关节、清空点）和每次规划的目标关节存成 npz，
        # 离线用 tools/skills/curobo_replay.py 复现（不起仿真）
        dump_dir = os.environ.get("SKILL_CUROBO_DUMP")
        dump = None
        if dump_dir:
            os.makedirs(dump_dir, exist_ok=True)
            dump = {"path": os.path.join(dump_dir, f"scene_{len(os.listdir(dump_dir)):03d}_{arm}.npz"), "targets": [], "homes": [],
                    "ok": []}
            dump["base"] = dict(depth_m=d.astype(np.float32), K=K, T=np.asarray(cam.T, float), q14=np.asarray(self.q14(obs), float),
                                body=np.asarray(self.body_now(obs), float),
                                clear=np.asarray([p for p in clear_points if p is not None], float).reshape(-1, 3))

        def save_dump():
            if dump:
                np.savez_compressed(dump["path"], **dump["base"], targets=np.asarray(dump["targets"], float).reshape(-1, 14),
                                    homes=np.asarray(dump["homes"], float).reshape(-1, 14), ok=np.asarray(dump["ok"], bool))
        save_dump()

        def fn(home, q_target):
            stats["calls"] += 1
            r = cp.plan_joint(list(home), list(q_target))
            if dump:
                dump["targets"].append(list(q_target)); dump["homes"].append(list(home)); dump["ok"].append(r["rows"] is not None)
                save_dump()
            stats["s"] = round(stats["s"] + r["s"], 2)
            _log(event="curobo_plan", arm=arm, ok=r["rows"] is not None, s=r["s"], reason=r.get("reason"), diag=r.get("diag"),
                 rows=len(r["rows"]) if r["rows"] else 0)
            if r["rows"] is None:
                raise PlanError(r["reason"])
            stats["ok"] += 1
            return _resample_rows(r["rows"], home)
        fn.stats = stats
        return fn

    def body_now(self, obs):
        from agent2act.domain.actions import body_start
        return list(body_start(obs, self.spec))

    def body_measured(self, obs):
        return list(obs.body or self.body_now(obs))

    def body_limits(self):
        return [tuple(l) for l in self.spec.body_limits]

    def body_chunk(self, obs, target, dur_s):
        steps = max(1, math.ceil(dur_s / self.spec.dt_s))
        ch = self._hold(obs, steps)
        b0 = list(ch.body[0]) if ch.body else self.body_now(obs)
        lim = self.body_limits()
        b1 = [min(h, max(l, v)) for v, (l, h) in zip(target, lim)]
        for k in range(ch.steps):
            f = 0.5 - 0.5 * math.cos(math.pi * (k + 1) / ch.steps)
            ch.body[k] = [x + f * (y - x) for x, y in zip(b0, b1)]
        ch.metadata.update(compiler="skill:posture")
        return ch

    def merge_arm_chunks(self, left_ch, right_ch):
        """both_arms：左手那一块取左臂和左夹爪、右手那一块取右臂和右夹爪，按步合成一块；短的那块保持最后一点。
        两块都是关节指令（JOINT_ABS）才能合；腰 / 底盘取左手那块的（原子操作不动腰，底盘由守底盘统一给）。"""
        from agent2act.domain.models import ActionChunk
        if left_ch.kind != right_ch.kind or left_ch.frame != right_ch.frame:
            raise L.SkillFailure("ik_unreachable", f"both_arms: cannot merge {left_ch.kind} and {right_ch.kind} motions")
        n = max(left_ch.steps, right_ch.steps)

        def pad(rows):
            rows = [list(r) for r in rows]
            return rows + [list(rows[-1])] * (n - len(rows)) if rows else rows

        la, lg = pad(left_ch.left_arm), pad(left_ch.grippers)
        ra, rg = pad(right_ch.right_arm), pad(right_ch.grippers)
        body = pad(left_ch.body) if left_ch.body else pad(right_ch.body)
        grips = [[lg[k][0], rg[k][1]] for k in range(n)]
        meta = dict(left_ch.metadata)
        # 12-03：原来整份复制左手块的 metadata，cartesian_path 只有左手块那么长；右手块更长时 Agent2Act 读
        # path[arm][steps-1] 越界（IndexError，inference_backend_failed，回合直接判死：超市 r3 提篮走 / 双手抱箱）。
        # 路径左手取左块、右手取右块，各自补齐到合成后的步数；只描述单臂编译过程的字段去掉
        lp, rp = left_ch.metadata.get("cartesian_path"), right_ch.metadata.get("cartesian_path")
        if isinstance(lp, dict) and isinstance(rp, dict) and lp.get("left") and rp.get("right"):
            meta["cartesian_path"] = {"left": pad(lp["left"]), "right": pad(rp["right"])}
        else:
            meta.pop("cartesian_path", None)
        for k in ("local_ik", "generated_endpoint", "motion_steps", "target_hold_steps"):
            meta.pop(k, None)
        meta.update(compiler="skill:both_arms")
        return ActionChunk(left_ch.kind, left_ch.frame, left_ch.dt_s, la, ra, grips, meta, body, [])

    def rows_chunks(self, obs, arm, rows, seconds_per_row, grip=None):
        """关节点列 → 动作块（从当前关节指令出发，点间线性插值；夹爪可在第一块里渐变到 grip）。"""
        n = len(self.spec.left_joints)
        sl = slice(0, n) if arm == "left" else slice(n, 2 * n)
        per = max(1, math.ceil(seconds_per_row / self.spec.dt_s))
        q_prev = self.q14(obs)
        seq = []
        for r in rows:
            for k in range(1, per + 1):
                seq.append([a + (b - a) * k / per for a, b in zip(q_prev[sl], list(r)[sl])])
            q_prev = list(r)
        cap = int(self.spec.max_chunk_steps * 0.9)
        out = []
        for i in range(0, len(seq), cap):
            part = seq[i:i + cap]
            ch = self._hold(obs, len(part))
            for k, q in enumerate(part):
                if arm == "left":
                    ch.left_arm[k] = list(q)
                else:
                    ch.right_arm[k] = list(q)
            if grip is not None and i == 0:
                gi = 0 if arm == "left" else 1
                g0 = ch.grippers[0][gi]
                ramp = max(1, min(len(part), math.ceil(0.5 / self.spec.dt_s)))
                for k in range(len(part)):
                    ch.grippers[k][gi] = g0 + (grip - g0) * min(1.0, (k + 1) / ramp)
            elif grip is not None:
                gi = 0 if arm == "left" else 1
                for k in range(len(part)):
                    ch.grippers[k][gi] = grip
            ch.metadata.update(compiler="skill:planned_joints")
            out.append(ch)
        return out

    def debug_pose(self, obs, arm, what, commanded, err_m, err_deg):
        ex = self.base_exec.executor
        fk = None
        try:
            from agent2act.domain.actions import body_start
            fk = ex.fk.poses(list(obs.joints), body_start(obs, self.spec))[arm]
        except Exception as e:
            fk = f"{type(e).__name__}: {e}"
        n = len(self.spec.left_joints)
        q_obs = list(obs.joints[:n]) if arm == "left" else list(obs.joints[n:2 * n])
        q_cmd = (getattr(STATE, "last_cmd", None) or {}).get(arm)
        _log(event="arrival", what=what, arm=arm, q_cmd=[round(v, 4) for v in q_cmd] if q_cmd else None,
             q_obs=[round(v, 4) for v in q_obs], q_lim=[[round(a, 3), round(b, 3)] for a, b in
                                                      (ex.spec.joint_limits[:n] if arm == "left" else ex.spec.joint_limits[n:2 * n])],
             commanded=[round(v, 4) for v in commanded],
             observed=[round(v, 4) for v in obs.eef(arm, "base_link")], fk_joints=fk, error_m=round(err_m, 4),
             error_deg=round(err_deg, 1), body=list(obs.body or []), issued_body=obs.issued_body_targets)

    def camera(self, obs, name):
        if STATE.calib is None:
            # 没有静态标定（G1）：用观测里每帧的内外参（Agent2FootAct 的桥随图像给，optical_to_base_link，源分辨率）
            cal = ((obs.images or {}).get(name) or {}).get("calibration") if isinstance((obs.images or {}).get(name), dict) else None
            if isinstance(cal, dict) and cal.get("available") is not False and "optical_to_base_link" in cal and "fx" in cal:
                return Camera(cal, cal["optical_to_base_link"])
            return None
        key = id(obs)
        if key not in self._cal_cache:
            self._cal_cache = {key: STATE.calib.for_observation(obs)}
        e = self._cal_cache[key].get(name)
        if not e or "optical_to_base_link" not in e:
            return None
        return Camera(e["intrinsics"], e["optical_to_base_link"])

    def depth(self, obs, name):
        try:
            return DepthImage.from_observation_item((obs.images or {}).get(name + "_depth"))
        except ValueError:
            return None

    def waist_limits(self):
        names = self.spec.body_joints
        j = ROBOT.waist_yaw_joint
        if j in names:
            return tuple(self.spec.body_limits[names.index(j)])
        return (-math.pi, math.pi)

    def pose_world(self):
        return STATE.nav.NAV.pose() if STATE.nav and STATE.nav.NAV else None

    def resolve_goal(self, goal):
        if STATE.nav is None:
            raise L.SkillFailure("no_localization", "navigation module not loaded")
        return STATE.nav._resolve_goal(goal, self.pose_world())


def _note_image_sizes(obs):
    for cam, item in (obs.images or {}).items():
        cal = item.get("calibration") if isinstance(item, dict) else None
        if isinstance(cal, dict) and cal.get("width") and cal.get("height"):
            STATE.image_sizes[cam] = (int(cal["width"]), int(cal["height"]))


def _skill_of(wps):
    if not isinstance(wps, list):
        return None
    for w in wps:
        if isinstance(w, dict) and SKILL_KEYS & set(w):
            return w
    return None


def _strict_check(wps):
    from agent2act.domain.models import ContractError
    for w in wps or []:
        if not isinstance(w, dict):
            continue
        if "navigate_to" in w:
            continue
        if "base_move" in w and ALLOW_BASE_MOVE:
            bm = w["base_move"]
            try:
                dist = math.hypot(float(bm[0]), float(bm[1]))
            except Exception:
                dist = 0.0
            if BASE_MOVE_MAX_M > 0 and dist > BASE_MOVE_MAX_M + 1e-6:
                raise ContractError(
                    f"skill track: base_move is only for small base corrections (at most {BASE_MOVE_MAX_M:.2f} m per "
                    f"waypoint, got {dist:.2f} m). Use navigate_to to drive further (it plans around obstacles and "
                    "limits speed).")
            continue
        raw = sorted(set(w) & {"left_pose", "right_pose", "waist_yaw", "grippers", "base_move"})
        if raw:
            raise ContractError(
                f"skill track: direct {raw} commands are not available in this benchmark. Use skill waypoints "
                "(one skill per waypoint): " + ", ".join(sorted(SKILL_KEYS | {"navigate_to"}))
                + ("" if not ALLOW_BASE_MOVE else ", or base_move for small base corrections")
                + ". A waypoint with only duration_s waits in place.")


# 技能序列执行期间仿真不取图（12-05）：序列开始时建这个文件、结束时删（仿真端 bmk/adapters/geniesim_nav_fast.py 的
# BMK_IMAGE_SKIP_FILE 是同一个路径，存在时观测只取关节 / 底盘状态，照常等稳）。原子操作在序列开始时就用新图解析好了，
# 执行中只用本体状态；开微波炉参考解的剖析里观测出图占仿真主线程约 31%
SKILL_FAST_FILE = os.environ.get("SKILL_FAST_FILE", "")


def _skill_fast(on: bool):
    if not SKILL_FAST_FILE:
        return
    try:
        if on:
            open(SKILL_FAST_FILE, "w").close()
        elif os.path.exists(SKILL_FAST_FILE):
            os.remove(SKILL_FAST_FILE)
    except OSError:
        pass


def _check_chunk_meta(ch):
    """技能拼出来的动作块：metadata 里的逐步末端路径（cartesian_path）短于块的步数时去掉（Agent2Act 跟踪反馈按
    path[arm][steps-1] 取，短了就抛异常、整回合判死）。只去掉对不上的诊断信息，不改动作本身。"""
    path = (ch.metadata or {}).get("cartesian_path")
    if path is None:
        return
    ok = isinstance(path, dict) and all(isinstance(path.get(a), list) and len(path[a]) >= ch.steps for a in ("left", "right"))
    if not ok:
        ch.metadata.pop("cartesian_path", None)
        ch.metadata.pop("generated_endpoint", None)
        _log(event="chunk_meta_dropped", what="cartesian_path", steps=ch.steps,
             path_len={a: len(path.get(a) or []) for a in ("left", "right")} if isinstance(path, dict) else None)


class _ExcToSkillLog(logging.Handler):
    """Agent2Act 服务端 logger.exception 的堆栈进 SKILL_LOG（它自己的 JSON 日志只留 exception_type，12-03 超市 r3 两个回合
    inference_backend_failed（ValueError / IndexError）查不到出处）。"""

    def emit(self, record):
        if record.exc_info:
            import traceback
            try:
                _log(event="server_exception", message=record.getMessage(),
                     traceback="".join(traceback.format_exception(*record.exc_info))[-6000:])
            except Exception:                                   # noqa: BLE001
                pass


def _patch():
    global STATE
    logging.getLogger("agent2act.service.server").addHandler(_ExcToSkillLog())
    a2a_cfg = _argv_config()
    nav = _load_nav() if os.environ.get("SKILL_NAV", "1") != "0" else None
    if nav is not None:
        nav._patch()
        # 导航加速时（NAV_FAST_FILE）导航期间仿真不渲染；结束导航的那一帧观测还是导航前的旧图，导航补丁拿它直接调规划器，
        # 模型 / 技能看到的是旧图（12-01 K01：把手真值点投到图中央，深度读出 2.04 m 的地面）。导航结束后多发一块 2 步原地保持，
        # 让下一次决策拿到重新渲染的观测（不改 tools/nav/a2a_nav_serve.py）
        orig_next = nav.NavJob.next_chunk

        def nav_next(self, obs, spec):
            if getattr(self, "_refresh_sent", False):
                return None
            ch = orig_next(self, obs, spec)
            if ch is None and self.done and self.started:
                self._refresh_sent = True
                from agent2act.domain.actions import hold_chunk
                h = hold_chunk(obs, spec, steps=2)
                h.metadata.update(compiler="navigate_to", nav_phase="refresh_observation")
                return h
            return ch

        nav.NavJob.next_chunk = nav_next
    calib = None
    rc = (a2a_cfg.get("planner") or {}).get("rgb_camera_calibration")
    if not rc and ROBOT.static_calibration:   # 脚本规划器（参考解）的配置里没有相机标定：从同机型的模型配置里取
        src = os.environ.get("SKILL_CALIB_FROM") or str(CODE / (ROBOT.calib_from or ""))
        rc = (json.load(open(src)).get("planner") or {}).get("rgb_camera_calibration") if os.path.isfile(src) else None
    if rc:
        from agent2act.adapters.planners.static_rgb_calibration import StaticRgbCalibration
        calib = StaticRgbCalibration(rc)
    gt = None
    if os.environ.get("SKILL_GT") or ALLOW_GT_ARGS:
        if EVAL is None or not hasattr(EVAL, "oracle"):
            raise SystemExit("SKILL_GT / 参考解（SKILL_ALLOW_GT_ARGS）要评测插件提供真值：设 SKILL_EVAL_PLUGIN（见 docs/INTERFACE.md）")
        gt = EVAL.oracle.GtProvider.from_env(nav)
    STATE = SkillState(_load_cfg(a2a_cfg), calib, nav, gt)
    truth_guard.install()

    from agent2act.adapters.motion import base as basemod
    from agent2act.adapters.planners import responses
    from agent2act.application import runtime as rtmod
    from agent2act.domain.actions import hold_chunk
    from agent2act.domain.models import ContractError

    responses.BASE_INSTRUCTIONS = responses.BASE_INSTRUCTIONS + SKILL_INSTRUCTIONS(STRICT, ALLOW_BASE_MOVE,
                                                                                   unsupported=ROBOT.unsupported,
                                                                                   base_move_max_m=BASE_MOVE_MAX_M)

    orig_describe = basemod.BaseMotionExecutor.describe

    def describe(self):
        d = orig_describe(self)
        try:
            d["skills"] = skills_context(STATE, STRICT, ALLOW_BASE_MOVE, MAX_CALLS, unsupported=ROBOT.unsupported,
                                         base_move_max_m=BASE_MOVE_MAX_M)
        except Exception as e:                       # 上下文出错不能拖垮规划
            d["skills"] = {"error": f"{type(e).__name__}: {e}"}
        return d

    basemod.BaseMotionExecutor.describe = describe

    orig_generate = basemod.BaseMotionExecutor.generate     # 已经是导航补丁包过的

    def generate(self, observation, decision):
        motion = decision.motion
        wps = motion.get("waypoints") if isinstance(motion, dict) else None
        if STATE.calib is None:
            _note_image_sizes(observation)
        if isinstance(wps, list) and ROBOT.unsupported:
            for w in wps:
                bad = sorted(set(w) & set(ROBOT.unsupported)) if isinstance(w, dict) else []
                if bad:
                    raise ContractError(f"{bad[0]} is not available on this robot: {ROBOT.unsupported[bad[0]]}")
        if STATE.gt is not None and isinstance(wps, list) and len(wps) == 1 and isinstance(wps[0], dict) \
                and "navigate_to" in wps[0]:
            g0 = wps[0]["navigate_to"]
            if isinstance(g0, dict) and g0.get("gt") is True and not ALLOW_GT_ARGS:
                raise ContractError("\"gt\" is not a navigate_to goal")
            try:
                g, used = STATE.gt.navigate_goal(g0)
            except Exception as e:
                _log(event="gt_error", skill="navigate_to", error=f"{type(e).__name__}: {e}")
                g, used = g0, False
            if used:
                wps[0]["navigate_to"] = g
                _log(event="gt_navigate_to", model_goal=g0, goal=g)
        w = _skill_of(wps)
        if w is None:
            if STRICT:
                _strict_check(wps)
            return orig_generate(self, observation, decision)
        # 一次决策 = 一串原子操作：每个路点正好一个原子操作（skills/atoms.py）；navigate_to 单独一次决策
        steps = []
        for k, wp in enumerate(wps):
            names = sorted(SKILL_KEYS & set(wp)) if isinstance(wp, dict) else []
            if len(names) != 1 or set(wp) - set(names):
                bad = sorted(wp) if isinstance(wp, dict) else wp
                raise ContractError(f"waypoint {k + 1}: each waypoint of a skill decision is exactly one skill "
                                    f"{{\"<skill>\": {{arguments}}}}, got {bad}"
                                    + ("; navigate_to must be the only waypoint of its decision"
                                       if isinstance(wp, dict) and "navigate_to" in wp else ""))
            steps.append((names[0], wp[names[0]] if wp[names[0]] is not None else {}))
        if MAX_CALLS and STATE.calls >= MAX_CALLS:
            # 调用次数用完：写 POLICY_DONE_FILE 让钩子判定并结束回合（失败的技能不耗仿真时间，判定卡的 t_max 触发不了，
            # 12-02 超市抓可乐：模型连续 9 次逆解无解，仿真才走了 6 s）
            path = os.environ.get("POLICY_DONE_FILE")
            if path and not os.path.exists(path):
                with open(path + ".tmp", "w") as f:
                    json.dump({"status": "abandon", "reason": "skill_budget_exhausted", "calls": STATE.calls,
                               "wall": time.time()}, f)
                os.replace(path + ".tmp", path)
                _log(event="policy_done", status="abandon", reason="skill_budget_exhausted", calls=STATE.calls)
            raise ContractError(f"skill budget exhausted ({MAX_CALLS} skill decisions this episode); finish with status "
                                "complete or abandon")
        ctx = A2ACtx(self, self.spec)
        gt_used = []
        if STATE.gt is not None:
            subst = []
            for name, args in steps:
                if isinstance(args, dict):
                    if args.get("gt") is True and not ALLOW_GT_ARGS:
                        raise ContractError("\"gt\" is not a skill argument")
                    try:
                        args, used = STATE.gt.substitute(name, dict(args), observation, allow_all=ALLOW_GT_ARGS)
                        gt_used += used
                    except Exception as e:            # 真值读不到（钩子还没写真值文件等）：按原参数走，记日志
                        _log(event="gt_error", skill=name, error=f"{type(e).__name__}: {e}")
                subst.append((name, args))
            steps = subst
        STATE.n_jobs += 1
        jid = STATE.n_jobs
        name = "+".join(n for n, _ in steps)
        try:
            with truth_guard.active():                     # 规则 1：技能解析参数 / 执行时不能读真值
                job = A.SequenceJob(ctx, observation, steps, gt_used)
        except L.SkillFailure as f:
            job = A.failed_job(ctx, steps, f, gt_used)
        job.jid = jid
        job.t0 = None
        # 守底盘的锚点取决策时的底盘位姿：技能参数（像素反投影 / 真值点）都是按这一刻的底座系换算的
        # （12-02 K02 L4：开局底盘一直在漂，锚点取第一块动作时已经又转了 2°，手偏 2–3 cm 捏在橘子边上，抬起滑脱）
        try:
            job.base_anchor = tuple(ctx.pose_world()) if ctx.pose_world() is not None else None
        except Exception:
            job.base_anchor = None
        STATE.pending[jid] = job
        # 第一块只是 2 步原地保持：Agent2Act 的 runtime 会把规划出来的第一块截到 execute_steps，技能的动作块从下一次观测起
        # 由 step 补丁直接下发（不截断，同导航）
        ch = hold_chunk(observation, self.spec, steps=2)
        ch.metadata.update(compiler="skill", skill=name, skill_job_id=jid)
        return ch

    basemod.BaseMotionExecutor.generate = generate

    orig_step = rtmod.AgentRuntime.step                  # 已经是导航补丁包过的

    def finish(rt, job):
        STATE.job = None
        if job.result.get("result") == "failed":
            STATE.failures += 1
        summary = {"skills": job.name, **job.result, "chunks": job.chunks, **_drift_summary(job),
                   "sim_s": round(job.sim_steps * rt.spec.dt_s, 2) if getattr(job, "sim_steps", None) else 0.0,
                   "wall_s": round(time.time() - job.t0, 1) if job.t0 else 0.0}
        if job.gt_used:
            summary["ground_truth_parameters"] = job.gt_used
        if STATE.gt is not None and STATE.gt.feedback:
            summary["truth_feedback"] = STATE.gt.truth_feedback()
        # 下划线开头的字段（如 reach 快速失败的 _fast_fail / _position_miss_m）只进技能日志，不给模型（失败不给提示，规则 3）
        msg = {k: v for k, v in summary.items() if k not in ("trace",) and not str(k).startswith("_")}
        msg["steps"] = [{k: v for k, v in st.items() if k != "trace" and not str(k).startswith("_")}
                        for st in getattr(job, "steps", None) or []]
        STATE.last = msg
        rt._record({"status": "skill_finished", **msg,
                    "meaning": "Result of the skill sequence. 'executed' only means every motion was carried out; it does "
                               "NOT check the task. On failure, failed_step says which skill stopped the sequence (the "
                               "skills before it were executed, the ones after it were not). Judge the effect (door "
                               "angle, object in place, grasp held) from the new images before the next step."})
        for k, st in enumerate(getattr(job, "steps", None) or []):           # 每个原子操作一条（track_summary 按技能统计）
            _log(event="finished", job=job.jid, call=STATE.calls, step=k + 1, **st)
        if not getattr(job, "steps", None):                                  # 解析就失败：一条，算在第一个操作上
            _log(event="finished", job=job.jid, call=STATE.calls, step=1, skill=job.name.split("+")[0],
                 **{k: v for k, v in job.result.items() if k != "steps"})
        _log(event="sequence_finished", job=job.jid, call=STATE.calls, **summary)

    def step(self, obs):
        key = (*obs.episode_key, obs.instruction)
        job = STATE.job
        if job is not None and key != self.episode_key:
            STATE.job = job = None
        if job is not None and not obs.done:
            from dataclasses import replace
            if self._last_issued is not None:
                obs = replace(obs, issued_gripper_targets=list(self._last_issued.grippers[-1]),
                              issued_body_targets=list(self._last_issued.body[-1]) if self._last_issued.body else None)
            if job.t0 is None:
                job.t0 = time.time()
            try:
                with truth_guard.active():
                    ch = job.next_chunk(obs)
            except Exception as e:                       # 技能代码出错：按失败收尾，不拖垮回合
                job.fail_now(L.SkillFailure("blocked", f"skill error: {type(e).__name__}: {e}"))
                ch = None
            if ch is not None:
                self.sequence += 1
                try:
                    self.validator.validate(ch, obs)
                except Exception as e:
                    job.fail_now(L.SkillFailure("ik_unreachable", f"generated motion rejected: {e}"))
                    ch = None
            if ch is not None:
                _hold_base(job, ch)
                job.sim_steps = getattr(job, "sim_steps", 0) + ch.steps
                _check_chunk_meta(ch)
                ch.metadata.update(sequence=self.sequence, mode="motion", planner_status="continue",
                                   issued_steps=ch.steps, generated_steps=ch.steps, skill=job.name)
                self._last_issued = ch
                self._last_observed = obs
                self.event_sink({"episode": self.episode_key, "sequence": self.sequence, "status": "skill_step",
                                 "skill": job.name, "steps": ch.steps, "compiler": ch.metadata.get("compiler")})
                return ch
            finish(self, job)
            if SKILL_FAST_FILE and os.path.exists(SKILL_FAST_FILE):
                # 序列执行期间没取图，这一帧观测里的图是序列开始前的：删标志、原地保持 2 步，下一次决策拿重新渲染的观测
                _skill_fast(False)
                from agent2act.domain.actions import hold_chunk
                h = hold_chunk(obs, self.spec, steps=2)
                self.sequence += 1
                h.metadata.update(compiler="skill:refresh_observation", sequence=self.sequence, mode="motion",
                                  planner_status="continue", issued_steps=h.steps, generated_steps=h.steps)
                self._last_issued = h
                self._last_observed = obs
                return h
        STATE.pending = {}
        ch = orig_step(self, obs)
        jid = (ch.metadata or {}).get("skill_job_id") if ch is not None else None
        if jid is not None and jid in STATE.pending:
            job = STATE.pending[jid]                      # 真正下发的那个候选
            STATE.job = job
            STATE.calls += 1
            job.t0 = time.time()
            _log(event="issued", job=jid, call=STATE.calls, skill=job.name, args=job.args,
                 resolved=job.resolved, gt=job.gt_used,
                 immediate_failure=job.result if job.done else None)
            if not job.done:
                _skill_fast(True)
        STATE.pending = {}
        return ch

    rtmod.AgentRuntime.step = step

    orig_reset = rtmod.AgentRuntime.reset

    def reset(self):
        _skill_fast(False)
        STATE.job, STATE.last, STATE.calls, STATE.failures = None, None, 0, 0
        STATE.mem = {}
        return orig_reset(self)

    rtmod.AgentRuntime.reset = reset

    # 技能执行中的请求不写 trace（同导航：每个请求带三路相机 + 深度约 5 MB）
    from agent2act.service import session as sesmod
    orig_handle = sesmod.AgentSession.handle

    def handle(self, request):
        if STATE.job is not None and not STATE.job.done and os.environ.get("SKILL_TRACE", "0") != "1":
            return self._handle(request)
        return orig_handle(self, request)

    sesmod.AgentSession.handle = handle

    # 运行方式（runtimes/：hierarchical 分层规划、code_policy 代码生成）：配置旁边有 <名字>.runtime.json 才装，
    # 把 Agent2Act 的规划器包一层；没有这个文件时 A 轨完全不变
    from runtimes import load_sidecar
    rt_cfg = load_sidecar(_argv_config_path())
    if rt_cfg:
        from runtimes.agent2act_hook import install as install_runtime
        install_runtime(rtmod, rt_cfg, log=_log, last_result=lambda: STATE.last)


if __name__ == "__main__":
    # 用法同 scripts/serve_llm.py；当前目录须是 genie_sim 的 source/agent2act（PYTHONPATH=src）
    sys.path.insert(0, "src")
    _patch()
    sys.argv = ["serve_llm.py"] + sys.argv[1:]
    runpy.run_path("scripts/serve_llm.py", run_name="__main__")
