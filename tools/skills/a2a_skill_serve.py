"""A 轨（技能轨，主榜）的 Agent2Act 启动器：照常起 genie_sim 自带的 Agent2Act（scripts/serve_llm.py），在本进程里打补丁，
genie_sim 和 Agent2Act 的源码都不改（同 tools/nav/a2a_nav_serve.py、tools/kosmo/a2a_oracle_serve.py 的做法）。

模型拿到的接口 = 带参数、会失败的技能（skills/library.py）。motion 决策里唯一的 waypoint 写成 {"<技能名>": {参数}}：
  {"navigate_to": <目标>}                                                   导航（tools/nav/a2a_nav_serve.py，原样复用）
  {"look_at": {"point": <点>} | {"yaw_deg": 度}}                            转腰看向
  {"grasp": {"arm", "point", "approach", "finger_yaw_deg", "fingers", "insert_m"}}
  {"place": {"arm", "point", "release_height_m"}}
  {"open_articulated": {"arm", "handle", "direction", "target_deg", "pull_m"}}
  {"push_cart": {"goal": <navigate_to 的目标写法>}}
  {"release": {"arm"}}  {"retract": {"arm"}}
  <点> = {"camera": "head" | "hand_left" | "hand_right", "pixel": [u, v]}（模型看到的那张图上的像素）或 {"base": [x, y, z]}
技能执行期间不调模型；结束后 recent_events 里加一条 skill_finished（executed / failed + 原因），模型据此继续。

A 轨严格模式（SKILL_STRICT=1，缺省）：不接受模型直接给末端位姿 / 腰角 / 夹爪（那是 B 轨）；base_move 缺省允许（SKILL_ALLOW_BASE_MOVE=0 关）。

环境变量：
  SKILL_CONFIG     技能参数（缺省 configs/skills/g2crsb90d.json）
  SKILL_LOG        每次调用一行的 jsonl（调用、解析后的参数、结果、耗时、动作块数）；报告的“技能调用次数 / 失败次数”从这里算
  SKILL_STRICT     1（缺省）A 轨严格模式；0 技能和末端位姿混用（调试）
  SKILL_ALLOW_BASE_MOVE 1（缺省）
  SKILL_MAX_CALLS  每回合技能调用上限（缺省不限；到了之后再调用技能被拒，模型只能结束）
  SKILL_GT         诊断层 D2：逗号分隔要换成真值的参数，如 open_articulated.handle,open_articulated.direction,navigate_to.goal,
                   grasp.point,place.point,feedback（见 skills/oracle.py）；需要 SKILL_TASK + SKILL_MANIFEST + BMK_TARGET_FILE
  SKILL_ALLOW_GT_ARGS 1：参数里写 {"gt": true} 的技能全部参数取真值（只给参考解脚本 configs/agent2act/*_skill_ref_*.json 用）
  其余导航相关变量同 tools/nav/a2a_nav_serve.py（NAV_MAP、NAV_PLACES、BMK_TARGET_FILE、POLICY_DONE_FILE、NAV_FAST_FILE…）

  cd /workspace/source/agent2act && PYTHONPATH=src python3.12 $CODE/tools/skills/a2a_skill_serve.py --config ... --port ...
"""
import importlib.util
import json
import math
import os
import runpy
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))

from skills import library as L  # noqa: E402
from skills.geometry import Camera, DepthImage  # noqa: E402
from skills.instructions import SKILL_INSTRUCTIONS, skills_context  # noqa: E402

LOG = os.environ.get("SKILL_LOG", "")
STRICT = os.environ.get("SKILL_STRICT", "1") != "0"
ALLOW_BASE_MOVE = os.environ.get("SKILL_ALLOW_BASE_MOVE", "1") != "0"
MAX_CALLS = int(os.environ.get("SKILL_MAX_CALLS", "0") or 0)
ALLOW_GT_ARGS = os.environ.get("SKILL_ALLOW_GT_ARGS", "0") == "1"
SKILL_KEYS = set(L.SKILLS)


def _log(**kw):
    if not LOG:
        return
    kw.setdefault("wall", round(time.time(), 3))
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(kw, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")


def _argv_config() -> dict:
    a = sys.argv
    for i, x in enumerate(a):
        if x == "--config" and i + 1 < len(a):
            return json.load(open(a[i + 1]))
        if x.startswith("--config="):
            return json.load(open(x.split("=", 1)[1]))
    return {}


def _load_cfg(a2a_cfg: dict) -> L.SkillConfig:
    p = os.environ.get("SKILL_CONFIG") or str(CODE / "configs/skills/g2crsb90d.json")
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


def _urdf_fk():
    """肘部约束用的 URDF FK（navigation/arm_fk.py，和 Agent2Act 用同一份 G2_crsB_90D.urdf）。"""
    if not _FK:
        try:
            from navigation.arm_fk import UrdfFK, find_urdf
            u = find_urdf()
            _FK.append(UrdfFK(u) if u else None)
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


STATE: SkillState = None


class A2ACtx:
    """skills/library.py 要的动作接口，落到 Agent2Act 的执行器（BaseMotionExecutor → urdf_joint）上。"""

    def __init__(self, base_exec, spec):
        self.base_exec, self.spec, self.cfg = base_exec, spec, STATE.cfg
        self._cal_cache = {}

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
        best = None
        for seed in seeds:
            try:
                q = ex.ik.solve(target, list(seed), body, side)
            except ContractError:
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

        def elbow(q, side):
            if fk is None:
                return None
            return float(fk.arm_points(list(q), body)[side][2][1])      # arm_*_link4（列表从 link2 起）

        def tcp_z(q, side):
            if fk is None:
                return None
            return float(fk.arm_points(list(q), body)[side][-1][2])     # 最后一个点 = gripper_*_center_link

        c = self.cfg
        return ArmPlanner(ik, elbow, ex.spec.joint_limits[:2 * len(self.spec.left_joints)], c.tcp_offset, tcp_z=tcp_z,
                          n_arm=len(self.spec.left_joints), elbow_min_y=c.elbow_min_y,
                          joint_margin=c.plan_joint_margin, extra_margin=c.ik_joint_margin)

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
        j = "idx05_body_joint5"
        if j in names:
            return tuple(self.spec.body_limits[names.index(j)])
        return (-math.pi, math.pi)

    def pose_world(self):
        return STATE.nav.NAV.pose() if STATE.nav and STATE.nav.NAV else None

    def resolve_goal(self, goal):
        if STATE.nav is None:
            raise L.SkillFailure("no_localization", "navigation module not loaded")
        return STATE.nav._resolve_goal(goal, self.pose_world())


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
            continue
        raw = sorted(set(w) & {"left_pose", "right_pose", "waist_yaw", "grippers", "base_move"})
        if raw:
            raise ContractError(
                f"skill track: direct {raw} commands are not available in this benchmark. Use one skill waypoint per "
                "decision: " + ", ".join(sorted(SKILL_KEYS | {"navigate_to"}))
                + ("" if not ALLOW_BASE_MOVE else ", or base_move for small base corrections")
                + ". A waypoint with only duration_s waits in place.")


def _patch():
    global STATE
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
    if not rc:          # 脚本规划器（参考解）的配置里没有相机标定：从同机型的模型配置里取
        src = os.environ.get("SKILL_CALIB_FROM") or str(CODE / "configs/agent2act/g2crsb90d_gemini4argon.json")
        rc = (json.load(open(src)).get("planner") or {}).get("rgb_camera_calibration") if os.path.exists(src) else None
    if rc:
        from agent2act.adapters.planners.static_rgb_calibration import StaticRgbCalibration
        calib = StaticRgbCalibration(rc)
    gt = None
    if os.environ.get("SKILL_GT") or ALLOW_GT_ARGS:
        from skills.oracle import GtProvider
        gt = GtProvider.from_env(nav)
    STATE = SkillState(_load_cfg(a2a_cfg), calib, nav, gt)

    from agent2act.adapters.motion import base as basemod
    from agent2act.adapters.planners import responses
    from agent2act.application import runtime as rtmod
    from agent2act.domain.actions import hold_chunk
    from agent2act.domain.models import ContractError

    responses.BASE_INSTRUCTIONS = responses.BASE_INSTRUCTIONS + SKILL_INSTRUCTIONS(STRICT, ALLOW_BASE_MOVE)

    orig_describe = basemod.BaseMotionExecutor.describe

    def describe(self):
        d = orig_describe(self)
        try:
            d["skills"] = skills_context(STATE, STRICT, ALLOW_BASE_MOVE, MAX_CALLS)
        except Exception as e:                       # 上下文出错不能拖垮规划
            d["skills"] = {"error": f"{type(e).__name__}: {e}"}
        return d

    basemod.BaseMotionExecutor.describe = describe

    orig_generate = basemod.BaseMotionExecutor.generate     # 已经是导航补丁包过的

    def generate(self, observation, decision):
        motion = decision.motion
        wps = motion.get("waypoints") if isinstance(motion, dict) else None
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
        if len(wps) != 1:
            raise ContractError("a skill must be the only waypoint of its decision")
        names = sorted(SKILL_KEYS & set(w))
        if len(names) != 1 or set(w) - set(names):
            raise ContractError(f"one skill per waypoint and nothing else in it, got {sorted(w)}")
        name = names[0]
        if MAX_CALLS and STATE.calls >= MAX_CALLS:
            raise ContractError(f"skill budget exhausted ({MAX_CALLS} calls this episode); finish with status complete "
                                "or abandon")
        args = w[name] if w[name] is not None else {}
        ctx = A2ACtx(self, self.spec)
        gt_used = []
        if STATE.gt is not None and isinstance(args, dict):
            if args.get("gt") is True and not ALLOW_GT_ARGS:
                raise ContractError("\"gt\" is not a skill argument")
            try:
                args, gt_used = STATE.gt.substitute(name, dict(args), observation, allow_all=ALLOW_GT_ARGS)
            except Exception as e:                    # 真值读不到（钩子还没写真值文件等）：按原参数走，记日志
                _log(event="gt_error", skill=name, error=f"{type(e).__name__}: {e}")
        STATE.n_jobs += 1
        jid = STATE.n_jobs
        try:
            resolved = L.resolve(ctx, observation, name, args)
            job = L.SkillJob(name, ctx, resolved, args, gt_used)
        except L.SkillFailure as f:
            job = L.SkillJob.__new__(L.SkillJob)
            job.name, job.ctx, job.resolved, job.args, job.gt_used = name, ctx, None, args, gt_used
            job.started, job.chunks = True, 0
            job.fail_now(f)
        job.jid = jid
        job.t0 = None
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
        summary = {"skill": job.name, **job.result, "chunks": job.chunks,
                   "sim_s": round(job.sim_steps * rt.spec.dt_s, 2) if getattr(job, "sim_steps", None) else 0.0,
                   "wall_s": round(time.time() - job.t0, 1) if job.t0 else 0.0}
        if job.gt_used:
            summary["ground_truth_parameters"] = job.gt_used
        if STATE.gt is not None and STATE.gt.feedback:
            summary["truth_feedback"] = STATE.gt.truth_feedback()
        msg = {k: v for k, v in summary.items() if k not in ("trace",)}
        STATE.last = msg
        rt._record({"status": "skill_finished", **msg,
                    "meaning": "Result of the skill call. 'executed' only means the motion was carried out; it does NOT "
                               "check the task. Judge the effect (door angle, object in place, grasp held) from the new "
                               "images before the next step."})
        _log(event="finished", job=job.jid, call=STATE.calls, **summary)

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
                job.sim_steps = getattr(job, "sim_steps", 0) + ch.steps
                ch.metadata.update(sequence=self.sequence, mode="motion", planner_status="continue",
                                   issued_steps=ch.steps, generated_steps=ch.steps, skill=job.name)
                self._last_issued = ch
                self._last_observed = obs
                self.event_sink({"episode": self.episode_key, "sequence": self.sequence, "status": "skill_step",
                                 "skill": job.name, "steps": ch.steps, "compiler": ch.metadata.get("compiler")})
                return ch
            finish(self, job)
        STATE.pending = {}
        ch = orig_step(self, obs)
        jid = (ch.metadata or {}).get("skill_job_id") if ch is not None else None
        if jid is not None and jid in STATE.pending:
            job = STATE.pending[jid]                      # 真正下发的那个候选
            STATE.job = job
            STATE.calls += 1
            job.t0 = time.time()
            _log(event="issued", job=jid, call=STATE.calls, skill=job.name, args=job.args,
                 resolved=L.public(job.resolved) if job.resolved else None, gt=job.gt_used,
                 immediate_failure=job.result if job.done else None)
        STATE.pending = {}
        return ch

    rtmod.AgentRuntime.step = step

    orig_reset = rtmod.AgentRuntime.reset

    def reset(self):
        STATE.job, STATE.last, STATE.calls, STATE.failures = None, None, 0, 0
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


if __name__ == "__main__":
    # 用法同 scripts/serve_llm.py；当前目录须是 genie_sim 的 source/agent2act（PYTHONPATH=src）
    sys.path.insert(0, "src")
    _patch()
    sys.argv = ["serve_llm.py"] + sys.argv[1:]
    runpy.run_path("scripts/serve_llm.py", run_name="__main__")
