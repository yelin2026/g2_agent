"""导航技能：全局路径 + 局部避障，输出一段段 POSE_DELTA 底盘指令。

仿真端（genie_sim pi_env）的底盘接口是“相对本段开始时位姿的目标位姿”（POSE_DELTA），由 SwervePosePlanner 在
段长（步数 / 30 s）内伺服到位，free_base 任务每次取观测前还会等底盘停稳。所以这里的局部控制是“跳步”式的：
每个决策周期（一次仿真请求）选一个前方的跟踪点（carrot），下发一段位姿差，段长按速度 / 加速度限幅算，
到了停稳再看下一步。好处是每段起停都受控（防倾倒、带物不甩），代价是走走停停。

每个周期：
  1. 定位（真值或里程计）、底盘倾角检查（> tilt_stop_deg 原地等）。
  2. 到达判定：位置 < pos_tol 且朝向 < yaw_tol。
  3. 动态障碍叠加进栅格（人体替身多留 human_keep_m）；前方 lookahead 内路径被挡 → 重新规划；规划不出来 → 原地等，
     等超过 wait_timeout_s 判 blocked。
  4. 选跳步：沿路径往前取 hop 长的点，按外形（含伸出的手臂和手里的东西）逐位姿检查扫过的区域，不行就缩短；
     朝向默认沿行进方向（窄过道里手臂顺着过道），原地转身扫不过去时保持当前朝向横移。
  5. 速度：空载 v_max / 带物 v_carry，离障碍近（外形到障碍 < near_clear_m）线性降到 v_min，离人 < 1.5 m 再降；
     段长 = 梯形速度曲线时间（a_max / a_carry）+ settle_s。
  6. 卡住检测：连续几段实际位移远小于指令 → 加大膨胀重新规划；次数用完判 stuck。
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .footprint import Footprint
from .grid import OccupancyGrid
from .planner import GlobalPlanner, Path, path_length
from .sources import Localizer, ObstacleSource, Pose, compose, relative, wrap


@dataclass
class NavParams:
    v_max: float = 0.5            # 空载线速度上限 m/s（仿真底盘上限 1.0）
    v_carry: float = 0.3          # 带物线速度上限
    v_min: float = 0.2
    w_max: float = 0.8            # 角速度上限 rad/s（仿真上限 1.57）
    w_carry: float = 0.5
    a_max: float = 0.5            # 线加速度上限 m/s²（段长按梯形曲线算）
    a_carry: float = 0.25
    alpha_max: float = 1.0        # 角加速度上限 rad/s²
    alpha_carry: float = 0.6
    hop_max: float = 1.2          # 每段最多走多远
    hop_carry: float = 0.8
    hop_min: float = 0.08
    near_clear_m: float = 0.20    # 外形到障碍小于这个就减速
    human_keep_m: float = 0.55    # 和人（替身）保持的距离（NAV.AVOID 要求 ≥ 0.5 m）
    human_slow_m: float = 1.5
    human_horizon_s: float = 8.0  # 行人位置往前预测多久（按观测到的速度），预测扫过的区域也当障碍
    human_sigma_mps: float = 0.05 # 预测不确定度：每秒半径多加这么多
    human_wait_s: float = 12.0    # 只被行人挡住时先原地等这么久，再考虑绕远路（新路线比剩余路程长 1.5 倍以上才算绕远）
    v_human: float = 0.25
    dyn_keep_m: float = 0.10      # 其他动态障碍（纸箱 / 堆头）多留的余量
    settle_s: float = 0.6         # 每段末尾留给伺服收敛的时间
    pos_tol: float = 0.05
    yaw_tol_deg: float = 3.0
    dock_clear_m: float = 0.02    # 末段贴近操作站位时外形到障碍的最小距离
    tight_clear_m: float = 0.025  # 按 padding 找不到路时放宽到这个（窄过道、临时障碍旁边挤过去）
    squeeze_clear_m: float = 0.008  # 最后一档：比底盘只宽 2–3 cm 的过道（kosmo 水吧台和岛台之间 0.81 m），只能横移挤过去；
                                    # 这一档限速 v_min
    allow_squeeze: bool = False     # 打开最后一档（kosmo 场景用；超市 2026-11-28 在 1–2.5 cm 余量处擦过货架，缺省关）
    turn_spot_m: float = 1.2       # 起点转不开、按原朝向走不通时，在这么远内找能整圈转身的点（_plan_via_turn_spot）
    escape_m: float = 0.3         # 开局 / 离开站位时外形已经贴着障碍：前这么远只要求不更贴近
    turn_first_deg: float = 5.0   # 朝向差大于这个先原地转再走（和规划时“拐点上原地转身、段内朝向不变”的检查一致）
    lookahead_m: float = 2.5      # 前方多远内检查动态障碍挡路
    wait_timeout_s: float = 20.0  # 规划不出来时最多等多久（仿真秒，按下发的等待段累计）
    wait_steps: int = 15          # 等待时每次保持多少步
    tilt_stop_deg: float = 4.0    # 底盘倾角超过就停下等
    stuck_ratio: float = 0.3      # 实际位移 < 指令 × 这个比例算一次没走动
    stuck_limit: int = 3
    max_replans: int = 30
    timeout_s: float = 300.0      # 导航总时长上限（仿真秒，按下发步数累计）
    dt: float = 1.0 / 30
    max_steps: int = 256
    heading: str = "travel"       # travel：朝行进方向；keep：保持朝向横移；goal：一开始就转到终点朝向
    tight_settle_s: float = 0.3   # 离障 < tight_clear_m + 2 cm 的段：每个小段多给这么久收敛（连续走时跟踪滞后 / 横偏 2–3 cm，
                                  # 2026-11-28 P2P-04 在 2.5 cm 余量处擦到货架角）
    pace_s: float = 0.4           # 每段拆成这么长的小段逐段下发（中间目标按梯形速度曲线排）；0 = 整段一次下发。
                                  # genie_sim 的底盘伺服（SwervePosePlanner）不按段长匀速走：1.2 m / 4.4 s 的一段实测
                                  # 冲到 0.97 m/s、过冲 9 cm（2026-11-28）。拆成小段后峰值速度受中间目标间距限制


def trapezoid_time(d: float, v: float, a: float) -> float:
    """从静止到静止走 d 的最短时间（速度上限 v、加速度上限 a）。"""
    d = abs(d)
    if d < 1e-9:
        return 0.0
    if d <= v * v / a:
        return 2.0 * math.sqrt(d / a)
    return d / v + v / a


@dataclass
class NavResult:
    status: str                    # moving / waiting / arrived / failed
    delta: Optional[List[float]] = None   # 下发的 POSE_DELTA [dx, dy, dyaw]（None = 不带底盘指令，保持上一个目标）
    steps: int = 0
    reason: str = ""
    info: Dict = field(default_factory=dict)


class Navigator:
    def __init__(self, grid: OccupancyGrid, localizer: Localizer, footprint: Callable[[], Footprint] | Footprint,
                 obstacles: Optional[ObstacleSource] = None, params: Optional[NavParams] = None,
                 log: Optional[Callable[[dict], None]] = None):
        self.grid = grid
        self.planner = GlobalPlanner(grid)
        self.loc = localizer
        self._fp = footprint
        self.obs = obstacles or ObstacleSource()
        self.p = params or NavParams()
        self.log = log or (lambda e: None)
        self.goal: Optional[Tuple[float, float, Optional[float]]] = None
        self.path: Optional[Path] = None
        self.done = True
        self.stats: Dict = {}

    # ---------- 外部接口 ----------
    def footprint(self) -> Footprint:
        return self._fp() if callable(self._fp) else self._fp

    def start(self, goal: Sequence[Optional[float]], label: str = "", carrying: Optional[bool] = None) -> NavResult:
        """开始导航到世界系 (x, y, yaw)；yaw 为 None 表示不管终点朝向。"""
        gx, gy = float(goal[0]), float(goal[1])
        gyaw = None if len(goal) < 3 or goal[2] is None else float(goal[2])
        self.goal = (gx, gy, gyaw)
        self.label = label
        self.carrying_override = carrying
        self.done = False
        self.path = None
        self.wait_s = 0.0
        self.sim_s = 0.0
        self.stuck = 0
        self.slow_moves = 0
        self.replans = 0
        self.prev: Optional[Tuple[Pose, Tuple[float, float, float]]] = None
        self.queue: List[Tuple[Tuple[float, float, float], int]] = []      # 拆好的小段：(世界系目标位姿, 步数)
        self.human_wait = 0.0
        self.hop_start: Optional[Pose] = None
        self.hop_info: Dict = {}
        self.stats = {"goal": [gx, gy, gyaw], "label": label, "hops": 0, "waits": 0, "replans": 0, "stuck_events": 0,
                      "min_clearance_m": math.inf, "min_human_dist_m": math.inf, "issued_s": 0.0, "plans": []}
        pose = self.loc.pose()
        if pose is None:
            return NavResult("waiting", reason="no_pose")
        self.stats["start"] = list(pose)
        if not self._replan(pose, reason="start"):
            # 静态图上都找不到路：直接失败（目标在墙里 / 被围死）
            self.done = True
            return NavResult("failed", reason="no_path", info={"goal": self.stats["goal"]})
        self.stats["planned_length_m"] = round(self.path.length, 3)
        return NavResult("moving", info={"path": self.path.describe()})

    def cancel(self) -> None:
        self.done = True

    # ---------- 内部 ----------
    def _carrying(self, fp: Footprint) -> bool:
        return fp.carrying if self.carrying_override is None else bool(self.carrying_override)

    def _now(self) -> float:
        t = getattr(self.obs, "time", lambda: None)()
        return self.sim_s if t is None else float(t)

    def _predict_humans(self, humans: List[Tuple[float, float, float]]) -> List[Tuple[float, float, float, float, float]]:
        """按相邻两次观测估计每个行人的速度（最近邻关联），返回 (x, y, r, vx, vy)。"""
        now = self._now()
        prev_t, prev = getattr(self, "_human_prev", (None, []))
        out = []
        for x, y, r in humans:
            vx = vy = 0.0
            if prev and prev_t is not None and now > prev_t + 1e-6:
                j = min(range(len(prev)), key=lambda k: math.hypot(prev[k][0] - x, prev[k][1] - y))
                dt = now - prev_t
                if math.hypot(prev[j][0] - x, prev[j][1] - y) < 2.0 * dt + 0.3:
                    vx, vy = (x - prev[j][0]) / dt, (y - prev[j][1]) / dt
            out.append((x, y, r, vx, vy))
        if now != prev_t:
            self._human_prev = (now, [(x, y) for x, y, _ in humans])
        return out

    def _dyn_grid(self, pose: Pose) -> Tuple[OccupancyGrid, List[Tuple[float, float, float]]]:
        circles, boxes = self.obs.obstacles()
        humans = [tuple(c[:3]) for c in circles if len(c) > 3 and c[3] == "human"]
        others = [c[:3] for c in circles if not (len(c) > 3 and c[3] == "human")]
        infl = [(x, y, r + self.p.dyn_keep_m) for x, y, r in others]
        for x, y, r, vx, vy in self._predict_humans(humans):
            infl.append((x, y, r + self.p.human_keep_m))
            v = math.hypot(vx, vy)
            if v > 0.05:                  # 预测扫过的区域（每 0.25 s 一个圆）
                for t in np.arange(0.25, self.p.human_horizon_s + 1e-9, 0.25):
                    infl.append((x + vx * t, y + vy * t, r + self.p.human_keep_m + self.p.human_sigma_mps * t))
        bx = [(cx, cy, hx + self.p.dyn_keep_m, hy + self.p.dyn_keep_m, yaw) for cx, cy, hx, hy, yaw in boxes]
        others_only = [(x, y, r + self.p.dyn_keep_m) for x, y, r in others]
        self._grid_nohuman = self.grid.with_obstacles(others_only, bx) if (others_only or bx) else self.grid
        if not infl and not bx:
            return self.grid, []
        return self.grid.with_obstacles(infl, bx), humans

    def _plan_path(self, pose: Pose, g: OccupancyGrid, turn_spot: bool = True) -> Optional[Path]:
        """A* 出栅格路径（按半径膨胀），再按完整外形拉直、给每段定车头朝向（_fp_shortcut）；不改状态。
        半径依次试：底盘内切半径 → 外形半宽 → 外接半径（外接半径膨胀出来的路任何朝向都过得去）；
        离障余量依次试 padding → tight_clear_m → squeeze_clear_m。"""
        fp = self.footprint()
        gx, gy, _ = self.goal
        tried = []
        res = g.resolution
        # 余量不小于栅格能保证的精度（0.75 格 / 0.3 格）：5 cm 格的地图上量出来的 2.5 cm 不可信（2026-11-28 P2P-04 擦货架）
        tight = max(self.p.tight_clear_m, 0.75 * res)
        squeeze = max(self.p.squeeze_clear_m, 0.3 * res)
        tiers = [fp.padding, min(fp.padding, tight)] + ([min(fp.padding, squeeze)] if self.p.allow_squeeze else [])
        for mc in tiers:
            # A* 膨胀半径 = 外形半径（不含 padding）+ 这一档余量。原来固定含 5 cm padding，放宽档位只放宽了外形检查、
            # A* 本身仍要 0.368 m 半径 —— kosmo 水吧台过道（宽约 0.69 m）永远无路（2026-11-29 K02 L2/L3 no_path）
            for r0 in (fp.inscribed, min(fp.half_width, fp.radius), fp.radius):
                r = r0 - fp.padding + mc
                if any(abs(r - t[0]) < 1e-3 and abs(mc - t[1]) < 1e-4 for t in tried):
                    continue
                tried.append((r, mc))
                path = self.planner.plan(pose[:2], (gx, gy), r, grid=g, shortcut=False)
                if path is None:
                    continue
                path.min_clear = mc
                if self._fp_shortcut(path, fp, g, pose):
                    return path
        self._last_tried = tried
        if turn_spot:
            return self._plan_via_turn_spot(pose, g, fp, tiers)
        return None

    def _plan_via_turn_spot(self, pose: Pose, g: OccupancyGrid, fp: Footprint, tiers) -> Optional[Path]:
        """起点转不开身、按当前朝向又走不通时（贴着柜台的抓取站位，过道只够顺着走、横着走不下）：
        在附近 turn_spot_m 内找一个整圈转身都扫得过的点，保持当前朝向直线挪过去，在那里转身再规划。
        2026-11-29 K02 L2：拿着橘子背对水吧台过道，朝柜台横移要 0.757 m 宽、过道 0.776 m，A* 那条线偏了 3.6 cm；
        西边 0.3 m 就是开阔处，但拉直只沿 A* 线走，想不到先过去转身。"""
        here = self.motion_clearance(g, fp, pose, pose)
        yaws = np.linspace(-math.pi, math.pi, 16, endpoint=False)
        cands = []
        for d in np.arange(0.15, self.p.turn_spot_m + 1e-9, 0.15):
            for ang in np.linspace(-math.pi, math.pi, 24, endpoint=False):
                cands.append((d, (pose[0] + d * math.cos(ang), pose[1] + d * math.sin(ang), pose[2])))
        for mc in tiers:
            need_move = min(mc, max(here - 0.005, 0.0))       # 离开时不比现在更贴近
            for d, spot in cands:
                if float(g.clearance(np.array([spot[0]]), np.array([spot[1]]))[0]) < fp.inscribed - fp.padding + mc:
                    continue
                if min(self.motion_clearance(g, fp, (spot[0], spot[1], y), (spot[0], spot[1], y)) for y in yaws) < mc:
                    continue
                if self.motion_clearance(g, fp, pose, spot) < need_move - 1e-9:
                    continue
                sub = self._plan_path(spot, g, turn_spot=False)
                if sub is None or sub.headings is None:
                    continue
                sub.points = np.vstack([np.asarray(pose[:2], float)[None], sub.points])
                sub.headings = [pose[2]] + list(sub.headings)
                sub.notes.append(f"turn_spot=({spot[0]:.2f},{spot[1]:.2f}) d={d:.2f}")
                return sub
        return None

    def _adopt(self, path: Path, pose: Pose, reason: str) -> None:
        fp = self.footprint()
        self.path = path
        self.queue = []
        self.replans += 1
        self.stats["replans"] = self.replans - 1
        self.stats["plans"].append({"reason": reason, "at": [round(v, 3) for v in pose], **path.describe()})
        self.log({"event": "plan", "reason": reason, "pose": pose, **path.describe(), "footprint": fp.describe(),
                  "points": np.round(path.points, 3).tolist(),
                  "headings_deg": [round(math.degrees(h), 1) for h in (path.headings or [])]})

    def _replan(self, pose: Pose, grid: Optional[OccupancyGrid] = None, reason: str = "") -> bool:
        path = self._plan_path(pose, grid or self.grid)
        if path is None:
            self.log({"event": "plan_failed", "reason": reason, "pose": pose, "tried": getattr(self, "_last_tried", [])})
            return False
        self._adopt(path, pose, reason)
        return True

    def _segment_heading(self, g, fp, a, b, prev, check: bool, min_clear: Optional[float] = None,
                         here: Optional[float] = None, end_yaw: Optional[float] = None,
                         end_clear: Optional[float] = None) -> Optional[float]:
        """线段 a→b 上能用的车头朝向：依次试（终点段先试终点朝向）行进方向 → 上一段朝向 → 正交方向（沿过道）→ 终点朝向；
        段内朝向不变，从上一段朝向原地转过来也要扫得过；终点段还要求到了终点能转到终点朝向。
        check=False（接入段）直接用行进方向 / 上一段朝向。here：起点本身的离障距离（见 motion_clear）。"""
        travel = math.atan2(b[1] - a[1], b[0] - a[0])
        if not check:
            return prev if prev is not None and np.linalg.norm(b - a) < 0.3 else travel
        cands = [travel] + ([prev] if prev is not None else []) + [round(travel / (math.pi / 2)) * (math.pi / 2)]
        if self.goal and self.goal[2] is not None:
            cands = ([self.goal[2]] + cands) if end_yaw is not None else (cands + [self.goal[2]])
        mc = fp.padding if min_clear is None else min_clear
        for yaw in cands:
            if prev is not None and abs(wrap(yaw - prev)) > 1e-3:
                if not self.motion_clear(g, fp, (a[0], a[1], prev), (a[0], a[1], yaw), mc, here):
                    continue
                if not self.motion_clear(g, fp, (a[0], a[1], yaw), (b[0], b[1], yaw), mc,
                                         None if here is None else min(here, self.motion_clearance(g, fp, (a[0], a[1], yaw), (a[0], a[1], yaw)))):
                    continue
            elif not self.motion_clear(g, fp, (a[0], a[1], yaw), (b[0], b[1], yaw), mc, here):
                continue
            if end_yaw is not None and abs(wrap(end_yaw - yaw)) > 1e-3 and \
                    self.motion_clearance(g, fp, (b[0], b[1], yaw), (b[0], b[1], end_yaw)) < (end_clear if end_clear is not None else mc):
                continue
            return yaw
        return None

    def _fp_shortcut(self, path: Path, fp: Footprint, g: OccupancyGrid, pose: Pose) -> bool:
        """按完整外形拉直栅格路径：从当前点往前倍增 / 二分找最远的、能用某个朝向直线走过去的点。
        要求的离障距离是 path.min_clear；从当前位姿出发的第一段如果本来就贴着障碍（开局靠墙 / 刚离开操作站位），
        前 escape_m 只要求“不比现在更贴近”；进终点的最后一段按 dock_clear_m（贴近操作站位）。
        终点有朝向、而终点附近（窄过道里）转不开身时，往回找一个能转过来的点：先走到那里转到终点朝向，再保持朝向横移 / 直行进去。
        起点 / 终点的接入段（A* 时在膨胀区里）不查，局部控制时细查。成功时改写 path.points / path.headings。"""
        raw = path.points
        n = len(raw)
        here = self.motion_clearance(g, fp, pose, pose)
        res = self._shortcut_part(path, fp, g, raw, 0, n - 1, pose[2], here, end_yaw=self.goal[2] if self.goal else None)
        if res is None and self.goal and self.goal[2] is not None:
            gyaw = self.goal[2]
            step = max(1, n // 40)
            for k in range(n - 2, 0, -step):
                tail = self._shortcut_part(path, fp, g, raw, k, n - 1, gyaw, None, end_yaw=None, fixed=gyaw)
                if tail is None:
                    continue
                head = self._shortcut_part(path, fp, g, raw, 0, k, pose[2], here, end_yaw=gyaw)
                if head is None:
                    continue
                res = (head[0] + tail[0][1:], head[1] + tail[1])
                path.notes.append(f"pre_rotate_at={k}/{n}")
                break
        if res is None:
            return False
        # 去掉零长度的段（先转身再走的拐点会重复出现）：拐点上的转身由下一段的朝向表达
        pts, heads = [res[0][0]], []
        for q, h in zip(res[0][1:], res[1]):
            if np.linalg.norm(np.asarray(q) - np.asarray(pts[-1])) < 1e-4:
                continue
            pts.append(q)
            heads.append(h)
        if len(pts) == 1:                       # 只要原地转身
            pts.append(res[0][-1])
            heads.append(res[1][-1] if res[1] else pose[2])
        path.points = np.array(pts)
        path.headings = heads
        return True

    def _shortcut_part(self, path, fp, g, raw, i0, i1, yaw0, here, end_yaw=None, fixed=None):
        """raw[i0..i1] 拉直；返回 (点列, 每段朝向) 或 None。end_yaw：到 raw[i1] 后要能转到这个朝向；fixed：只许用这个朝向。"""
        n = len(raw)
        lo = 1 if path.start_snap_m > 0 else 0
        hi = n - 1 - (1 if path.goal_snap_m > 0 else 0)
        pts, heads = [raw[i0]], []
        prev = yaw0

        def seg(i, j):
            mc = min(path.min_clear, self.p.dock_clear_m) if j == n - 1 else path.min_clear
            h_here = here if i == 0 else None
            if fixed is not None:
                if abs(wrap(fixed - prev)) > 1e-3 and not self.motion_clear(g, fp, (raw[i][0], raw[i][1], prev),
                                                                           (raw[i][0], raw[i][1], fixed), mc, h_here):
                    return None
                return fixed if self.motion_clear(g, fp, (raw[i][0], raw[i][1], fixed), (raw[j][0], raw[j][1], fixed), mc, h_here) else None
            return self._segment_heading(g, fp, raw[i], raw[j], prev, check=True, min_clear=mc, here=h_here,
                                         end_yaw=end_yaw if j == i1 else None,
                                         end_clear=min(mc, self.p.dock_clear_m) if j == n - 1 else path.min_clear)

        i = i0
        while i < i1:
            if i < lo or i >= hi:
                # 接入段（A* 的起点 / 终点在膨胀区里）：按最贴近的一档（squeeze_clear_m）查外形，转不开就保持朝向
                mc_snap = min(path.min_clear, self.p.squeeze_clear_m)
                if fixed is not None:
                    h = fixed if self.motion_clear(g, fp, (raw[i][0], raw[i][1], fixed), (raw[i + 1][0], raw[i + 1][1], fixed),
                                                   mc_snap, here if i == 0 else None) else None
                else:
                    h = self._segment_heading(g, fp, raw[i], raw[i + 1], prev, check=True, min_clear=mc_snap,
                                              here=here if i == 0 else None,
                                              end_yaw=end_yaw if i + 1 == i1 else None)
                if h is None:
                    return None
                pts.append(raw[i + 1]); heads.append(h); prev = h; i += 1
                continue
            limit = min(hi, i1)
            good, good_h, bad = None, None, None
            step = 1
            j = i + 1
            while j <= limit:
                h = seg(i, j)
                if h is None:
                    bad = j
                    break
                good, good_h = j, h
                if j == limit:
                    break
                step *= 2
                j = min(i + step, limit)
            if good is None:
                return None
            if bad is not None:                      # 二分：good 能走、bad 不能
                while bad - good > 1:
                    m = (good + bad) // 2
                    h = seg(i, m)
                    if h is None:
                        bad = m
                    else:
                        good, good_h = m, h
            pts.append(raw[good]); heads.append(good_h); prev = good_h
            i = good
        return pts, heads

    def motion_clear(self, g: OccupancyGrid, fp: Footprint, a: Sequence[float], b: Sequence[float],
                     min_clear: float, here: Optional[float] = None) -> bool:
        """a → b 扫得过（离障 ≥ min_clear）。here：起点本身的离障距离；起点已经贴着 / 压着障碍（here < min_clear）时，
        要求离开的前 escape_m 不更糟（≥ here − 5 mm），之后正常（≥ min_clear）。"""
        if here is not None and here < min_clear:
            if self.motion_clearance(g, fp, a, b) < max(here - 0.005, 0.0) - 1e-9 and here > 0:
                return False
            if math.hypot(b[0] - a[0], b[1] - a[1]) <= self.p.escape_m:
                return True
            return self.motion_clearance(g, fp, a, b, skip_m=self.p.escape_m) >= min_clear
        return self.motion_clearance(g, fp, a, b) >= min_clear

    @staticmethod
    def motion_clearance(g: OccupancyGrid, fp: Footprint, a: Sequence[float], b: Sequence[float], skip_m: float = 0.0) -> float:
        """从位姿 a 直线插值到 b（平移和转角同时）扫过时，外形边界到障碍的最小距离（0 = 碰上）。
        skip_m：离起点平移不到这么远的那一段不算（从贴着障碍的位置离开时用）。"""
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        dyaw = wrap(b[2] - a[2])
        n = max(1, int(math.ceil(d / 0.04)), int(math.ceil(abs(dyaw) / math.radians(4)))) + 1
        # 2.5D：底盘矩形（含躯干的投影）对全高障碍；伸出去的每个手臂连杆、手里的每个物体只对各自那段高度的障碍
        #（手举在柜台 / 桌面上方不算碰）。部件已含 padding，所以按“离障 ≥ 0 − padding”折算回统一的余量口径
        parts = fp.upper_parts() if g.zbins is not None else None
        if parts is not None:
            checks = [(fp.chassis_points(0.04), g, 0.0)] + [(pp, g.layer(*zr), fp.padding) for pp, zr in parts]
        else:
            checks = [(fp.points(0.04), g, 0.0)]
        best = math.inf
        for t in np.linspace(0.0, 1.0, n):
            if skip_m > 0 and t * d < skip_m:
                continue
            x, y, yaw = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * dyaw
            c, s = math.cos(yaw), math.sin(yaw)
            for local, gg, extra in checks:
                wx = x + c * local[:, 0] - s * local[:, 1]
                wy = y + s * local[:, 0] + c * local[:, 1]
                best = min(best, float(np.min(gg.clearance(wx, wy))) + extra)
        return best

    def _blocked_ahead(self, pose: Pose, g: OccupancyGrid, fp: Footprint) -> bool:
        """前方 lookahead_m 内的路径（按每段定好的车头朝向、完整外形）在叠加了动态障碍的栅格上还过不过得去。
        离终点 0.6 m 以内不查（终点附近由局部控制按贴近余量处理）。"""
        pts = self.path.points
        heads = self.path.headings or []
        k = self._progress_index(pose)
        a = np.array(self._along(pose, 0.0)[0])
        walked = 0.0
        for i in range(k, len(pts) - 1):
            b = pts[i + 1]
            seg = float(np.linalg.norm(b - a))
            if seg > 1e-6:
                end = b
                if walked + seg > self.p.lookahead_m:
                    end = a + (b - a) * ((self.p.lookahead_m - walked) / seg)
                near_goal = math.hypot(end[0] - self.goal[0], end[1] - self.goal[1]) < 0.6
                yaw = heads[i] if i < len(heads) else math.atan2(b[1] - a[1], b[0] - a[0])
                if not near_goal:
                    c = self.motion_clearance(g, fp, (a[0], a[1], yaw), (end[0], end[1], yaw))
                    if c < min(fp.padding, self.path.min_clear) - 1e-6:
                        # 当前所在位置本来就贴着（刚起步 / 让行中）：只看前面的部分
                        here = self.motion_clearance(g, fp, (a[0], a[1], yaw), (a[0], a[1], yaw))
                        if not (i == k and here < min(fp.padding, self.path.min_clear) and c >= here - 1e-3):
                            return True
                walked += float(np.linalg.norm(end - a))
            if walked >= self.p.lookahead_m:
                break
            a = b
        return False

    def _progress_index(self, pose: Pose) -> int:
        """离当前位置最近的路径段的起点下标。"""
        pts = self.path.points
        if len(pts) < 2:
            return 0
        p = np.array(pose[:2])
        best, bi = math.inf, 0
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            ab = b - a
            t = float(np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1))
            d = float(np.linalg.norm(a + t * ab - p))
            if d < best - 1e-9:
                best, bi = d, i
        return bi

    def _remaining_length(self, pose: Pose) -> float:
        pts = self.path.points
        k = self._progress_index(pose)
        cur = np.array(self._along(pose, 0.0)[0])
        return float(np.linalg.norm(pts[k + 1] - cur) + sum(np.linalg.norm(pts[i + 1] - pts[i]) for i in range(k + 1, len(pts) - 1))) \
            if k + 1 < len(pts) else 0.0

    def _progress_index_xy(self, xy) -> int:
        return self._progress_index((float(xy[0]), float(xy[1]), 0.0))

    def _along(self, pose: Pose, dist: float, stop_at_turn: bool = False) -> Tuple[np.ndarray, bool, int]:
        """从当前位置在路径上的投影往前 dist 米的点；返回 (点, 是否到了路径终点, 点所在的段号)。
        stop_at_turn：下一段车头朝向变了（> 2°）就停在拐点（转身只在规划时查过的拐点上做）。"""
        pts = self.path.points
        heads = self.path.headings or []
        k = self._progress_index(pose)
        p = np.array(pose[:2])
        a, b = pts[k], pts[min(k + 1, len(pts) - 1)]
        ab = b - a
        t = float(np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1))
        cur = a + t * ab
        if k + 1 < len(pts) - 1 and np.linalg.norm(b - cur) < 0.03:      # 已经到拐点：从下一段开始
            k, cur = k + 1, b.copy()
        left = dist
        i = k + 1
        while i < len(pts):
            seg = float(np.linalg.norm(pts[i] - cur))
            if seg >= left:
                return cur + (pts[i] - cur) * (left / max(seg, 1e-12)), False, i - 1
            left -= seg
            cur = pts[i]
            if stop_at_turn and i < len(heads) and abs(wrap(heads[i] - heads[i - 1])) > math.radians(2):
                return cur.copy(), i == len(pts) - 1, i - 1
            i += 1
        return pts[-1].copy(), True, len(pts) - 2

    def _undock(self, g, fp, pose, here_static, gx, gy):
        """贴着静态障碍（离障 < 余量）时往离障最远的方向小步挪（保持朝向）；没有更好的方向返回 None。"""
        best, best_c = None, here_static
        for ang in np.linspace(-math.pi, math.pi, 16, endpoint=False):
            for d in (0.1, 0.2, 0.3):
                tgt = (pose[0] + d * math.cos(pose[2] + ang), pose[1] + d * math.sin(pose[2] + ang), pose[2])
                c_end = self.motion_clearance(g, fp, tgt, tgt)
                if self.motion_clearance(g, fp, pose, tgt) < max(here_static - 0.005, 0.0) - 1e-9:
                    continue
                prog = -math.hypot(gx - tgt[0], gy - tgt[1]) * 1e-3      # 同样离障时略偏向终点方向
                if c_end + prog > best_c + 0.02:
                    best, best_c = tgt, c_end + prog
        return best

    def _hold(self, reason: str, info: Optional[dict] = None) -> NavResult:
        self.wait_s += self.p.wait_steps * self.p.dt
        self.sim_s += self.p.wait_steps * self.p.dt
        self.stats["waits"] += 1
        if self.wait_s > self.p.wait_timeout_s:
            self.done = True
            self.stats["result"] = "blocked"
            return NavResult("failed", reason="blocked", info={"why": reason, **(info or {})})
        return NavResult("waiting", None, self.p.wait_steps, reason=reason, info=info or {})

    # ---------- 每个决策周期 ----------
    def step(self) -> NavResult:
        if self.done or self.goal is None:
            return NavResult("failed", reason="not_started")
        p = self.p
        pose = self.loc.pose()
        if pose is None:
            return self._hold("no_pose")
        if self.sim_s > p.timeout_s:
            self.done = True
            self.stats["result"] = "timeout"
            return NavResult("failed", reason="timeout")
        fp = self.footprint()
        carrying = self._carrying(fp)
        if self.queue:
            r = self._next_sub(pose, fp)
            if r is not None:
                return r
        gx, gy, gyaw = self.goal
        dist = math.hypot(gx - pose[0], gy - pose[1])
        yaw_err = 0.0 if gyaw is None else abs(wrap(gyaw - pose[2]))
        # 卡住检测（和上一段的指令比）
        if self.prev is not None:
            p0, cmd = self.prev
            moved = math.hypot(pose[0] - p0[0], pose[1] - p0[1])
            want = math.hypot(cmd[0], cmd[1])
            turned = abs(wrap(pose[2] - p0[2]))
            if (want > 0.1 and moved < p.stuck_ratio * want) or (want <= 0.1 and abs(cmd[2]) > 0.2 and turned < p.stuck_ratio * abs(cmd[2])):
                self.slow_moves += 1
            else:
                self.slow_moves = 0
            self.prev = None
            if self.slow_moves >= 2:
                self.stuck += 1
                self.stats["stuck_events"] += 1
                self.slow_moves = 0
                self.log({"event": "stuck", "pose": pose, "count": self.stuck})
                if self.stuck >= p.stuck_limit:
                    self.done = True
                    self.stats["result"] = "stuck"
                    return NavResult("failed", reason="stuck")
        if dist < p.pos_tol and yaw_err < math.radians(p.yaw_tol_deg):
            self.done = True
            self.stats["result"] = "arrived"
            self.stats["final_error"] = {"pos_m": round(dist, 4), "yaw_deg": round(math.degrees(yaw_err), 2)}
            return NavResult("arrived", info=self.stats["final_error"])
        tilt = self.loc.tilt_deg()
        if tilt > p.tilt_stop_deg:
            return self._hold("tilt", {"tilt_deg": round(tilt, 2)})
        g, humans = self._dyn_grid(pose)
        if self.path is None or self._blocked_ahead(pose, g, fp):
            human_only = bool(humans) and self.path is not None and not self._blocked_ahead(pose, self._grid_nohuman, fp)
            here_dyn = self.motion_clearance(g, fp, pose, pose)
            if human_only and here_dyn >= min(fp.padding, self.path.min_clear) + 0.3 and self.human_wait < p.human_wait_s:
                # 只是行人挡着前面的路、自己不在行人路线上：新路线不比剩余路程远多少就换，远很多就先等行人过去
                # （不跟着行人来回改路线；等够 human_wait_s 再绕）
                cand = self._plan_path(pose, g)
                if cand is not None and cand.length <= 1.5 * self._remaining_length(pose) + 1.0:
                    self._adopt(cand, pose, "blocked_by_human")
                else:
                    self.human_wait += p.wait_steps * p.dt
                    self.wait_s = 0.0
                    self.stats["waits"] += 1
                    self.sim_s += p.wait_steps * p.dt
                    return NavResult("waiting", None, p.wait_steps, reason="yield_to_human",
                                     info={"detour_m": None if cand is None else round(cand.length, 2)})
            elif self.replans - 1 >= p.max_replans or not self._replan(pose, g, reason="blocked_ahead" if self.path else "no_path"):
                return self._hold("path_blocked")
        else:
            self.human_wait = 0.0
        d_human = min((math.hypot(h[0] - pose[0], h[1] - pose[1]) - h[2] for h in humans), default=math.inf)
        self.stats["min_human_dist_m"] = min(self.stats["min_human_dist_m"], d_human)
        # 跳步长度
        hop = p.hop_carry if carrying else p.hop_max
        if d_human < p.human_slow_m:
            hop = min(hop, 0.5)
        target, why = None, ""
        here = self.motion_clearance(g, fp, pose, pose)
        here_static = self.motion_clearance(self.grid, fp, pose, pose) if g is not self.grid else here
        if here < fp.padding and g is not self.grid and here_static >= fp.padding - 1e-6 and d_human < p.human_keep_m + 1.0:
            # 行人（或其预测路线）压到了机器人身上：先让开（往离障碍最远的方向挪），不在行人路线上原地等 / 转身
            best, best_c = None, here
            for ang in np.linspace(-math.pi, math.pi, 16, endpoint=False):
                for d in (0.3, 0.6):
                    tgt = (pose[0] + d * math.cos(pose[2] + ang), pose[1] + d * math.sin(pose[2] + ang), pose[2])
                    if self.motion_clearance(self.grid, fp, pose, tgt) < min(fp.padding, here_static) - 1e-6:
                        continue
                    c = self.motion_clearance(g, fp, tgt, tgt)
                    if c > best_c + 0.05:
                        best, best_c = tgt, c
            if best is not None:
                target, why = best, "yield"
        if target is None and self.stats["hops"] == 0 and here_static < min(fp.padding, self.path.min_clear, p.squeeze_clear_m):
            # 开局就压着静态障碍（地图格子比实际贴得更近）：先挪开再走，别贴着柜台滑
            u = self._undock(g, fp, pose, here_static, gx, gy)
            if u is not None:
                target, why = u, "undock"
        cands = [] if target is not None else [hop, 0.75 * hop, 0.5 * hop, 0.3 * hop, 0.15, p.hop_min]
        for h in cands:
            if h < p.hop_min - 1e-9:
                continue
            pt, at_end, seg_i = self._along(pose, min(h, dist + 1e-3), stop_at_turn=bool(self.path.headings))
            last = at_end or math.hypot(gx - pt[0], gy - pt[1]) < 1e-3
            trans = math.hypot(pt[0] - pose[0], pt[1] - pose[1])
            if last and gyaw is not None:
                yaw_t = gyaw
            elif p.heading == "keep" or trans < 0.15 or d_human < p.human_slow_m:
                # 行人附近不转身（段长短、可预测：预测时域要盖住整段），横移让行
                yaw_t = pose[2] if gyaw is None or not last else gyaw
            elif p.heading == "goal" and gyaw is not None:
                yaw_t = gyaw
            elif self.path.headings:
                yaw_t = self.path.headings[min(seg_i, len(self.path.headings) - 1)]
            else:
                yaw_t = math.atan2(pt[1] - pose[1], pt[0] - pose[0])
            # 余量和规划时一致：最后一段（进终点）按 dock_clear_m，其余按这条路的 min_clear
            on_last_seg = seg_i >= len(self.path.points) - 2
            min_clear = min(fp.padding, self.path.min_clear)
            if (last and (self.path.goal_snap_m > 0 or dist < 0.6)) or on_last_seg:
                min_clear = min(min_clear, p.dock_clear_m)
            # 起点已经贴着静态障碍（开局靠墙 / 刚从站位离开）：前 escape_m 只要求不更贴近（motion_clear 的 here）。
            # 只是被动态障碍（行人预测路线）压到时不放宽：让不开就原地等
            esc = here_static if here_static < min_clear else None
            # 车头朝向：首选规划给的（或上面的规则）；不行再试调头 180°（底盘前后几乎对称）、行进方向、保持当前朝向
            # 只在规划朝向走不通时才换：保持当前朝向（不转身）、调头 180°（底盘前后几乎对称）；不临时改成行进方向
            # （那样会和规划朝向来回切换、原地打转）
            yaw_opts = [yaw_t]
            if not last:
                for y2 in (pose[2], wrap(yaw_t + math.pi)):
                    if all(abs(wrap(y2 - y1)) > math.radians(2) for y1 in yaw_opts):
                        yaw_opts.append(y2)
            found = False
            for yaw_c in yaw_opts:
                tgt = (float(pt[0]), float(pt[1]), yaw_c)
                dyaw = abs(wrap(yaw_c - pose[2]))
                if dyaw > math.radians(p.turn_first_deg) and not last and d_human >= p.human_slow_m:
                    spin = (pose[0], pose[1], yaw_c)
                    # 和规划时同一条规则：原地本来就贴着（离障 < 余量）时，转身只要求不更贴近
                    # 规划朝向：转得开就转（下一步再走）；备选朝向：转完还要走得通才转（避免在两个朝向之间来回转）
                    if self.motion_clear(g, fp, pose, spin, min_clear, here if here < min_clear else esc) and \
                            (yaw_c == yaw_t or self.motion_clear(g, fp, spin, tgt, min_clear)):
                        target, why, found = spin, "turn_first", True
                        break
                    continue
                if self.motion_clear(g, fp, pose, tgt, min_clear, esc):
                    target, why, found = tgt, "last" if last else "hop", True
                    break
            if found:
                break
            tgt = (float(pt[0]), float(pt[1]), yaw_t)
            if last and abs(wrap(tgt[2] - pose[2])) > 1e-3:
                # 终点前：先原地转到终点朝向再平移进去；这里转不开，再看能不能平移到终点后在那里转
                spin = (pose[0], pose[1], tgt[2])
                if self.motion_clear(g, fp, pose, spin, min_clear, esc):
                    target, why = spin, "turn_then_approach"
                    break
                mid = (tgt[0], tgt[1], pose[2])
                if self.motion_clear(g, fp, pose, mid, min_clear, esc) and \
                        self.motion_clear(g, fp, mid, tgt, min(min_clear, p.dock_clear_m)):
                    target, why = mid, "approach"
                    break
            why = f"hop_blocked(c={self.motion_clearance(g, fp, pose, tgt):.3f})"
        if target is None and here_static < min(fp.padding, self.path.min_clear):
            u = self._undock(g, fp, pose, here_static, gx, gy)
            if u is not None:
                target, why = u, "undock"
        if target is None:
            if self.replans - 1 < p.max_replans and self._replan(pose, g, reason="no_valid_hop"):
                return self._hold("replanned")
            return self._hold("no_valid_hop", {"why": why})
        self.wait_s = 0.0
        delta = relative(pose, target)
        if math.hypot(delta[0], delta[1]) < 0.005 and abs(delta[2]) < math.radians(0.5):
            # 几乎原地不动的一段：连续出现说明局部选点卡住了，按卡住处理（重新规划，次数用完判 stuck）
            self.tiny_hops = getattr(self, "tiny_hops", 0) + 1
            if self.tiny_hops >= 3:
                self.tiny_hops = 0
                self.stuck += 1
                self.stats["stuck_events"] += 1
                self.log({"event": "stuck", "pose": pose, "count": self.stuck, "why": "tiny_hops"})
                if self.stuck >= p.stuck_limit:
                    self.done = True
                    self.stats["result"] = "stuck"
                    return NavResult("failed", reason="stuck")
                self._replan(pose, g, reason="tiny_hops")
        else:
            self.tiny_hops = 0
        trans = math.hypot(delta[0], delta[1])
        clr = self.motion_clearance(g, fp, pose, target) if why != "yield" else self.motion_clearance(self.grid, fp, pose, target)
        self.stats["min_clearance_m"] = min(self.stats["min_clearance_m"], clr)
        v = p.v_carry if carrying else p.v_max
        if clr < p.near_clear_m:
            v = max(p.v_min, min(v, p.v_min + (v - p.v_min) * max(clr, 0.0) / p.near_clear_m))
        if clr < p.tight_clear_m:
            v = p.v_min
        if d_human < p.human_slow_m:
            v = min(v, p.v_human)
        w = p.w_carry if carrying else p.w_max
        a = p.a_carry if carrying else p.a_max
        al = p.alpha_carry if carrying else p.alpha_max
        dur = max(trapezoid_time(trans, v, a), trapezoid_time(delta[2], w, al)) + p.settle_s
        # 段长上限：仿真一段最多 max_steps 步；附近有行人时不超过行人预测时域（整段都在预测范围内）
        max_dur = p.max_steps * p.dt
        if d_human < p.human_slow_m + 2.5:
            max_dur = min(max_dur, p.human_horizon_s)
        if dur > max_dur:
            # 只走这段的前一部分（直线插值的前缀，已经查过碰撞），二分找到时长合适的比例
            lo, hi = 0.0, 1.0
            for _ in range(20):
                f = 0.5 * (lo + hi)
                d2 = [f * delta[0], f * delta[1], f * delta[2]]
                t2 = max(trapezoid_time(math.hypot(d2[0], d2[1]), v, a), trapezoid_time(d2[2], w, al)) + p.settle_s
                lo, hi = (f, hi) if t2 <= max_dur else (lo, f)
            delta = (lo * delta[0], lo * delta[1], lo * delta[2])
            target = compose(pose, delta)
            trans = math.hypot(delta[0], delta[1])
            dur = max(trapezoid_time(trans, v, a), trapezoid_time(delta[2], w, al)) + p.settle_s
        steps = int(min(p.max_steps, max(15, math.ceil(dur / p.dt))))
        self.stats["hops"] += 1
        info = {"kind": why, "pose": [round(x, 3) for x in pose], "target": [round(x, 3) for x in target],
                "dist_to_goal": round(dist, 3), "clear_m": round(clr, 3), "v": round(v, 2), "carrying": carrying,
                "human_m": None if math.isinf(d_human) else round(d_human, 2)}
        self.log({"event": "hop", **info, "delta": [round(x, 4) for x in delta], "steps": steps})
        if p.pace_s > 0:
            self._fill_queue(pose, target, trans, abs(delta[2]), v, a, w, al,
                             extra_steps=int(math.ceil(p.tight_settle_s / p.dt)) if clr < p.tight_clear_m + 0.02 else 0)
            self.hop_start, self.hop_info = pose, info
            r = self._next_sub(pose, fp, first=True)
            if r is not None:
                return r
        self.loc.on_command(delta)
        self.prev = (pose, delta)
        self.sim_s += steps * p.dt
        self.stats["issued_s"] = round(self.sim_s, 2)
        return NavResult("moving", [float(x) for x in delta], steps, info=info)

    @staticmethod
    def _profile(t: float, T: float, d: float, v: float, a: float) -> float:
        """梯形（或三角形）速度曲线：总长 d、总时 T（= trapezoid_time），t 时刻走过的比例 0..1。"""
        if d < 1e-9 or T <= 0:
            return 1.0 if t >= T else (t / T if T > 0 else 1.0)
        t = min(max(t, 0.0), T)
        if d <= v * v / a:                       # 三角形
            th = T / 2
            vp = a * th
            s = 0.5 * a * t * t if t <= th else d - 0.5 * a * (T - t) ** 2
        else:
            ta = v / a
            if t <= ta:
                s = 0.5 * a * t * t
            elif t <= T - ta:
                s = 0.5 * a * ta * ta + v * (t - ta)
            else:
                s = d - 0.5 * a * (T - t) ** 2
        return min(max(s / d, 0.0), 1.0)

    def _fill_queue(self, pose, target, trans, turn, v, a, w, al, extra_steps: int = 0):
        p = self.p
        Tl, Ta = trapezoid_time(trans, v, a), trapezoid_time(turn, w, al)
        T = max(Tl, Ta, p.dt)
        n = max(1, int(math.ceil(T / p.pace_s)))
        dyaw = wrap(target[2] - pose[2])
        self.queue = []
        prev_k = 0
        for k in range(1, n + 1):
            t = T * k / n
            f = self._profile(t, Tl, trans, v, a) if Tl >= Ta else self._profile(t, Ta, turn, w, al)
            g = self._profile(t, Ta, turn, w, al) if Ta > 0 else 1.0
            fl = self._profile(t, Tl, trans, v, a) if Tl > 0 else 1.0
            x = pose[0] + fl * (target[0] - pose[0])
            y = pose[1] + fl * (target[1] - pose[1])
            yaw = wrap(pose[2] + g * dyaw)
            steps = int(round(t / p.dt)) - prev_k
            prev_k += steps
            if k == n:
                steps += int(math.ceil(p.settle_s / p.dt))
            self.queue.append(((x, y, yaw), max(steps, 3) + extra_steps))

    def _next_sub(self, pose: Pose, fp: Footprint, first: bool = False) -> Optional[NavResult]:
        """下发下一小段；动态障碍挡住了（行人走进来）就丢掉剩下的小段，回到正常决策（重新选跳步 / 让行 / 等）。"""
        tgt, steps = self.queue[0]
        if not first and self.obs is not None:
            g, humans = self._dyn_grid(pose)
            if g is not self.grid:
                need = min(fp.padding, self.path.min_clear if self.path else fp.padding)
                if self.motion_clearance(g, fp, pose, tgt) < need - 1e-6 and self.motion_clearance(g, fp, pose, pose) >= need:
                    self.log({"event": "sub_abort", "pose": pose, "left": len(self.queue)})
                    self.queue = []
                    self.prev = None
                    return None
        self.queue.pop(0)
        delta = relative(pose, tgt)
        self.loc.on_command(delta)
        if not self.queue:                       # 整段走完：卡住检测按整段算
            hs = self.hop_start or pose
            self.prev = (hs, relative(hs, tgt))
        else:
            self.prev = None
        self.sim_s += steps * self.p.dt
        self.stats["issued_s"] = round(self.sim_s, 2)
        return NavResult("moving", [float(x) for x in delta], steps,
                         info={**self.hop_info, "sub": True, "left": len(self.queue)})
