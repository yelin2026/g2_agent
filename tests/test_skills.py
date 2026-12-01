"""A 轨技能库（skills/）离线测试：几何、参数解析、各技能的成功 / 失败路径。用一个很小的假仿真代替 Agent2Act + Isaac：
手臂按指令到位（门、物体约束时按约束走），夹爪合上时手指间有东西就停在半合，否则全合。"""
import math

import numpy as np
import pytest

from skills import geometry as Gm
from skills import library as L

UP = np.array([0.0, 0.0, 1.0])


# ---------------------------------------------------------------- 假相机 / 深度
def head_camera(w=640, h=400, f=300.0, pos=(0.0, 0.0, 1.2)):
    """光学系：z = base +x（向前），x = base -y（向右），y = base -z（向下）。"""
    T = np.eye(4)
    T[:3, :3] = np.column_stack([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    T[:3, 3] = pos
    intr = {"width": w, "height": h, "fx": f, "fy": f, "cx": w / 2, "cy": h / 2,
            "k1": 0, "k2": 0, "k3": 0, "k4": 0, "k5": 0, "k6": 0, "p1": 0, "p2": 0}
    return Gm.Camera(intr, T)


def render_plane_scene(cam, plane_x=0.8, y_range=(-0.3, 0.1), z_range=(0.9, 1.25), bg_x=3.0):
    """深度图：x = plane_x 处一块竖直矩形（门），其余是远处 x = bg_x 的墙。（无畸变，向量化）"""
    uu, vv = np.meshgrid(np.arange(cam.width), np.arange(cam.height))
    dirs = np.stack([(uu - cam.cx) / cam.fx, (vv - cam.cy) / cam.fy, np.ones_like(uu, float)], -1)   # 光学系，z = 1
    Rm, o = cam.T[:3, :3], cam.T[:3, 3]
    db = dirs @ Rm.T                                       # base 系方向（未归一，光学 z 分量 = 1）
    t_plane = (plane_x - o[0]) / db[..., 0]
    p = o + t_plane[..., None] * db
    hit = (y_range[0] <= p[..., 1]) & (p[..., 1] <= y_range[1]) & (z_range[0] <= p[..., 2]) & (p[..., 2] <= z_range[1])
    t_bg = (bg_x - o[0]) / db[..., 0]
    z_opt = np.where(hit, t_plane, t_bg)                   # dirs 的光学 z = 1，所以参数 t 就是光学深度
    return Gm.DepthImage(cam.width, cam.height, (z_opt * 1000).astype(np.float64))


# ---------------------------------------------------------------- 假仿真
class World:
    def __init__(self):
        self.tcp = {"left": np.array([0.3, 0.25, 1.0]), "right": np.array([0.3, -0.25, 1.0])}
        self.rot = {a: Gm.gripper_frame([1, 0, 0], [0, 1, 0]) for a in L.ARMS}
        self.grip_cmd = [0.0, 0.0]
        self.grip_meas = [0.0, 0.0]
        self.objects = {}            # 名字 → 位置（抓得住的东西）
        self.held = {a: None for a in L.ARMS}
        self.door = None             # {"H", "axis", "handle0", "angle", "grasped_by"}
        self.reach = 1.0
        self.base = [0.0, 0.0, 0.0]
        self.base_blocked = False
        self.cam = head_camera()
        self.depth = None

    def obs(self):
        return {"id": object()}


class FakeCtx:
    def __init__(self, world: World, cfg=None):
        self.w = world
        self.cfg = cfg or L.SkillConfig()

    # 动作块 = dict，测试里的 execute() 解释
    def compile(self, obs, wps):
        wp = wps[-1]                                         # 直线分段的最后一个路点 = 终点
        if "waist_yaw" in wp:
            return {"kind": "waist", "yaw": wp["waist_yaw"]}
        arm = "left" if "left_pose" in wp else "right"
        tcp, rot = Gm.tcp_from_end_pose(wp[f"{arm}_pose"], self.cfg.tcp_offset[arm])
        if np.linalg.norm(tcp - np.array([0, 0, 1.0])) > self.w.reach:
            raise L.SkillFailure("ik_unreachable", "no IK")
        return {"kind": "move", "arm": arm, "tcp": tcp, "rot": rot, "grips": list(wp["grippers"])}

    def max_chunk_s(self):
        return 8.0

    def grip_chunk(self, obs, grips, ramp, hold):
        return {"kind": "grip", "grips": list(grips)}

    def joint_chunk(self, obs, targets, dur):
        return {"kind": "joints", "arms": list(targets)}

    def base_chunk(self, obs, delta, dur):
        return {"kind": "base", "delta": delta}

    def issued_grippers(self, obs):
        return list(self.w.grip_cmd)

    def measured_grippers(self, obs):
        return list(self.w.grip_meas)

    def eef(self, obs, arm):
        return Gm.end_pose_for_tcp(self.w.tcp[arm], self.w.rot[arm], self.cfg.tcp_offset[arm])

    def camera(self, obs, name):
        return self.w.cam if name == "head" else None

    def depth(self, obs, name):
        return self.w.depth if name == "head" else None

    def waist_limits(self):
        return (-3.05, 3.05)

    def pose_world(self):
        return tuple(self.w.base)

    def resolve_goal(self, goal):
        x, y, yaw = goal
        return (x, y, yaw), "test"


def execute(w: World, ch):
    """把一块动作在假仿真里执行完。"""
    if ch["kind"] == "move":
        arm, tcp = ch["arm"], ch["tcp"]
        w.grip_cmd = ch["grips"]
        d = w.door
        if d is not None and d.get("grasped_by") == arm:
            H, a = d["H"], d["axis"]
            v = tcp - H
            v_perp = v - (v @ a) * a
            r = np.linalg.norm(d["handle0"] - H)
            proj = H + (v @ a) * a + v_perp / max(np.linalg.norm(v_perp), 1e-9) * r
            if np.linalg.norm(proj - tcp) > 0.06:       # 拉的方向不对：滑脱
                d["grasped_by"] = None
                w.grip_meas[L.ARMS.index(arm)] = -0.91
                w.tcp[arm] = tcp
            else:
                w.tcp[arm] = proj
                d["angle"] = math.degrees(abs(L._signed_angle(d["handle0"] - H, proj - H, a)))
        else:
            w.tcp[arm] = tcp
        w.rot[arm] = ch["rot"]
        if w.held[arm]:
            w.objects[w.held[arm]] = w.tcp[arm].copy()
    elif ch["kind"] == "grip":
        w.grip_cmd = ch["grips"]
        for i, a in enumerate(L.ARMS):
            g = ch["grips"][i]
            if g > -0.5:                                    # 张开
                w.grip_meas[i] = g
                if w.held[a]:
                    w.held[a] = None
                if w.door and w.door.get("grasped_by") == a:
                    w.door["grasped_by"] = None
                continue
            if w.held[a] or (w.door and w.door.get("grasped_by") == a):
                continue
            near = [n for n, p in w.objects.items() if np.linalg.norm(p - w.tcp[a]) < 0.03]
            if near:
                w.held[a] = near[0]
                w.grip_meas[i] = -0.6
            elif w.door is not None and np.linalg.norm(w.door["handle0"] - w.tcp[a]) < 0.02:
                w.door["grasped_by"] = a
                w.grip_meas[i] = -0.8
            else:
                w.grip_meas[i] = -0.91
    elif ch["kind"] == "base":
        if not w.base_blocked:
            x, y, yaw = w.base
            dx, dy, dyaw = ch["delta"]
            w.base = [x + dx * math.cos(yaw) - dy * math.sin(yaw), y + dx * math.sin(yaw) + dy * math.cos(yaw),
                      yaw + dyaw]


def run_job(ctx, w, name, args, max_chunks=200):
    obs = w.obs()
    resolved = L.resolve(ctx, obs, name, args)
    job = L.SkillJob(name, ctx, resolved, args)
    n = 0
    while True:
        ch = job.next_chunk(w.obs())
        if ch is None:
            return job
        execute(w, ch)
        n += 1
        assert n < max_chunks


# ================================================================= 几何
def test_quat_roundtrip():
    for axis, ang in (([0, 0, 1], 0.3), ([1, 1, 0], 2.0), ([0, 1, 0], math.pi * 0.999)):
        R = Gm.axis_angle(axis, ang)
        assert np.allclose(Gm.quat_to_mat(Gm.mat_to_quat(R)), R, atol=1e-9)


def test_backproject_project_roundtrip():
    cam = head_camera()
    p = np.array([0.9, -0.2, 1.0])
    u, v, z = cam.project(p)
    assert np.allclose(cam.backproject(u, v, z), p, atol=1e-9)


def test_slerp_endpoints_and_midpoint():
    r0 = Gm.gripper_frame([1, 0, 0], [0, 1, 0])
    r1 = Gm.gripper_frame([0, 0, -1], [0, 1, 0])
    assert np.allclose(L.slerp(r0, r1, 0.0), r0) and np.allclose(L.slerp(r0, r1, 1.0), r1)
    mid = L.slerp(r0, r1, 0.5)
    assert Gm.rotation_angle(r0, mid) == pytest.approx(Gm.rotation_angle(r0, r1) / 2, abs=1e-6)


def test_move_is_split_into_straight_segments():
    w = World()
    ctx = FakeCtx(w)
    seen = []
    orig = ctx.compile
    ctx.compile = lambda obs, wps: (seen.append(wps), orig(obs, wps[-1:]))[1]
    target = w.tcp["left"] + np.array([0.3, 0.0, -0.1])
    L.compile_move(ctx, w.obs(), "left", target, w.rot["left"])
    wps = seen[-1]
    assert len(wps) == 7                                   # 0.316 m / 5 cm
    pts = [Gm.tcp_from_end_pose(wp["left_pose"], ctx.cfg.tcp_offset["left"])[0] for wp in wps]
    for k, p in enumerate(pts, 1):                         # 都在起点到终点的直线上
        assert np.allclose(p, w.tcp["left"] + k / 7 * np.array([0.3, 0.0, -0.1]), atol=1e-9)


def test_attached_size():
    assert Gm.attached_size(1280, 1056, 640) == (640, 528)
    assert Gm.attached_size(640, 400, 640) == (640, 400)


def test_end_pose_tcp_roundtrip():
    R = L.grasp_rotation([0, 0, -1], [0.5, -0.1, 0.9])
    pose = Gm.end_pose_for_tcp([0.5, -0.1, 0.9], R, [0, 0, 0.13745])
    assert pose[2] == pytest.approx(0.9 + 0.13745)            # 从上往下抓：末端在夹爪中心上方
    tcp, R2 = Gm.tcp_from_end_pose(pose, [0, 0, 0.13745])
    assert np.allclose(tcp, [0.5, -0.1, 0.9]) and np.allclose(R, R2)


def test_resolve_pixel_uses_depth_and_scales_attached_image():
    w = World()
    w.cam = head_camera(w=1280, h=800, f=600.0)
    w.depth = render_plane_scene(w.cam, plane_x=0.8)
    ctx = FakeCtx(w)
    target = np.array([0.8, -0.1, 1.0])
    u, v, _ = w.cam.project(target)
    r = L.resolve_point(ctx, w.obs(), {"camera": "head", "pixel": [u / 2, v / 2]})   # 模型看到的是 640×400
    assert np.allclose(r["p"], target, atol=0.004)


def test_resolve_errors():
    w = World()
    ctx = FakeCtx(w)
    with pytest.raises(L.SkillFailure) as e:
        L.resolve_point(ctx, w.obs(), {"camera": "head", "pixel": [10, 10]})     # 没有深度
    assert e.value.reason == "no_depth"
    w.depth = render_plane_scene(w.cam)
    with pytest.raises(L.SkillFailure) as e:
        L.resolve_point(ctx, w.obs(), {"camera": "head", "pixel": [5000, 10]})
    assert e.value.reason == "invalid_args"
    with pytest.raises(L.SkillFailure) as e:
        L.resolve(ctx, w.obs(), "grasp", {"point": {"base": [0.5, 0, 1]}, "speed": 3})
    assert e.value.reason == "invalid_args"


# ================================================================= grasp / place / release / retract
def test_grasp_success_and_place():
    w = World()
    w.objects["orange"] = np.array([0.55, -0.1, 0.9])
    ctx = FakeCtx(w)
    job = run_job(ctx, w, "grasp", {"arm": "right", "point": {"base": [0.55, -0.1, 0.9]}, "approach": "top"})
    assert job.result["result"] == "executed", job.result
    assert w.held["right"] == "orange"
    assert w.objects["orange"][2] == pytest.approx(1.0, abs=1e-6)            # 抬了 10 cm
    job = run_job(ctx, w, "place", {"point": {"base": [0.6, 0.1, 0.72]}, "release_height_m": 0.05})
    assert job.result["result"] == "executed", job.result
    assert w.held["right"] is None
    assert np.allclose(w.objects["orange"], [0.6, 0.1, 0.77], atol=1e-6)


def test_grasp_closed_empty_when_point_is_off():
    w = World()
    w.objects["orange"] = np.array([0.55, -0.1, 0.9])
    ctx = FakeCtx(w)
    job = run_job(ctx, w, "grasp", {"arm": "right", "point": {"base": [0.55, -0.2, 0.9]}})
    assert job.result["result"] == "failed" and job.result["reason"] == "closed_empty"


def test_grasp_ik_unreachable():
    w = World()
    ctx = FakeCtx(w)
    job = run_job(ctx, w, "grasp", {"arm": "right", "point": {"base": [1.6, -0.1, 0.9]}})
    assert job.result["reason"] == "ik_unreachable"


def test_place_requires_holding():
    w = World()
    ctx = FakeCtx(w)
    job = run_job(ctx, w, "place", {"arm": "right", "point": {"base": [0.6, 0, 0.7]}})
    assert job.result["reason"] == "not_holding"


def test_retract_carries_held_object_above_base():
    w = World()
    w.objects["orange"] = np.array([0.55, -0.1, 0.9])
    ctx = FakeCtx(w)
    run_job(ctx, w, "grasp", {"arm": "right", "point": {"base": [0.55, -0.1, 0.9]}})
    job = run_job(ctx, w, "retract", {"arm": "both"})
    assert job.result["result"] == "executed" and job.result["carry"] == ["right"]
    assert np.allclose(w.tcp["right"], ctx.cfg.carry_tcp["right"])


def test_look_at_range():
    w = World()
    ctx = FakeCtx(w)
    job = run_job(ctx, w, "look_at", {"yaw_deg": 30})
    assert job.result["result"] == "executed"
    with pytest.raises(L.SkillFailure) as e:
        L.resolve(ctx, w.obs(), "look_at", {"yaw_deg": 200})
    assert e.value.reason == "out_of_range"


# ================================================================= open_articulated
def door_world(hinge_y=0.1, handle_y=-0.25, plane_x=0.8, z=1.05, with_depth=True):
    w = World()
    H = np.array([plane_x, hinge_y, z])
    handle = np.array([plane_x, handle_y, z])
    w.door = {"H": H, "axis": UP.copy(), "handle0": handle, "angle": 0.0, "grasped_by": None}
    if with_depth:
        w.depth = render_plane_scene(w.cam, plane_x=plane_x, y_range=(handle_y - 0.05, hinge_y), z_range=(0.85, 1.25))
    return w


def test_door_geometry_from_depth():
    w = door_world()
    ctx = FakeCtx(w)
    u, v, _ = w.cam.project(w.door["handle0"])
    pt = L.resolve_point(ctx, w.obs(), {"camera": "head", "pixel": [u, v]})
    geo = L.door_geometry(ctx, w.obs(), pt, "left")
    assert geo["normal_source"] == "depth_vertical_fit"
    assert np.allclose(geo["n"], [-1, 0, 0], atol=0.02)
    assert np.allclose(geo["d"], [0, 1, 0], atol=0.02)                  # 铰链在左（+y）
    assert geo["radius_source"] == "depth_edge"
    assert geo["r"] == pytest.approx(0.33, abs=0.03)                      # 真值 0.35，门边往里 2 cm


def test_open_door_left_converges_to_target():
    w = door_world()
    ctx = FakeCtx(w)
    u, v, _ = w.cam.project(w.door["handle0"])
    job = run_job(ctx, w, "open_articulated", {"arm": "left", "handle": {"camera": "head", "pixel": [u, v]},
                                               "direction": "left", "target_deg": 80})
    assert job.result["result"] == "executed", job.result
    assert 70 <= w.door["angle"] <= 92
    assert "door_angle" not in str(job.result)                           # 技能不报门的角度


def test_open_door_wrong_prior_radius_corrected_by_feedback():
    w = door_world()
    w.door["H"] = np.array([0.8, 0.3, 1.05])                               # 真半径 0.55
    # 门面一直延伸到 y = 0.9（看不到门边）：半径只能用先验 0.35，靠拉动反馈修正
    w.depth = render_plane_scene(w.cam, plane_x=0.8, y_range=(-0.3, 0.9), z_range=(0.85, 1.25))
    ctx = FakeCtx(w)
    job = run_job(ctx, w, "open_articulated", {"arm": "left", "handle": {"base": [0.8, -0.25, 1.05]},
                                               "direction": "left", "target_deg": 70})
    assert job.resolved["door"]["radius_source"] == "prior"
    assert job.result["result"] == "executed", job.result
    assert w.door["angle"] >= 60
    assert job.result["radius_estimate_m"] == pytest.approx(0.35)           # 报的是开局估计；修正过程在 trace 里


def test_open_door_without_depth_falls_back():
    w = door_world(with_depth=False)
    ctx = FakeCtx(w)
    r = L.resolve(ctx, w.obs(), "open_articulated", {"handle": {"base": [0.8, -0.25, 1.05]}, "direction": "left"})
    assert r["door"]["normal_source"] == "fallback_facing_robot" and r["door"]["radius_source"] == "prior"


def test_open_door_wrong_direction_fails():
    w = door_world()
    ctx = FakeCtx(w)
    u, v, _ = w.cam.project(w.door["handle0"])
    job = run_job(ctx, w, "open_articulated", {"arm": "left", "handle": {"camera": "head", "pixel": [u, v]},
                                               "direction": "right", "target_deg": 80})
    assert job.result["result"] == "failed"
    assert job.result["reason"] in ("slipped", "blocked", "no_progress")
    assert w.door["angle"] < 45


def test_open_door_missed_handle():
    w = door_world()
    ctx = FakeCtx(w)
    job = run_job(ctx, w, "open_articulated", {"arm": "left", "handle": {"base": [0.8, -0.15, 1.05]}, "direction": "left"})
    assert job.result["reason"] == "closed_empty"


# ================================================================= push_cart
def test_push_cart_success_and_blocked():
    w = World()
    w.grip_meas = [-0.6, -0.6]
    ctx = FakeCtx(w)
    job = run_job(ctx, w, "push_cart", {"goal": (1.0, 0.5, 0.0)})
    assert job.result["result"] == "executed", job.result
    assert math.hypot(w.base[0] - 1.0, w.base[1] - 0.5) < ctx.cfg.cart_tol_m
    w2 = World()
    w2.grip_meas = [-0.6, -0.6]
    w2.base_blocked = True
    job = run_job(FakeCtx(w2), w2, "push_cart", {"goal": (1.0, 0.0, 0.0)})
    assert job.result["reason"] == "blocked"
    w3 = World()
    job = run_job(FakeCtx(w3), w3, "push_cart", {"goal": (1.0, 0.0, 0.0)})
    assert job.result["reason"] == "not_holding"


def test_public_strips_arrays_and_private():
    w = World()
    w.depth = render_plane_scene(w.cam)
    ctx = FakeCtx(w)
    u, v, _ = w.cam.project([0.8, 0.0, 1.0])
    r = L.resolve(ctx, w.obs(), "grasp", {"point": {"camera": "head", "pixel": [u, v]}, "approach": "front"})
    pub = L.public(r)
    import json
    json.dumps(pub)
    assert "_cam" not in json.dumps(pub)


# ================================================================= 规划器（照参考解 orange_ik.py）
from skills.planner import ArmPlanner, PlanError  # noqa: E402

LIM = [(-3.0, 3.0)] * 14


def fake_ik(pose, q, side):
    """假逆解：关节 0–2 = 末端位置，关节 3 保留初值的符号（决定肘部朝内 / 朝外，模拟多分支），够不着的地方不收敛。"""
    p = np.asarray(pose[:3])
    if np.linalg.norm(p - [0, 0, 1.0]) > 0.9:
        raise RuntimeError("no IK")
    s = slice(0, 7) if side == "left" else slice(7, 14)
    out = list(q)
    arm = list(q[s])
    arm[0:3] = list(p)
    arm[3] = 1.0 if arm[3] >= 0 else -1.0
    out[s] = arm
    return out


def fake_elbow(q, side):
    s = slice(0, 7) if side == "left" else slice(7, 14)
    out = 0.25 if q[s][3] > 0 else 0.05           # 关节 3 为正 = 肘部朝外
    return out if side == "left" else -out


def test_planner_branches_reject_elbow_in_and_reach_target():
    pl = ArmPlanner(fake_ik, fake_elbow, LIM, {"left": [0, 0, 0.137], "right": [0, 0, 0.137]})
    rot = Gm.gripper_frame([0, 0, -1], [0, 1, 0])
    G = np.array([0.5, -0.1, 0.9])
    home = [0.0] * 14
    home[7 + 3] = -1.0                             # 当前右肘朝内：从当前姿态直接解会落到坏分支
    with pytest.raises(PlanError):
        pl.solve(G, rot, home, "right")
    paths = pl.branches(G, rot, [G + [0, 0, 0.12]], home, "right", n=30)
    assert paths, "要能用随机初值找到肘部朝外的分支"
    p = paths[0]
    assert all(fake_elbow(q, "right") <= -0.17 for q in p)
    # 第一个点是预抓取（末端在 G 上方 12 cm），最后一个是抓取点
    assert p[0][7 + 2] == pytest.approx(0.9 + 0.12 + 0.137, abs=1e-9) and p[-1][7 + 2] == pytest.approx(0.9 + 0.137, abs=1e-9)
    with pytest.raises(PlanError):
        pl.interp(home, p[0], "right")             # 关节插值途中经过肘部朝内的区域 → 拒绝（这里起点就在坏分支）


class PlannedCtx(FakeCtx):
    """带规划器的假 ctx：关节 0–2 = 末端位置（同 fake_ik），按关节点列执行。"""

    def __init__(self, w):
        super().__init__(w)
        self.q = [0.0] * 14
        for side, s in (("left", slice(0, 7)), ("right", slice(7, 14))):
            pe = Gm.end_pose_for_tcp(w.tcp[side], w.rot[side], self.cfg.tcp_offset[side])
            self.q[s.start:s.start + 3] = pe[:3]
            self.q[s.start + 3] = 1.0

    def planner(self, obs, arm):
        return ArmPlanner(fake_ik, fake_elbow, LIM, self.cfg.tcp_offset)

    def q14(self, obs):
        return list(self.q)

    def rows_chunks(self, obs, arm, rows, sec, grip=None):
        return [{"kind": "rows", "arm": arm, "rows": rows, "grip": grip}]


def execute_planned(w, ctx, ch):
    if ch["kind"] != "rows":
        return execute(w, ch)
    arm = ch["arm"]
    s = slice(0, 7) if arm == "left" else slice(7, 14)
    last = ch["rows"][-1]
    ctx.q = list(last)
    # 关节 0–2 = 末端位置；姿态由技能定（规划的姿态写在 rows 之外），这里用技能最后一次的目标姿态近似：不变
    end = np.asarray(last[s][0:3])
    w.tcp[arm] = end + w.rot[arm] @ np.asarray(ctx.cfg.tcp_offset[arm])
    if ch["grip"] is not None:
        w.grip_cmd[L.ARMS.index(arm)] = ch["grip"]
    if w.held[arm]:
        w.objects[w.held[arm]] = w.tcp[arm].copy()


def test_planned_grasp_uses_joint_trajectory():
    w = World()
    w.objects["orange"] = np.array([0.55, -0.1, 0.9])
    ctx = PlannedCtx(w)
    R = L.resolve(ctx, w.obs(), "grasp", {"arm": "right", "point": {"base": [0.55, -0.1, 0.9]}, "approach": "top"})
    w.rot["right"] = R["rot"]                      # 假仿真不算姿态：直接设成抓取姿态
    job = L.SkillJob("grasp", ctx, R, {})
    kinds = []
    while True:
        ch = job.next_chunk(w.obs())
        if ch is None:
            break
        kinds.append(ch["kind"])
        execute_planned(w, ctx, ch)
    assert job.result["result"] == "executed", job.result
    assert kinds[:2] == ["rows", "rows"] and "grip" in kinds
    assert w.held["right"] == "orange"


def test_interp_rejects_hand_dipping_and_entry_lifts_first():
    # 假 FK：夹爪高度 = 关节 2 减去关节 4 的“下探”量（关节 4 在 0.5 附近时手最低）
    def tcp_z(q, side):
        s = slice(7, 14)
        return q[s][2] - 0.3 * math.exp(-((q[s][4] - 0.5) ** 2) / 0.02)
    pl = ArmPlanner(fake_ik, fake_elbow, LIM, {"left": [0, 0, 0.137], "right": [0, 0, 0.137]}, tcp_z=tcp_z)
    a = [0.0] * 14
    b = [0.0] * 14
    a[7:14] = [0.4, -0.2, 1.0, 1.0, 0.0, 0, 0]
    b[7:14] = [0.5, -0.1, 1.0, 1.0, 1.0, 0, 0]
    with pytest.raises(PlanError):
        pl.interp(a, b, "right")                    # 关节 4 从 0 到 1 经过 0.5：手下探 30 cm
    b[7 + 4] = 0.2
    assert pl.interp(a, b, "right")                 # 不经过下探区：可以


def test_vertical_fit_ignores_glass_and_angled_door():
    """斜着的门（法向偏 25°），门中间是“玻璃”（深度透到后面 20 cm）：俯视直线拟合仍给出正确法向。"""
    cam = head_camera()
    yaw = math.radians(25)
    n_true = np.array([-math.cos(yaw), -math.sin(yaw), 0.0])
    P0 = np.array([0.8, -0.1, 1.05])
    uu, vv = np.meshgrid(np.arange(cam.width), np.arange(cam.height))
    dirs = np.stack([(uu - cam.cx) / cam.fx, (vv - cam.cy) / cam.fy, np.ones_like(uu, float)], -1)
    db = dirs @ cam.T[:3, :3].T
    o = cam.T[:3, 3]
    t = ((P0 - o) @ n_true) / (db @ n_true)
    p = o + t[..., None] * db
    glass = (np.abs(p[..., 2] - 1.05) < 0.08) & (((p - P0) @ np.array([-n_true[1], n_true[0], 0])) > 0.05)
    t = np.where(glass, t + 0.2, t)
    depth = Gm.DepthImage(cam.width, cam.height, (t * 1000).astype(np.float64))
    u, v, _ = cam.project(P0)
    n, _ = Gm.vertical_surface_normal(cam, depth, u, v)
    assert float(n @ n_true) > math.cos(math.radians(3))
