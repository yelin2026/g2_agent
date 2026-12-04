"""导航模块单元测试（navigation/）：栅格、外形、全局规划、局部避障 / 限速 / 卡住检测、定位源、地名表、USD 投影。

运动学仿真（navigation/kinesim.py）精确执行下发的 POSE_DELTA，用来测控制逻辑；Isaac Sim 里的整机测试见 tools/nav/。
"""
import json
import math

import numpy as np
import pytest

from navigation.footprint import Footprint
from navigation.grid import OccupancyGrid
from navigation.kinesim import KineObstacles, Walker, run_episode
from navigation.navigator import NavParams, Navigator, trapezoid_time
from navigation.places import Places
from navigation.planner import GlobalPlanner, segment_clear
from navigation.sources import OdometryLocalizer, TruthLocalizer, TruthObstacles, compose, relative, wrap
from navigation.usd_map import rasterize


def room(w=8.0, h=6.0, res=0.05):
    """四面墙的空房间（墙厚 0.1 m），左下角在 (0, 0)。"""
    g = OccupancyGrid.empty((0, 0, w, h), res)
    g.data[:2, :] = 1
    g.data[-2:, :] = 1
    g.data[:, :2] = 1
    g.data[:, -2:] = 1
    return g


def add_box(g, x0, y0, x1, y1):
    i0, j0 = g.world_to_cell(x0, y0)
    i1, j1 = g.world_to_cell(x1, y1)
    g.data[int(j0):int(j1) + 1, int(i0):int(i1) + 1] = 1
    g._dist = None
    return g


def store(aisle=1.1):
    """两排货架夹一条宽 aisle 米的过道（过道沿 x，y 在 3 ± aisle/2），过道两头是开阔区。"""
    g = room(10.0, 6.0)
    add_box(g, 3.0, 0.1, 7.0, 3.0 - aisle / 2)
    add_box(g, 3.0, 3.0 + aisle / 2, 7.0, 5.9)
    return g


# ---------------- 栅格 ----------------
def test_grid_roundtrip_and_distance(tmp_path):
    g = room()
    ix, iy = g.world_to_cell(1.03, 2.51)
    x, y = g.cell_to_world(ix, iy)
    assert abs(x - 1.025) < 1e-9 and abs(y - 2.525) < 1e-9
    # 房间中心离墙 ~2.9 m（短边 6 m、墙厚 0.1 m）
    assert 2.8 < float(g.clearance(4.0, 3.0)) < 3.0
    assert float(g.clearance(0.02, 0.02)) == 0.0
    assert g.occupied(-1, -1)                 # 栅格外当障碍
    g.save(tmp_path / "m")
    g2 = OccupancyGrid.load(tmp_path / "m")
    assert np.array_equal(g.data, g2.data) and g2.origin == g.origin and g2.resolution == g.resolution


def test_grid_with_obstacles_circle_and_box():
    g = room()
    h = g.with_obstacles([(4.0, 3.0, 0.3)], [(2.0, 2.0, 0.2, 0.5, math.pi / 2)])
    assert h.occupied(4.0, 3.0) and h.occupied(4.25, 3.0) and not h.occupied(4.4, 3.0)
    assert h.occupied(2.45, 2.0) and not h.occupied(2.0, 2.45)     # 盒子转了 90°
    assert not g.occupied(4.0, 3.0)                                # 原图不变


def test_from_ascii_orientation():
    g = OccupancyGrid.from_ascii(["#..", "..."], resolution=1.0)
    assert g.occupied(0.5, 1.5) and not g.occupied(0.5, 0.5)


# ---------------- 外形 ----------------
def test_footprint_grows_with_arm_and_load():
    base = Footprint()
    assert 0.36 < base.inscribed < 0.38 and 0.53 < base.radius < 0.56
    arm = Footprint(hands={"right": (0.75, -0.2)})
    assert arm.radius > base.radius + 0.25
    assert abs(arm.half_width - base.half_width) < 0.02         # 手往正前伸，不变宽
    load = Footprint(hands={"right": (0.75, -0.2)}, held=[(0.8, -0.2, 0.3, 0.3)])
    assert load.radius > arm.radius and load.carrying
    tucked = Footprint(hands={"left": (0.2, 0.1), "right": (0.2, -0.1)})
    assert abs(tucked.radius - base.radius) < 1e-6               # 手收在底盘里不算


def test_footprint_from_targets():
    tg = {"gripper_center": {"left": [0.3, 0.2, 1.0], "right": [0.6, -0.25, 0.9]},
          "gripper_contacts": {"right": ["orange"], "left": []}, "movable": ["orange"],
          "objects": {"orange": [0.62, -0.25, 0.9], "shelf": [2.0, 0, 0]},
          "objects_size": {"orange": [0.08, 0.08, 0.08], "shelf": [1, 1, 2]}}
    fp = Footprint.from_targets(tg)
    assert fp.carrying and len(fp.held) == 1 and "right" in fp.hands


# ---------------- 全局规划 ----------------
def test_planner_straight_and_detour():
    g = room()
    pl = GlobalPlanner(g)
    p = pl.plan((1.0, 3.0), (7.0, 3.0), 0.4)
    assert p is not None and abs(p.length - 6.0) < 0.05 and len(p.points) == 2
    add_box(g, 3.8, 1.0, 4.2, 5.9)                # 墙挡在中间，只能从下面绕
    p = pl.plan((1.0, 3.0), (7.0, 3.0), 0.4)
    assert p is not None and p.length > 7.0
    for a, b in zip(p.points[:-1], p.points[1:]):
        assert segment_clear(g, a, b, 0.4 - 1e-6)


def test_planner_no_path_and_snap():
    g = room()
    add_box(g, 3.8, 0.1, 4.2, 5.9)                # 完全隔断
    assert GlobalPlanner(g).plan((1.0, 3.0), (7.0, 3.0), 0.4) is None
    g = room()
    p = GlobalPlanner(g).plan((0.35, 3.0), (7.0, 3.0), 0.4)     # 起点贴墙（在膨胀区里）
    assert p is not None and p.start_snap_m > 0
    assert np.allclose(p.points[0], (0.35, 3.0))


def test_planner_prefers_aisle_center():
    g = store(aisle=1.6)
    p = GlobalPlanner(g).plan((1.0, 3.0), (9.0, 3.0), 0.4)
    assert p is not None
    mid = [pt for pt in p.points if 3.5 < pt[0] < 6.5]
    assert all(abs(pt[1] - 3.0) < 0.15 for pt in mid)


# ---------------- 局部控制 / 技能 ----------------
def test_navigate_open_room_arrives_with_heading():
    log = run_episode(room(), (1.0, 1.0, 0.0), (6.5, 4.5, math.pi / 2), Footprint())
    assert log.status == "arrived", log.reason
    x, y, t = log.poses[-1]
    assert math.hypot(x - 6.5, y - 4.5) < 0.05 and abs(wrap(t - math.pi / 2)) < math.radians(3)
    assert log.collisions == 0


def test_speed_and_accel_limits_respected():
    """每段拆成小段按梯形曲线下发：每个小段的平均速度不超过上限（步数取整留 10%），相邻小段速度变化不超过 a·Δt。"""
    p = NavParams()
    log = run_episode(room(), (1.0, 3.0, 0.0), (7.0, 3.0, 0.0), Footprint(), params=p)
    assert log.status == "arrived"
    assert log.max_speed <= p.v_max * 1.1
    vs = [(math.hypot(*h["delta"][:2]) / (h["steps"] * p.dt), h["steps"] * p.dt) for h in log.hops]
    for (v0, t0), (v1, t1) in zip(vs, vs[1:]):
        assert abs(v1 - v0) <= p.a_max * 0.5 * (t0 + t1) * 1.5 + 0.05


def test_unpaced_hops_respect_trapezoid_time():
    """不拆小段（pace_s = 0）时，整段的段长不短于梯形曲线时间。"""
    p = NavParams(pace_s=0.0)
    log = run_episode(room(), (1.0, 3.0, 0.0), (7.0, 3.0, 0.0), Footprint(), params=p)
    assert log.status == "arrived"
    for h in log.hops:
        d = math.hypot(*h["delta"][:2])
        assert h["steps"] * p.dt + 1e-6 >= trapezoid_time(d, p.v_max, p.a_max)


def test_narrow_aisle_with_arm_forward():
    """过道 1.1 m：底盘宽 0.64 m + 余量能过；右手往前伸 0.75 m 时要顺着过道走（朝向沿过道）。"""
    fp = Footprint(hands={"right": (0.75, -0.2)})
    log = run_episode(store(1.1), (1.0, 3.0, 0.0), (9.0, 3.0, 0.0), fp)
    assert log.status == "arrived", log.reason
    assert log.collisions == 0
    in_aisle = [p for p in log.poses if 3.2 < p[0] < 6.8]
    assert in_aisle and all(abs(wrap(p[2])) < math.radians(15) for p in in_aisle)


def test_aisle_too_narrow_fails_cleanly():
    log = run_episode(store(0.6), (1.0, 3.0, 0.0), (9.0, 3.0, 0.0), Footprint())
    assert log.status == "failed" and log.reason in ("no_path", "blocked")
    assert log.collisions == 0


def test_unknown_static_obstacle_replans():
    """地图里没有的纸箱堆头挡在路上：动态障碍源报出来以后绕过去。"""
    obs = KineObstacles(circles=[(4.0, 3.0, 0.4)])
    log = run_episode(room(), (1.0, 3.0, 0.0), (7.0, 3.0, 0.0), Footprint(), obstacles=obs)
    assert log.status == "arrived", log.reason
    assert log.collisions == 0 and log.min_clear > 0.0


@pytest.mark.parametrize("t0", [0.0, 6.0, 12.0, 18.0])
def test_human_crossing_keeps_distance(t0):
    """行人在过道出口单程横穿（不同出发时刻，有的正好在机器人出过道时经过）：不碰、保持距离，必要时等 / 让开。"""
    walker = Walker([(7.5, 0.3), (7.5, 5.7)], speed=0.5, r=0.2, t0=t0, loop=False)
    obs = KineObstacles(walkers=[walker])
    log = run_episode(store(1.4), (1.0, 3.0, 0.0), (9.0, 3.0, 0.0), Footprint(), obstacles=obs)
    assert log.status == "arrived", log.reason
    assert log.collisions == 0
    assert log.min_human >= 0.3                    # 运动学近似下的保守下限（段内行人移动）


def test_carrying_is_slower():
    fp = Footprint(hands={"right": (0.6, -0.2)}, held=[(0.62, -0.2, 0.1, 0.1)])
    a = run_episode(room(), (1.0, 3.0, 0.0), (7.0, 3.0, 0.0), Footprint())
    b = run_episode(room(), (1.0, 3.0, 0.0), (7.0, 3.0, 0.0), fp)
    assert a.status == b.status == "arrived"
    assert b.t > a.t * 1.3 and b.max_speed <= NavParams().v_carry * 1.1


def test_stuck_detection():
    """底盘被什么顶住（指令执行不了）：几段之后判 stuck，不会无限重试。"""
    log = run_episode(room(), (1.0, 3.0, 0.0), (7.0, 3.0, 0.0), Footprint(), execute=lambda pose, d: pose)
    assert log.status == "failed" and log.reason == "stuck"


def test_tilt_holds_then_continues():
    from navigation.kinesim import KinePose
    loc = KinePose((1.0, 3.0, 0.0))
    nav = Navigator(room(), loc, Footprint())
    nav.start((5.0, 3.0, 0.0))
    loc.tilt = 6.0
    r = nav.step()
    assert r.status == "waiting" and r.reason == "tilt" and r.delta is None
    loc.tilt = 0.5
    assert nav.step().status == "moving"


def test_goal_in_wall_fails():
    g = room()
    add_box(g, 5.0, 2.0, 6.0, 4.0)
    nav = Navigator(g, OdometryLocalizer((1.0, 3.0, 0.0)), Footprint())
    r = nav.start((5.5, 3.0, 0.0))
    assert r.status == "failed" and r.reason == "no_path"


def test_docking_close_to_counter():
    """操作站位：底盘前沿离柜台只有 5 cm（在膨胀区里），最后一段按贴近余量走进去。"""
    g = room()
    add_box(g, 6.0, 2.0, 7.9, 4.0)
    goal = (6.0 - 0.382 - 0.05, 3.0, 0.0)
    log = run_episode(g, (1.0, 3.0, 0.0), goal, Footprint())
    assert log.status == "arrived", log.reason
    assert log.collisions == 0


# ---------------- 定位源 / 地名 ----------------
def test_compose_relative_inverse():
    a = (1.0, 2.0, 0.7)
    t = (3.0, -1.0, -2.5)
    d = relative(a, t)
    b = compose(a, d)
    assert np.allclose(b[:2], t[:2]) and abs(wrap(b[2] - t[2])) < 1e-9


def test_truth_localizer_and_obstacles(tmp_path):
    c, s = math.cos(0.5), math.sin(0.5)
    tg = {"base": {"pos": [1.0, 2.0, 0.03], "rot": [[c, -s, 0], [s, c, 0], [0, 0, 1]]},
          "objects": {"box": [1.0, 0.0, 0.2], "orange": [0.5, 0, 0.9]}, "objects_size": {"box": [0.4, 0.4, 0.4]},
          "gripper_contacts": {"right": ["orange"]}}
    f = tmp_path / "targets.json"
    f.write_text(json.dumps(tg))
    loc = TruthLocalizer(str(f))
    x, y, yaw = loc.pose()
    assert (x, y) == (1.0, 2.0) and abs(yaw - 0.5) < 1e-9 and loc.tilt_deg() < 1e-6
    act = tmp_path / "actors.json"
    act.write_text(json.dumps({"actors": [{"id": "p1", "kind": "human", "pos": [3, 3], "radius": 0.2},
                                          {"id": "b1", "shape": "box", "pos": [5, 5], "half": [0.3, 0.2], "yaw": 0.1}]}))
    circles, boxes = TruthObstacles(loc, object_ids=["box", "orange"], actors_file=str(act)).obstacles()
    assert len(boxes) == 1
    assert any(len(cc) == 4 and cc[3] == "human" for cc in circles)
    box = [cc for cc in circles if len(cc) == 3][0]
    assert abs(box[0] - (1.0 + c)) < 1e-9 and abs(box[1] - (2.0 + s)) < 1e-9     # 车体系 (1, 0) → 世界系
    assert len(circles) == 2                                                     # 手里的橘子不算障碍


def test_odometry_localizer():
    o = OdometryLocalizer((0, 0, 0))
    o.on_command((1.0, 0.0, math.pi / 2))
    o.on_command((1.0, 0.0, 0.0))
    x, y, t = o.pose()
    assert abs(x - 1.0) < 1e-9 and abs(y - 1.0) < 1e-9 and abs(t - math.pi / 2) < 1e-9


def test_places_resolve(tmp_path):
    f = tmp_path / "p.json"
    f.write_text(json.dumps({"places": {"booth_table": {"pose": [1, 2, 90], "aliases": ["卡座桌"]},
                                         "door": {"pose": [0, 0, None]}}}))
    P = Places.load(f)
    name, pose = P.resolve("Booth Table")
    assert name == "booth_table" and abs(pose[2] - math.pi / 2) < 1e-9
    assert P.resolve("卡座桌")[0] == "booth_table" and P.resolve("door")[1][2] is None and P.resolve("x") is None


# ---------------- USD 投影 ----------------
def test_rasterize_band():
    """高度带内的竖墙占格子，地面（z=0）和吊顶（z=2.5）不占。"""
    wall = np.array([[[1, 0, 0], [1, 2, 0], [1, 2, 1.5]], [[1, 0, 0], [1, 2, 1.5], [1, 0, 1.5]]], float)
    floor = np.array([[[0, 0, 0], [3, 0, 0], [3, 3, 0]]], float)
    ceil = np.array([[[0, 0, 2.5], [3, 0, 2.5], [3, 3, 2.5]]], float)
    g = rasterize(np.concatenate([wall, floor, ceil]), 0.05, 1.9, 0.05, bounds=(0, 0, 3, 3))
    assert g.occupied(1.0, 1.0) and not g.occupied(2.0, 1.0) and not g.occupied(0.5, 2.5)


def test_usd_stage_projection():
    pxr = pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from navigation.usd_map import grid_from_stage
    st = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(st, "/World")
    c = UsdGeom.Cube.Define(st, "/World/shelf")
    c.CreateSizeAttr(1.0)
    UsdGeom.XformCommonAPI(c).SetTranslate(Gf.Vec3d(2, 1, 0.8))
    UsdGeom.XformCommonAPI(c).SetScale(Gf.Vec3f(2, 0.5, 1.6))
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    v = UsdGeom.Cube.Define(st, "/World/visual_only")             # 没有碰撞体：不算
    UsdGeom.XformCommonAPI(v).SetTranslate(Gf.Vec3d(5, 5, 0.5))
    r = UsdGeom.Cube.Define(st, "/genie/base_link")               # 机器人：不算
    UsdPhysics.CollisionAPI.Apply(r.GetPrim())
    g, names = grid_from_stage(st, 0.05, 1.9, 0.05, bounds=(0, 0, 6, 6))
    assert names == ["/World/shelf"]
    assert g.occupied(2.0, 1.0) and g.occupied(1.05, 0.8) and not g.occupied(0.9, 1.0) and not g.occupied(5, 5)


# ---------------- 2.5D：手举在柜台上方 ----------------
def test_layer_and_upper_parts():
    """柜台（0.0–0.9 m）挡底盘，但手里的东西在 0.95–1.05 m：伸到柜台上方不算碰；1.8 m 高的货架照样挡手。"""
    counter = np.array([[[2.0, 0, 0.0], [2.0, 6, 0.0], [2.0, 6, 0.9]], [[2.0, 0, 0.0], [2.0, 6, 0.9], [2.0, 0, 0.9]],
                        [[2.0, 0, 0.9], [3.0, 0, 0.9], [3.0, 6, 0.9]], [[2.0, 0, 0.9], [3.0, 6, 0.9], [2.0, 6, 0.9]]], float)
    g = rasterize(counter, 0.05, 1.9, 0.05, bounds=(0, 0, 4, 6))
    assert g.zbins is not None and g.layer(0.95, 1.1).data.sum() == 0 and g.layer(0.0, 1.0).data.sum() > 0
    fp = Footprint(hands={"right": (0.6, -0.1)}, held=[(0.62, -0.1, 0.08, 0.08)])
    fp.links = {"right": [(0.3, -0.2), (0.6, -0.1)]}
    fp.links_z = {"right": [1.05, 1.05]}
    fp.held_z = [(1.0, 1.1)]
    assert fp.upper_range() is not None and fp.upper_range()[0] > 0.9
    pose = (2.0 - 0.382 - 0.08, 3.0, 0.0)          # 底盘前沿离柜台 8 cm（栅格 5 cm），手伸到柜台上方 0.14 m
    assert Navigator.motion_clearance(g, fp, pose, pose) > 0.0
    fp2 = Footprint(hands={"right": (0.6, -0.1)}, held=[(0.62, -0.1, 0.08, 0.08)])     # 不知道高度：按全高算，碰
    assert Navigator.motion_clearance(g, fp2, pose, pose) == 0.0
    h = g.with_obstacles([(1.0, 1.0, 0.2)])         # 临时障碍按全高
    assert h.layer(1.5, 1.6).occupied(1.0, 1.0)


# ---------------- 2026-11-29 kosmo 水吧台过道 ----------------
def test_from_arm_held_center_and_size():
    """held 的第 5、6 个是高度中心和竖直尺寸（held_with_z 的格式），不是 (z0, z1)。"""
    class FK:
        def arm_points(self, arm, body):
            return {"right": np.array([[0.1, -0.2, 0.8], [0.3, -0.2, 0.8]])}
    fp = Footprint.from_arm(FK(), [], [], held=[(0.32, -0.2, 0.07, 0.07, 1.0, 0.08)])
    assert fp.held_z == [pytest.approx((0.96, 1.04))]
    assert fp.upper_range()[0] > 0.85


def test_squeeze_tier_applies_to_astar():
    """0.70 m 过道（底盘宽 0.636 m，每边 3 cm）：只有 0.8 cm 那一档能过；A* 膨胀半径也要按这一档放宽。"""
    g = room(10.0, 6.0, res=0.025)
    add_box(g, 3.0, 0.1, 7.0, 3.0 - 0.35)
    add_box(g, 3.0, 3.0 + 0.35, 7.0, 5.9)
    log = run_episode(g, (1.0, 3.0, 0.0), (9.0, 3.0, 0.0), Footprint(), params=NavParams(allow_squeeze=True))
    assert log.status == "arrived", log.reason
    assert log.collisions == 0
    log = run_episode(g, (1.0, 3.0, 0.0), (9.0, 3.0, 0.0), Footprint())
    assert log.status == "failed" and log.collisions == 0


def test_turn_spot_when_docked_at_counter():
    """贴着东边柜台（栅格上离 1.3 cm、朝柜台）的站位，南边是 0.75 m 宽的过道：朝柜台横移要 0.757 m 进不去，原地转不开；
    西边是开阔处 —— 先保持朝向挪到能转身的地方，转成顺着过道再走。"""
    g = room(6.0, 6.0, res=0.025)
    add_box(g, 2.4, 0.1, 5.9, 5.9)                  # 东边柜台
    add_box(g, 0.1, 0.1, 1.65 - 0.025, 3.0)         # 过道西墙：过道 x ∈ [1.65, 2.4]，宽 0.75 m
    start = (2.4 - 0.382 - 0.03, 3.6, 0.0)          # 2.5 cm 栅格上量出来离柜台 1.3 cm（同 K02 L2 现场）
    goal = (2.02, 0.8, -math.pi / 2)
    log = run_episode(g, start, goal, Footprint(), params=NavParams(allow_squeeze=True))
    assert log.status == "arrived", log.reason
    assert log.collisions == 0
    p = NavParams(allow_squeeze=True, turn_spot_m=0.0)
    assert run_episode(g, start, goal, Footprint(), params=p).status == "failed"
