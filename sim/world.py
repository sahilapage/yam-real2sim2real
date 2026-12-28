"""Randomised bottle-packing scenes on the calibrated station."""

import json, sys, tempfile, shutil
from dataclasses import replace
from math import sin, cos, radians, hypot, atan2
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CAL = json.loads((HERE / "station_cal.json").read_text())  # fitted from real photos and grasps, see real2sim/
SHIFT = (0.0384111, -0.0185427)
YAW0 = -0.0286023


def draw(seed, nominal=False, wide=False):  # wide: box and bottles over the area seen in the saved real scenes
    r = np.random.default_rng(seed)
    j = (lambda a: 0.0) if nominal else (lambda a: float(r.uniform(-a, a)))
    u = (lambda a, b, n: n) if nominal else (lambda a, b, n: float(r.uniform(a, b)))
    p = dict(
        seed=seed,
        box_h=u(0.106, 0.122, 0.115),
        box_l=0.2565 + j(0.005),
        box_w=0.175 + j(0.005),
        base_dy=[j(0.010), j(0.010)],
        base_dx=[j(0.010), j(0.010)],
        base_yaw=[j(radians(1)), j(radians(1))],
    )

    def world(x, y):
        return SHIFT[0] + x * cos(YAW0) - y * sin(YAW0), SHIFT[1] + x * sin(YAW0) + y * cos(YAW0)

    x, y = world(0.015, 0)
    B, W = (0.05, 0.06) if wide else (0.025, 0.04)
    if wide:
        x, y = x + 0.015, y + 0.015
    p["box"] = [x + j(B), y + j(B), YAW0 + j(radians(10))]
    for side, a, b, h in (("left", -0.0092, 0.1873, 0.192), ("right", -0.0207, -0.1799, 0.195)):
        bx, by = world(a, b)
        for _ in range(1000):
            px, py = bx + j(W) + (0.015 if wide else 0), by + j(W)
            dx, dy = px - p["box"][0], py - p["box"][1]
            c, s = cos(p["box"][2]), sin(p["box"][2])
            if hypot(max(abs(dx * c + dy * s) - 0.131, 0), max(abs(dy * c - dx * s) - 0.091, 0)) >= 0.056:
                break
        else:
            raise RuntimeError("no layout")
        p[side] = dict(
            xy=[px, py],
            yaw=YAW0 + j(radians(180)),
            h=h + j(0.004),
            cap=0.036 + j(0.0015),
            collar=0.043 + j(0.002),
            notch=0.038 + j(0.002),
            body=0.064 + j(0.003),
            mass=u(0.018, 0.045, 0.028),
            mu=u(0.3, 0.8, 0.5),
        )
    if not nominal:
        p["base_dz"] = (
            np.random.default_rng([78, seed]).uniform(-0.008, 0.008, 2).tolist()
        )  # what the calibration still cannot explain
    return p


# height mm, then (z mm, radius mm, colour) read from overhead photos; grip = where people held them
TALL = dict(
    red=dict(
        h=292,
        grip=266,
        collar=0.0345,
        notch=0.028,
        body=0.074,
        L=[
            (0, 33, "wine"),
            (4, 36, "wine"),
            (12, 37, "wine"),
            (150, 37, "wine"),
            (166, 35, "wine"),
            (178, 30, "wine"),
            (187, 22, "wine"),
            (195, 15, "wine"),
            (202, 14, "wine"),
            (238, 14, "wine"),
            (240, 17, "cherry"),
            (286, 17, "cherry"),
            (292, 14, "cherry"),
        ],
    ),
    orange=dict(
        h=257,
        grip=239,
        collar=0.0448,
        notch=0.036,
        body=0.077,
        L=[
            (0, 30, "juice"),
            (5, 35, "juice"),
            (20, 38, "juice"),
            (55, 38, "juice"),
            (75, 33, "juice"),
            (92, 28.5, "juice"),
            (105, 28.5, "juice"),
            (122, 34, "juice"),
            (140, 38.5, "juice"),
            (172, 38.5, "juice"),
            (190, 34, "juice"),
            (205, 25, "juice"),
            (212, 19, "juice"),
            (219, 19, "juice"),
            (221, 22.4, "milk"),
            (255, 22.4, "milk"),
            (256.9, 20, "tan"),
            (257, 13, "milk"),
        ],
    ),
)


def tall(p, seed):
    """Swap in the tall red and orange bottles the real station uses, over the area where they really stood."""
    g = np.random.default_rng([83, seed])
    k = g.random()
    kinds = ["green", "green"] if k < 0.22 else ["red", "orange"] if g.random() < 0.5 else ["orange", "red"]
    if 0.22 <= k < 0.30:
        kinds[int(g.integers(2))] = "green"
    for side, sg, kind in (("left", 1, kinds[0]), ("right", -1, kinds[1])):
        b = p[side]
        b["kind"] = kind
        for _ in range(2000):
            x, y = g.uniform(-0.005, 0.195), sg * g.uniform(0.085, 0.345)
            dx, dy = x - p["box"][0], y - p["box"][1]
            c, s = cos(p["box"][2]), sin(p["box"][2])
            if hypot(max(abs(dx * c + dy * s) - 0.131, 0), max(abs(dy * c - dx * s) - 0.091, 0)) >= 0.062:
                break
        else:
            raise RuntimeError("no layout")
        b["xy"] = [float(x), float(y)]
        if kind != "green":
            T = TALL[kind]
            z = float(g.uniform(0.975, 1.025))
            b.update(
                h=T["h"] / 1000 * z,
                neck=(T["grip"] + float(g.uniform(-6, 6))) / 1000 * z,
                collar=T["collar"] + float(g.uniform(-0.0015, 0.0015)),
                notch=T["notch"],
                cap=T["collar"],
                body=T["body"],
                mass=float(g.uniform(0.03, 0.15)),
                wide=float(g.uniform(0.96, 1.04)),
            )
    return p


def bottle(folder, name, b):
    import bottle_assets as A

    if b.get("kind", "green") != "green":
        T = TALL[b["kind"]]
        k = 192 / T["h"]
        q = b["collar"] / T["collar"]
        L = [(z * k, r * (q if z > T["h"] * 0.8 else b["wide"]), 2, m) for z, r, m in T["L"]]
        f = folder / f"{name}.obj"
        A.mesh(f, L, b["h"], True)
        parts = []
        for i in range(len(L) - 1):
            if T["L"][i + 1][0] - T["L"][i][0] < 1.01:
                continue
            c = folder / f"{name}_c{i}.obj"
            A.mesh(c, L[i : i + 2], b["h"], False)
            parts.append(str(c))
        return str(f), tuple(parts)
    c, k, n, w = (1000 * b[q] / 2 for q in ("cap", "collar", "notch", "body"))
    m = "amber" if name.startswith("left") else "sage"
    L = [
        (0, w - 3, 3, "foot"),
        (6, w, 3.2, "pet"),
        (12, w, 3.2, "cream"),
        (72, w - 1, 3.2, m),
        (91, w, 3.2, "pet"),
        (125, w, 3.1, "pet"),
        (137, w - 3, 2.8, "pet"),
        (146, w - 8, 2.4, "pet"),
        (153, (w + n) / 2 - 3, 2.1, "pet"),
        (157, n, 2, "pet"),
        (161, n, 2, "pet"),
        (164, k, 2, "pet"),
        (173, k, 2, "pet"),
        (175, c - 1, 2, "pet"),
        (176, c, 2, "green"),
        (190, c, 2, "green"),
        (192, c - 1.5, 2, "green"),
    ]
    f = folder / f"{name}.obj"
    A.mesh(f, L, b["h"], True)
    parts = []
    for i in range(len(L) - 1):
        if L[i + 1][0] - L[i][0] < 1.01:
            continue
        q = folder / f"{name}_c{i}.obj"
        A.mesh(q, L[i : i + 2], b["h"], False)
        parts.append(str(q))
    return str(f), tuple(parts)


def base(p, i, s):
    """Arm base in the station frame: old fit, then the correction from many real pictures with known joint angles (z, tilt and turn too)."""
    from scipy.spatial.transform import Rotation as R

    K = s[0].upper()
    k = K + "base_"
    a = CAL[k + "yaw"] + p.get("base_yaw", [0, 0])[i]
    q = (R.from_rotvec([CAL.get(f"{K}fix_r{c}", 0.0) for c in "xyz"]) * R.from_euler("z", a)).as_quat()
    return (
        -0.3475 + CAL[k + "x"] + p["base_dx"][i] + CAL.get(K + "fix_x", 0.0),
        (1 if s == "left" else -1) * 0.305 + CAL[k + "y"] + p["base_dy"][i] + CAL.get(K + "fix_y", 0.0),
        CAL.get(K + "fix_z", 0.0) + p.get("base_dz", [0, 0])[i],
        *map(float, q),
    )


def layout(seed):
    if 900000 <= seed < 900100:
        return json.loads((HERE / "layouts/locked_test.json").read_text())["layouts"][seed - 900000]
    p = draw(seed, wide=100000 <= seed < 800000 or 810000 <= seed < 900000)
    return (
        tall(p, seed) if 100000 <= seed < 800000 or 810000 <= seed < 900000 else p
    )  # other seeds keep the old narrow area


def build(p, device="auto", cameras=()):
    sys.path.insert(0, str(HERE))
    import robosimstudio as rss
    from robosimstudio.core.render.finish import Finish
    from robosimstudio.specs import ActuationSpec
    from robosimstudio.robots.embodiments.yam_i2rt import YAM_I2RT
    from robosimstudio.robots.registry import EMBODIMENTS, register_embodiment

    d = Path(tempfile.mkdtemp(prefix="yamworld_"))
    import atexit

    atexit.register(shutil.rmtree, d, True)
    (d / "bottle.mtl").write_text(
        (HERE / "assets/bottle.mtl").read_text()
        + "".join(
            f"\nnewmtl {n}\nKd {c}\n"
            for n, c in dict(
                wine=".36 .11 .12", cherry=".47 .09 .13", juice=".84 .24 .04", milk=".93 .93 .93", tan=".55 .29 .13"
            ).items()
        )
    )
    g = HERE / "assets/i2rt_yam"
    man = json.loads((g / "manifest.json").read_text())
    home = dict(zip(man["arm_order"], man["home"]))
    if "yam_calibrated" not in EMBODIMENTS:
        # finger servo from the real driver: kp 2.5 Nm/rad over 6.57 rad / 96 mm stroke, 50 N cap, 71 mm/s seen in logs
        register_embodiment(
            replace(
                YAM_I2RT,
                name="yam_calibrated",
                asset=rss.AssetSpec(path=str(g / "bimanual.xml")),
                urdf=str(g / "arm.urdf"),
                gripper_actuation=ActuationSpec(
                    target_ke=23400.0, target_kd=150.0, effort_limit=50.0, joint_damping=550.0
                ),
            )
        )
    v = EMBODIMENTS.get("yam_calibrated")
    robot = replace(
        v,
        arms=tuple(replace(a, home_q=tuple(home[a.name][:6]), home_gripper_q=tuple(home[a.name][6:])) for a in v.arms),
    )
    sc = rss.Scene(cell="bench_075_light", name=f"pack_{p['seed']}", physics=rss.MUJOCO_500HZ)
    sc.add(rss.robot(robot, arms_at={s: base(p, i, s) for i, s in enumerate(("left", "right"))}))
    bx, by, yaw = p["box"]
    H, L, W = p["box_h"], p["box_l"], p["box_w"]
    quat = lambda a: (0.0, 0.0, sin(a / 2), cos(a / 2))
    lean = p.get("lean", 0.0)
    tl = atan2(lean, H - 0.008)
    side = lambda s: (
        cos(yaw / 2) * sin(-s * tl / 2),
        sin(yaw / 2) * sin(-s * tl / 2),
        sin(yaw / 2) * cos(tl / 2),
        cos(yaw / 2) * cos(tl / 2),
    )  # side walls lean outward by `lean` metres at the top

    def panel(n, pos, half, color=(0.74, 0.58, 0.40), q=None):
        sc.add(
            rss.box(
                name=n,
                at=(bx + pos[0] * cos(yaw) - pos[1] * sin(yaw), by + pos[0] * sin(yaw) + pos[1] * cos(yaw), pos[2]),
                quat=q or quat(yaw),
                half=half,
                static=True,
                color=color,
                finish=Finish(roughness=0.91),
            )
        )

    panel("floor_panel", (0, 0, 0.005), (L / 2, W / 2 - lean, 0.005), (0.70, 0.55, 0.39))
    for s, n in ((-1, "near"), (1, "far")):
        panel(n, (s * (L / 2 - 0.002), 0, H / 2 + 0.004), (0.002, W / 2, H / 2 - 0.004))
        panel(
            n + "_side",
            (0, s * (W / 2 - 0.002 - lean / 2), H / 2 + 0.004),
            (L / 2 - 0.004, 0.002, hypot(H - 0.008, lean) / 2),
            q=side(s),
        )
    for s in ("left", "right"):
        b = p[s]
        vis, col = bottle(d, s + "_bottle", b)
        sc.add(
            rss.body(
                name=s + "_bottle",
                asset=rss.AssetSpec(path=vis, material_colors=True, collision_paths=col),
                at=(*b["xy"], b["h"] / 2 + 0.001),
                quat=quat(b["yaw"]),
                mass=b["mass"],
                friction=b["mu"],
                ke=1e6,
                kd=2000,
            )
        )
    for c in cameras:
        sc.add(c)
    sim = sc.build(control_mode="joint_position", device=device)
    friction(sim, p)
    return sim, home


def friction(sim, p):
    """MuJoCo uses the LARGER friction of the two touching things, and every surface came in at 1.0, so bottle friction never counted.
    Here the bottle is set low and the other surface decides. Ranges are assumptions around plastic on rubber, wood and card.
    """
    import mujoco, os

    def find(o, d=0, seen=None):
        seen = set() if seen is None else seen
        if d > 4 or id(o) in seen:
            return None
        seen.add(id(o))
        for v in list(getattr(o, "__dict__", {}).values()):
            if isinstance(v, mujoco.MjModel):
                return v
            if type(v).__module__.split(".")[0] in ("robosimstudio", "newton"):
                r = find(v, d + 1, seen)
                if r is not None:
                    return r

    m = find(sim)
    g = np.random.default_rng([41, p["seed"]])
    f = dict(tip=float(g.uniform(0.45, 1.1)), box=float(g.uniform(0.25, 0.6)), table=float(g.uniform(0.2, 0.5)))
    n = dict.fromkeys(("tip", "box", "table", "bottle"), 0)
    if os.environ.get("GRIP"):
        f["tip"] = float(os.environ["GRIP"])
    for i in range(m.ngeom):
        if not (m.geom_contype[i] or m.geom_conaffinity[i]):
            continue
        b = m.body(m.geom_bodyid[i]).name.split("/")[-1]
        k = (
            "bottle"
            if b.endswith("_bottle")
            else (
                "tip"
                if "tip" in b
                else "box" if b.startswith(("floor_panel", "near", "far")) else "table" if b == "world" else None
            )
        )
        if k is None:
            continue
        n[k] += 1
        m.geom_friction[i, 0] = 0.1 if k == "bottle" else f[k]
        if k == "bottle":
            m.geom_condim[i] = 6
            m.geom_friction[i, 1:] = [0.003, 4e-4]
    assert min(n.values()) > 0, n
    p["friction"] = f
