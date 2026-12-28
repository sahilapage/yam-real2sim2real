"""Fit where the two arms and their wrist cameras really are, from pictures and real grasps.

Per arm, 18 numbers are solved together:
    x[0:3]    base position          x[3:6]    base rotation
    x[6:12]   joint zero offsets     x[12:15]  wrist camera rotation    x[15:18]  wrist camera position

Three kinds of evidence are combined, because picture errors of the arm and the camera can cancel out:
    1. the outline of the arm seen from the overhead camera
    2. the outline of the box seen from the wrist camera
    3. real grasps, where the bottle must stand midway between the fingers

Every other picture is kept out of the fit and reported as a check, and each grasp is also predicted by a fit
that never saw it. Reads saved files only, never talks to a robot.

usage: fit_arms.py STATION_DIR OUT.npz
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

STATION = Path(sys.argv[1] if len(sys.argv) > 1 else "station")
SIDES = ("left", "right")
TABLE_Z = 0.75
TOP = dict(fx=604.126831, fy=603.535828, cx=427.156311, cy=241.736923)  # overhead camera at 848 x 480
DEG = np.pi / 180
PRIOR = np.r_[[0.015] * 3, [1 * DEG, 1 * DEG, 2 * DEG], [1 * DEG] * 6, [2 * DEG] * 3, [0.004] * 3]

# Three points on the visible base of each grasped bottle in the overhead picture, and its radius in metres.
BOTTLE_BASES = {
    ("215359", 0): (0.036, [(277.5, 125), (300.5, 140.75), (326, 122.5)]),
    ("214200", 3): (0.036, [(270, 130), (293.75, 143), (320, 125)]),
    ("214200", 5): (0.032, [(562.5, 161), (587.5, 175), (612.5, 165)]),
    ("3-demo", 9, "left"): (0.036, [(358.75, 158.75), (381, 172.75), (405, 168.75)]),
    ("3-demo", 9, "right"): (0.032, [(593.75, 173.75), (618.75, 181), (640, 168.75)]),
    ("221031", 1): (0.036, [(611.5, 120), (639.75, 140.7), (661, 122.5)]),
    ("221317", 1): (0.036, [(607.5, 115), (636.75, 141.5), (660, 117.5)]),
    ("221317", 4): (0.036, [(606, 124), (637.5, 150), (662.5, 129)]),
    ("221317", 5): (0.036, [(624.5, 117.5), (652.5, 144.7), (677, 122.5)]),
}


# ---------------------------------------------------------------- inputs
cal = json.loads((STATION / "station_cal.json").read_text())
BOX_H, BOX_L, BOX_W = cal["H"], cal["Lbox"], cal["Wbox"]
photos = json.loads((STATION / "photos/starts.json").read_text())
lens = json.loads((STATION / "lens.json").read_text())
WRIST = [lens[f"{s}_wrist"]["intrinsics"] for s in SIDES]
poses = dict(np.load(STATION / "arm_poses.npz"))  # sim forward kinematics at every recorded pose
masks = dict(np.load(STATION / "arm_masks.npz"))  # sim arm masks and depth from the overhead camera
Q, N_DEMO = poses["q"], int(poses["n_ep"])  # demo frames come first, then the still photos
TOP_POS, TOP_ROT = masks["top_pos"], masks["top_mat"].reshape(3, 3)


def project(X, pos, rot, k, near=None):
    p = (X - pos) @ rot
    d = -p[:, 2] if near is None else np.maximum(-p[:, 2], near)
    return np.stack([k["fx"] * p[:, 0] / d + k["cx"], -k["fy"] * p[:, 1] / d + k["cy"]], 1)


def on_table(u, v):
    d = TOP_ROT @ np.array([(u - 427.156) / 604.127, -(v - 241.737) / 603.536, -1])
    return (TOP_POS + d * (TABLE_Z - TOP_POS[2]) / d[2])[:2]


# ---------------------------------------------------------------- arm geometry
def chain(w):
    """Positions and rotations of the base and six links at every pose, and each joint axis in its parent's frame."""
    labels = [str(name).split("/")[-1] for name in poses["labels"]]
    ids = [labels.index(f"{SIDES[w]}_base")] + [labels.index(f"{SIDES[w]}_link{j}") for j in range(1, 7)]
    rot = [R.from_quat(poses["body"][:, i, 3:]) for i in ids]
    axes = []
    for j in range(1, 7):
        rel = rot[j - 1].inv() * rot[j]
        angle = Q[:, w * 7 + j - 1]
        lo, hi = np.argmin(angle), np.argmax(angle)
        axes.append((rel[hi] * rel[lo].inv()).as_rotvec() / (angle[hi] - angle[lo]))
    return poses["body"][:, ids, :3], rot, np.array(axes)


CHAIN = [chain(0), chain(1)]


def links_at(w, joints):
    """Link frames for any joint angles, before calibration."""
    P, rot, axes = CHAIN[w]
    p, r = P[0, 0], rot[0][0]
    ps, rs = [p], [r]
    for j in range(1, 7):
        rel = rot[j - 1][0].inv()
        offset = rel.apply(P[0, j] - P[0, j - 1])
        turned = r * R.from_rotvec(axes[j - 1] * (joints[j - 1] - Q[0, w * 7 + j - 1])) * rel * rot[j][0]
        p, r = p + r.apply(offset), turned
        ps.append(p)
        rs.append(r)
    return np.array(ps), rs, axes


def carry(ps, rs, axes, x, X, r=None):
    """Move points fixed on the hand through the joint offsets and the base change."""
    X = np.atleast_2d(X)
    for j in range(6, 0, -1):
        e = R.from_rotvec(rs[j - 1].apply(axes[j - 1]) * x[5 + j])
        X = ps[j] + e.apply(X - ps[j])
        r = e * r if r is not None else None
    e = R.from_rotvec(x[3:6])
    return ps[0] + e.apply(X - ps[0]) + x[:3], (e * r if r is not None else None)


def wrist_camera(w, t, x):
    P, rot, axes = CHAIN[w]
    pos, r = carry(
        P[t], [a[t] for a in rot], axes, x, poses["cam_pos"][t, w + 1], R.from_matrix(poses["cam_mat"][t, w + 1])
    )
    return pos[0] + r.apply(x[15:18]), (r * R.from_rotvec(x[12:15])).as_matrix()


# ---------------------------------------------------------------- evidence 1: arm outline from above
def overhead_pictures(times):
    pictures = {}
    video = cv2.VideoCapture(str(STATION / "demo/top.mkv"))
    for f in range(4 * max(t for t in times if t < N_DEMO) + 1):
        frame = video.read()[1]
        if f % 4 == 0 and f // 4 in times:
            small = cv2.resize(frame, (848, 477), interpolation=cv2.INTER_AREA)
            pictures[f // 4] = cv2.copyMakeBorder(small, 1, 2, 0, 0, cv2.BORDER_REPLICATE)
    for t in times:
        if t >= N_DEMO:
            pictures[t] = cv2.imread(str(STATION / f"photos/s{t - N_DEMO:02d}_top.png"))
    return pictures


def arm_outlines():
    times = sorted(int(k[1:]) for k in masks if k[0] == "s")
    pictures = overhead_pictures(times)
    out = {0: [], 1: []}
    for t in times:
        value = cv2.cvtColor(pictures[t], cv2.COLOR_BGR2HSV)[..., 2]
        dark = (value < 62).astype(np.uint8)
        dark = cv2.morphologyEx(
            cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5))), cv2.MORPH_OPEN, np.ones((9, 9))
        )
        dark[:95] = 0
        border = cv2.morphologyEx(dark, cv2.MORPH_GRADIENT, np.ones((3, 3))) > 0
        distance = np.minimum(distance_transform_edt(~border), 45)

        arm, depth = masks[f"s{t}"] == 9, masks[f"d{t}"].astype(float)
        contours, _ = cv2.findContours(arm.astype(np.uint8), 0, 1)
        px = np.array([p[0] for c in contours if len(c) > 60 for p in c[::4]])
        inside = (px[:, 1] > 110) & (px[:, 1] < 400) & (px[:, 0] > 6) & (px[:, 0] < 841)
        for w in (0, 1):
            X = []
            for u, v in px[inside & ((px[:, 0] < 424) == (w == 0))]:
                patch = np.s_[max(v - 3, 0) : v + 4, max(u - 3, 0) : u + 4]
                d = depth[patch][arm[patch]]
                if len(d):
                    d = np.median(d)
                    X.append(
                        TOP_POS + TOP_ROT @ [(u - TOP["cx"]) / TOP["fx"] * d, -(v - TOP["cy"]) / TOP["fy"] * d, -d]
                    )
            if len(X) <= 20:
                continue
            X = np.array(X)
            X = X[np.linalg.norm(X - poses["cam_pos"][t, w + 1], axis=1) < 0.19]  # only the hand
            if len(X):
                X = X[np.linspace(0, len(X) - 1, min(len(X), 60)).astype(int)]
            if len(X) >= 15:
                out[w].append((t, X, distance))
    return out


def outline_miss(w, item, x):
    t, X, distance = item
    P, rot, axes = CHAIN[w]
    uv = project(carry(P[t], [a[t] for a in rot], axes, x, X)[0], TOP_POS, TOP_ROT, TOP).astype(np.float32)
    d = cv2.remap(distance.astype(np.float32), uv[None, :, 0], uv[None, :, 1], cv2.INTER_LINEAR, borderValue=45)[0]
    return np.r_[d, np.zeros(60 - len(d))]


# ---------------------------------------------------------------- evidence 2: box outline in the wrist view
def box_hull(picture):
    hsv = cv2.cvtColor(picture, cv2.COLOR_BGR2HSV)
    orange = ((hsv[..., 1] > 215) & (hsv[..., 0] < 18)).astype(np.uint8)
    orange = cv2.morphologyEx(orange, cv2.MORPH_OPEN, np.ones((5, 5)))
    picture = picture.copy()
    picture[cv2.dilate(orange, np.ones((9, 9))) > 0] = 0
    h, s, v = np.moveaxis(cv2.cvtColor(picture, cv2.COLOR_BGR2HSV), -1, 0)
    card = ((h >= 12) & (h <= 27) & (s > 95) & (v > 25)).astype(np.uint8)
    _, label, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(card, cv2.MORPH_OPEN, np.ones((7, 7))))
    contours, _ = cv2.findContours((label == 1 + np.argmax(stats[1:, 4])).astype(np.uint8), 0, 2)
    hull = cv2.convexHull(np.vstack(contours))
    area = np.zeros(card.shape, np.uint8)
    cv2.fillConvexPoly(area, hull, 1)
    return hull[:, 0].astype(float), int(area.sum())


def box_outlines():
    out = {0: [], 1: []}
    for i in range(2, 20):
        if photos[i]["iou"] <= 0.93:
            continue
        for w, name in enumerate("LR"):
            picture = cv2.imread(str(STATION / f"photos/s{i:02d}_{name}.png"))
            picture = cv2.resize(picture, (640, 362), interpolation=cv2.INTER_AREA)[1:361]
            hull, area = box_hull(picture)
            if area >= 9000:
                free = (hull[:, 0] > 4) & (hull[:, 0] < 635) & (hull[:, 1] > 4) & (hull[:, 1] < 355)
                out[w].append((N_DEMO + i, hull[free]))
    return out


def box_miss(w, item, x):
    """Signed distance of the box outline in the picture to the outline the sim predicts."""
    t, hull = item
    bx, by, yaw = photos[t - N_DEMO]["box"]
    c, s = np.cos(yaw), np.sin(yaw)
    corners = [
        [bx + 0.6 + u * BOX_L / 2 * c - v * BOX_W / 2 * s, by + u * BOX_L / 2 * s + v * BOX_W / 2 * c, TABLE_Z + h]
        for u in (1, -1)
        for v in (1, -1)
        for h in (0, BOX_H)
    ]
    outline = cv2.convexHull(project(np.array(corners), *wrist_camera(w, t, x), WRIST[w], near=0.04).astype(np.float32))
    step = max(len(hull) // 14, 1)
    d = np.array([cv2.pointPolygonTest(outline, (float(a), float(b)), True) for a, b in hull[::step]][:14])
    return np.r_[d, np.zeros(14 - len(d))]


# ---------------------------------------------------------------- evidence 3: real grasps
def grasps():
    where = {}
    for key, (radius, base) in BOTTLE_BASES.items():
        X = np.array([on_table(*p) for p in base])
        fit = least_squares(
            lambda c: np.r_[np.linalg.norm(X - c[:2], axis=1) - c[2], (c[2] - radius) * 0.7],
            np.r_[X.mean(0) + [0.02, 0], radius],
        )
        where[key] = np.r_[fit.x[:2], 0]
    out = {0: [], 1: []}
    for g in json.loads((STATION / "grasps.json").read_text()):
        key = (g["run"][-6:], g["ep"])
        key = key if key in where else (*key, g["arm"])
        if key in where:
            w = SIDES.index(g["arm"])
            out[w].append((key, links_at(w, g["q"]), np.array(g["t"]), R.from_quat(g["r"]), where[key]))
    return out


def off_middle(grasp, x):
    """Millimetres between the bottle's axis and the middle of the fingers, along the closing direction."""
    _, links, tip, rot, bottle = grasp
    tip, rot = carry(*links, x, tip, rot)
    forward, closing = rot.apply([0, 0, 1.0]), rot.apply([0, 1.0, 0])
    return 1000 * np.linalg.solve(np.c_[[0, 0, 1.0], -forward, -closing], tip[0] - bottle)[2]


# ---------------------------------------------------------------- the fit
ARM, BOX, GRASP = arm_outlines(), box_outlines(), grasps()


def fit(job):
    w, left_out = job
    held = [g for i, g in enumerate(GRASP[w]) if i != left_out]
    arm = ARM[w][::2]
    box = [o for o in BOX[w] if (o[0] - N_DEMO) % 2 == 0]

    def residual(y):
        x = y * PRIOR
        return np.r_[
            np.concatenate([outline_miss(w, o, x) for o in arm]) / 8 / np.sqrt(20),
            np.concatenate([box_miss(w, o, x) for o in box]) / 8 / np.sqrt(4),
            [off_middle(g, x) / 5 * 1.5 for g in held],
            y,
        ]

    starts = np.full(18, 1e-2), np.random.default_rng(1).normal(0, 0.5, 18)
    runs = [least_squares(residual, s, loss="soft_l1", diff_step=1e-2, max_nfev=30) for s in starts]
    return min(runs, key=lambda r: r.cost).x * PRIOR


def main():
    jobs = [(w, i) for w in (0, 1) for i in range(-1, len(GRASP[w]))]
    with ProcessPoolExecutor(8) as pool:
        X = dict(zip(jobs, pool.map(fit, jobs)))
    zero = np.zeros(18)
    for w, side in enumerate(SIDES):
        x = X[w, -1]
        arm = lambda x: np.median([np.median(outline_miss(w, o, x)[: len(o[1])]) for o in ARM[w][1::2]])
        box = lambda x: np.median([np.abs(box_miss(w, o, x)).mean() for o in BOX[w] if (o[0] - N_DEMO) % 2])
        print(f"{side}: pictures not used in the fit")
        print(f"  arm from above     {arm(zero):5.1f} -> {arm(x):4.1f} px")
        print(f"  box in wrist view  {box(zero):5.1f} -> {box(x):4.1f} px")
        for i, g in enumerate(GRASP[w]):
            before, after, unseen = off_middle(g, zero), off_middle(g, x), off_middle(g, X[w, i])
            print(
                f"  grasp {'/'.join(map(str, g[0])):18s} {before:+6.1f} -> {after:+5.1f} mm, left out of the fit {unseen:+5.1f} mm"
            )
        print("  joint zeros, degrees", np.degrees(x[6:12]).round(2).tolist())
    np.savez(sys.argv[2], left=X[0, -1], right=X[1, -1])


if __name__ == "__main__":
    main()
