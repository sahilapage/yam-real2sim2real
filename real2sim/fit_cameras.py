"""First camera fit: solve the overhead camera, both wrist cameras, the arm bases, the box and the bottles together,
from hand-picked points in one real photo of each view. fit_arms.py refines the arms and wrist cameras afterwards.
usage: fit_cameras.py STATION_DIR"""

import json, numpy as np
import sys
from pathlib import Path

STATION = Path(sys.argv[1])
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

z = np.load(STATION / "open.npz")
lens = json.load(open(STATION / "lens.json"))
pos = z["data_pos"]
mat = z["data_mat"].reshape(-1, 3, 3)  # mujoco: x right, y up, looks along -z
top = dict(fx=604.126831, fy=603.535828, cx=427.156311, cy=241.736923)


def px(X, C, M, K, dist):
    p = (X - C) @ M
    u, v = p[:, 0] / -p[:, 2], -p[:, 1] / -p[:, 2]
    return np.stack([u, v], 1)


def norm(uv, K, dist):
    x, y = ((np.asarray(uv, float) - [K["cx"], K["cy"]]) / [K["fx"], K["fy"]]).T
    if not dist:
        return np.stack([x, y], 1)
    a, b, c, d, e = K["coefficients"]
    r = x * x + y * y
    f = 1 + a * r + b * r * r + e * r**3
    return np.stack([x * f + 2 * c * x * y + d * (r + 2 * x * x), y * f + 2 * d * x * y + c * (r + 2 * y * y)], 1)


KL, KR = lens["left_wrist"]["intrinsics"], lens["right_wrist"]["intrinsics"]
P = json.load(open(STATION / "layout.json"))["reference"]
LM = {
    "left": [((297, 295), (303, 285)), ((275, 377), (282, 370)), ((135, 293), (143, 283))],
    "right": [((623, 279), (625, 283)), ((650, 356), (648, 360)), ((816, 272), (818, 277))],
}


def back(uv):  # sim pixel -> 3D on the arm
    u, v = uv
    D = z["depth"][v - 3 : v + 4, u - 3 : u + 4]
    d = D[D > 0].min()
    q = np.array([(u - top["cx"]) / top["fx"] * d, -(v - top["cy"]) / top["fy"] * d, -d])
    return pos[0] + mat[0] @ q


L3 = {s: np.array([back(a) for a, _ in v]) for s, v in LM.items()}
print({s: v.round(3).tolist() for s, v in L3.items()})
o_top_box = norm([(402.5, 77.5), (524.5, 78.5), (401, 245), (531, 245), (402.5, 271), (523, 270.5)], top, 0)
o_cap = norm([(316.5, 142), (615, 149)], top, 0)
o_lm = {s: norm([b for _, b in v], top, 0) for s, v in LM.items()}
oL, oR = norm(P[0][:4] + [[274.4, 24]], KL, 1), norm(P[1][:4] + [[391.4, 60.5]], KR, 1)
B = {"left": np.array([0.2525, 0.305, 0.75]), "right": np.array([0.2525, -0.305, 0.75])}
names = [
    "top_rx",
    "top_ry",
    "top_rz",
    "top_x",
    "top_y",
    "top_z",
    "Lbase_x",
    "Lbase_y",
    "Lbase_yaw",
    "Rbase_x",
    "Rbase_y",
    "Rbase_yaw",
    "Lcam_rx",
    "Lcam_ry",
    "Lcam_rz",
    "Lcam_x",
    "Lcam_y",
    "Lcam_z",
    "Rcam_rx",
    "Rcam_ry",
    "Rcam_rz",
    "Rcam_x",
    "Rcam_y",
    "Rcam_z",
    "box_x",
    "box_y",
    "box_yaw",
    "H",
    "Lbox",
    "Wbox",
    "bLx",
    "bLy",
    "bRx",
    "bRy",
]
D = np.pi / 180
x0 = np.zeros(34)
x0[24:] = [0.6534, -0.019, -0.0286, 0.108, 0.258, 0.178, 0.6345, 0.1690, 0.6126, -0.1978]
sd = np.array(
    [1.5 * D] * 3
    + [0.015] * 3
    + [0.012, 0.012, 1 * D] * 2
    + ([2 * D] * 3 + [0.005] * 3) * 2
    + [9, 9, 9, 0.008, 0.004, 0.004]
    + [9] * 4
)
f = 600


def unpack(x):
    T = (pos[0] + x[3:6], R.from_rotvec(x[:3]).as_matrix() @ mat[0])
    base = {}
    for s, i in (("left", 6), ("right", 9)):
        r = R.from_euler("z", x[i + 2]).as_matrix()
        base[s] = lambda X, r=r, i=i, s=s: (X - B[s]) @ r.T + B[s] + [x[i], x[i + 1], 0]
        base[s + "_r"] = r
    W = {}
    for s, i, j in (("left", 12, 1), ("right", 18, 2)):
        M = base[s + "_r"] @ mat[j]
        W[s] = (base[s](pos[j][None])[0] + M @ x[i + 3 : i + 6], M @ R.from_rotvec(x[i : i + 3]).as_matrix())
    c, sn = np.cos(x[26]), np.sin(x[26])
    H, Lb, Wb = x[27:30]
    cor = lambda u, v, h: [x[24] + u * Lb / 2 * c - v * Wb / 2 * sn, x[25] + u * Lb / 2 * sn + v * Wb / 2 * c, 0.75 + h]
    return T, base, W, cor, H


def res(x, parts=False):
    T, base, W, cor, H = unpack(x)
    capL, capR = [x[30], x[31], 0.75 + 0.192], [x[32], x[33], 0.75 + 0.195]
    e = {
        "top box": px(
            np.array([cor(1, 1, H), cor(1, -1, H), cor(-1, 1, H), cor(-1, -1, H), cor(-1, 1, 0), cor(-1, -1, 0)]),
            *T,
            0,
            0,
        )
        - o_top_box,
        "top caps": px(np.array([capL, capR]), *T, 0, 0) - o_cap,
    }
    for s in ("left", "right"):
        e["top " + s + " arm"] = px(base[s](L3[s]), *T, 0, 0) - o_lm[s]
    near = np.array([cor(-1, 1, H), cor(-1, -1, H), cor(-1, 1, 0), cor(-1, -1, 0)])
    e["left wrist"] = (px(np.r_[near, [capL]], *W["left"], 0, 0) - oL) * KL["fx"] / f
    e["right wrist"] = (px(np.r_[near, [capR]], *W["right"], 0, 0) - oR) * KR["fx"] / f
    if parts:
        return {k: np.linalg.norm(v * f, axis=1).round(1) for k, v in e.items()}
    return np.r_[np.concatenate([v.ravel() * f / 1.5 for v in e.values()]), (x - x0) / sd]


print("before", {k: v.tolist() for k, v in res(x0, 1).items()})
s = least_squares(res, x0, x_scale=np.minimum(sd, 0.05), loss="soft_l1")
x = s.x
print("after ", {k: v.tolist() for k, v in res(x, 1).items()})
J = s.jac
C = np.linalg.inv(J.T @ J)
sig = np.sqrt(np.diag(C))
for n, v, e in zip(names, x, sig):
    print(
        f"{n:10s}",
        f"{v/D:7.2f} deg +-{e/D:.2f}" if any(k in n for k in ("_r", "yaw")) else f"{1000*v:7.1f} mm +-{1000*e:.1f}",
    )
print("arm spacing %.0f mm" % (1000 * (0.61 + x[7] - x[10])))
json.dump(dict(zip(names, x.tolist())), open(STATION / "station_cal.json", "w"), indent=1)
