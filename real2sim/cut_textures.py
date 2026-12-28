"""Cut the real box faces and the real table out of saved photos, flattened. The sim paints its box and table with these.
usage: cut_textures.py STATION_DIR"""

import cv2, json, numpy as np
import sys
from pathlib import Path

STATION = Path(sys.argv[1])
from scipy.spatial.transform import Rotation as R

z = np.load(STATION / "open.npz")
c = json.load(open(STATION / "station_cal.json"))
H, L, W = c["H"], c["Lbox"], c["Wbox"]
K = dict(fx=604.126831, fy=603.535828, cx=427.156311, cy=241.736923)
C = z["data_pos"][0] + [c["top_x"], c["top_y"], c["top_z"]]
M = R.from_rotvec([c["top_rx"], c["top_ry"], c["top_rz"]]).as_matrix() @ z["data_mat"].reshape(-1, 3, 3)[0]


def px(X):
    p = (X - C) @ M
    return np.stack([K["fx"] * p[..., 0] / -p[..., 2] + K["cx"], K["fy"] * p[..., 1] / p[..., 2] + K["cy"]], -1).astype(
        np.float32
    )


def grab(im, X):
    q = px(X)
    return cv2.remap(im, q[..., 0], q[..., 1], cv2.INTER_LINEAR)


def faces(im, b, n=(160, 112, 72)):
    x, y, a = b
    cs, sn = np.cos(a), np.sin(a)
    w = lambda u, v, h: np.stack([x + u * cs - v * sn, y + u * sn + v * cs, 0.75 + h], -1)
    u = np.linspace(-L / 2 + 0.004, L / 2 - 0.004, n[0])
    v = np.linspace(-W / 2 + 0.004, W / 2 - 0.004, n[1])
    h = np.linspace(H - 0.001, 0.012, n[2])
    g = lambda p, q: np.meshgrid(p, q)
    A, B = g(u, v)
    o = {"floor": grab(im, w(A, B, A * 0 + 0.010))}
    A, B = g(u, h)
    for s, k in ((-1, "right_in"), (1, "left_in")):
        o[k] = grab(im, w(A, A * 0 + s * (W / 2 - 0.004), B))
    A, B = g(v, h)
    o["far_in"] = grab(im, w(B * 0 + L / 2 - 0.004, A, B))
    o["near_out"] = grab(im, w(B * 0 - L / 2, A, B))
    return o


m = json.load(open(STATION / "photos/starts.json"))
S = [(cv2.imread(str(STATION / "top0.png")), [c["box_x"], c["box_y"], c["box_yaw"]])] + [
    (cv2.imread(str(STATION / f"photos/s{i:02d}_top.png")), [a["box"][0] + 0.6, *a["box"][1:]])
    for i, a in enumerate(m)
    if a["iou"] > 0.93
]
out = {}
rows = []
for im, b in S:
    f = faces(im, b)
    for k, t in f.items():
        out.setdefault(k, []).append(t)
    rows.append(np.hstack([cv2.resize(t, (160, 112)) for t in f.values()]))
gx, gy = np.meshgrid(np.arange(0.10, 1.16, 0.002), np.arange(-0.80, 0.80, 0.002))
t = grab(cv2.imread(str(STATION / "table.png")), np.stack([gx, gy, gx * 0 + 0.75], -1))
out["table"] = [t]
np.savez_compressed(STATION / "skins.npz", **{k: np.array(v)[..., ::-1] for k, v in out.items()})
cv2.imwrite(str(STATION / "skins.png"), np.vstack(rows[::3]))
print({k: np.array(v).shape for k, v in out.items()})
