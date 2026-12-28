"""Find the cardboard box in overhead photos: slide the known box shape until it covers the box pixels best. Writes the boxes into photos/starts.json.
usage: locate_box.py STATION_DIR"""

import cv2, json, numpy as np
import sys
from pathlib import Path

STATION = Path(sys.argv[1])
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R

z = np.load(STATION / "open.npz")
c = json.load(open(STATION / "station_cal.json"))
K = dict(fx=604.126831, fy=603.535828, cx=427.156311, cy=241.736923)
C = z["data_pos"][0] + [c["top_x"], c["top_y"], c["top_z"]]
M = R.from_rotvec([c["top_rx"], c["top_ry"], c["top_rz"]]).as_matrix() @ z["data_mat"].reshape(-1, 3, 3)[0]
H, L, W = c["H"], c["Lbox"], c["Wbox"]


def quad(x):
    cs, sn = np.cos(x[2]), np.sin(x[2])
    X = np.array(
        [
            [x[0] + u * L / 2 * cs - v * W / 2 * sn, x[1] + u * L / 2 * sn + v * W / 2 * cs, 0.75 + h]
            for u in (1, -1)
            for v in (1, -1)
            for h in (0, H)
        ]
    )
    p = (X - C) @ M
    return np.stack([K["fx"] * p[:, 0] / -p[:, 2] + K["cx"], -K["fy"] * p[:, 1] / -p[:, 2] * -1 * -1 + K["cy"]], 1)


def iou(x, m):
    a = np.zeros(m.shape, np.uint8)
    cv2.fillConvexPoly(a, cv2.convexHull((quad(x) * 8).round().astype(np.int32)), 1, shift=3)
    return (a & m).sum() / (a | m).sum()


def fit(im, show=None):
    r = max((fit1(im, t) for t in (75, 90, 105, 120, 135)), key=lambda r: r[1])
    x = r[0]
    if show is not None:
        o = im.copy()
        cv2.polylines(o, [cv2.convexHull(quad(x).round().astype(np.int32))], True, (0, 0, 255), 1)
        show.append(o[50:290, 250:620])
    return r


def fit1(im, sat):
    h = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    m = ((h[..., 0] >= 12) & (h[..., 0] <= 28) & (h[..., 1] > sat) & (h[..., 2] > 25)).astype(np.uint8)
    m[:, :250] = 0
    m[:, 620:] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9)))
    n, l, s, ct = cv2.connectedComponentsWithStats(m)
    k = 1 + np.argmax(s[1:, 4])
    m = (l == k).astype(np.uint8)
    cs, _ = cv2.findContours(m, 0, 2)
    m = np.zeros_like(m)
    cv2.fillConvexPoly(m, cv2.convexHull(np.vstack(cs)), 1)
    u, v = ct[k]
    d = C[2] - 0.80
    g = C + M @ np.array([(u - K["cx"]) / K["fx"] * d, -(v - K["cy"]) / K["fy"] * d, -d])
    best = min(
        (
            minimize(
                lambda q: 1 - iou([q[0] / 1000, q[1] / 1000, q[2] / 100], m) + max(0, abs(q[2]) - 30) * 0.05,
                [1000 * g[0] + dx, 1000 * g[1], y],
                method="Nelder-Mead",
                options=dict(
                    initial_simplex=np.array(
                        [
                            [1000 * g[0] + dx, 1000 * g[1], y],
                            [1000 * g[0] + dx + 25, 1000 * g[1], y],
                            [1000 * g[0] + dx, 1000 * g[1] + 25, y],
                            [1000 * g[0] + dx, 1000 * g[1], y + 8],
                        ]
                    )
                ),
            )
            for y in (-4, 0, 4)
            for dx in (0, 30)
        ),
        key=lambda r: r.fun,
    )
    x = np.array([best.x[0] / 1000, best.x[1] / 1000, best.x[2] / 100])
    return x, 1 - best.fun


if __name__ == "__main__":
    S = []
    x, q = fit(cv2.imread(str(STATION / "top0.png")), S)
    print(
        "check scene: fit",
        (1000 * (x[:2] - [0.6, 0])).round(1),
        "deg %.1f" % np.degrees(x[2]),
        "IoU %.3f" % q,
        "| corner-based",
        [round(1000 * (c["box_x"] - 0.6), 1), round(1000 * c["box_y"], 1)],
        "%.1f" % np.degrees(c["box_yaw"]),
    )
    m = json.load(open(STATION / "photos/starts.json"))
    for i, a in enumerate(m):
        x, q = fit(cv2.imread(str(STATION / f"photos/s{i:02d}_top.png")), S)
        a["box"] = [x[0] - 0.6, x[1], x[2]]
        a["iou"] = q
    print(
        np.round(
            [[1000 * a["box"][0], 1000 * a["box"][1], np.degrees(a["box"][2]), 100 * a["iou"]] for a in m], 1
        ).tolist()
    )
    json.dump(m, open(STATION / "photos/starts.json", "w"))
    S += [S[0] * 0] * (3)
    cv2.imwrite(str(STATION / "box_fit.png"), np.vstack([np.hstack(S[i : i + 8]) for i in (0, 8, 16)]))
