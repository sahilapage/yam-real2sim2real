"""Bottle profiles (radius and colour against height) from the overhead photos. Reads pictures only.
usage: measure_bottles.py STATION_DIR"""

import cv2, numpy as np
import sys
from pathlib import Path

STATION = Path(sys.argv[1])
S = np.load(STATION / "arm_masks.npz")
C, M = S["top_pos"], S["top_mat"].reshape(3, 3)
fx, fy, cx, cy = 604.127, 603.536, 427.156, 241.737


def px(X):
    p = (np.atleast_2d(X) - C) @ M
    return np.stack([fx * p[:, 0] / -p[:, 2] + cx, -fy * p[:, 1] / -p[:, 2] + cy], 1), -p[:, 2]


c = cv2.VideoCapture(str(STATION / "demo/top.mkv"))
a = c.read()[1]
demo = cv2.copyMakeBorder(cv2.resize(a, (848, 477), interpolation=cv2.INTER_AREA), 1, 2, 0, 0, cv2.BORDER_REPLICATE)
J = [
    ("red", "demo", demo, (0.725, 0.096)),
    ("orange", "demo", demo, (0.700, -0.266)),
    ("orange", "s14", cv2.imread(str(STATION / "photos/s14_top.png")), None),
    ("red", "s14", cv2.imread(str(STATION / "photos/s14_top.png")), None),
    ("orange", "s06", cv2.imread(str(STATION / "photos/s06_top.png")), None),
    ("red", "s06", cv2.imread(str(STATION / "photos/s06_top.png")), None),
]
vis = []
out = {}
for kind, nm, im, xy in J:
    h = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    H_, S_, V_ = [h[..., i].astype(int) for i in range(3)]
    m = (
        ((H_ < 13) & (S_ > 170) & (V_ > 110))
        if kind == "orange"
        else (((H_ > 165) | (H_ < 6)) & (S_ > 55) & (V_ > 25) & (V_ < 230))
    )
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9)))
    n, l, st, ce = cv2.connectedComponentsWithStats(m)
    k = [i for i in range(1, n) if st[i, 4] > 1500 and st[i, 1] < 170]
    if not k:
        print(kind, nm, "not found", st[:, 4].tolist()[:6])
        continue
    k = max(k, key=lambda i: st[i, 4])
    m = l == k
    ys, xs = np.nonzero(m)
    P = np.stack([xs, ys], 1).astype(float)
    # vertical axis: the picture line from the camera's straight-down point through the middle of the mask
    nad = px([[C[0], C[1], 0.3]])[0][0] if C[2] > 0.3 else None
    ax = P.mean(0) - nad
    ax /= np.linalg.norm(ax)
    s = (P - nad) @ ax
    t = (P - nad) @ np.array([-ax[1], ax[0]])
    lo, hi = s.min(), s.max()
    prof = [
        (v, np.ptp(t[np.abs(s - v) < 1]) / 2, np.median(t[np.abs(s - v) < 1])) for v in np.arange(lo + 1, hi - 1, 3)
    ]
    r = 0.036 if kind == "red" else 0.033
    if xy is None:  # base circle nearest the camera's straight-down point touches the lowest mask pixel
        q = nad + ax * lo
        d = M @ np.array([(q[0] - cx) / fx, -(q[1] - cy) / fy, -1])
        X = C + d * (0.75 - C[2]) / d[2]
        u = X[:2] - C[:2]
        u /= np.linalg.norm(u)
        xy = tuple(X[:2] + u * r)
    top = nad + ax * hi
    f = lambda z: ((px([[*xy, 0.75 + z]])[0][0] - nad) @ ax) + 0
    hs = np.linspace(0, 0.33, 67)
    sp = np.array([f(z) for z in hs])
    dep = np.array([px([[*xy, 0.75 + z]])[1][0] for z in hs])
    R_ = np.interp(sp, [p[0] for p in prof], [p[1] for p in prof], left=np.nan, right=np.nan) * dep / fx
    med = [
        np.median(im[tuple(np.clip((px([[*xy, 0.75 + z]])[0][0]).round().astype(int)[::-1], 0, [479, 847]))][None], 0)
        .astype(int)[::-1]
        .tolist()
        for z in hs
    ]
    print(
        f"{kind:6s} {nm} base xy {np.round(xy, 3)} mask cut by picture top: {ys.min() < 2} top of mask is at height {1000*np.interp(hi, sp, hs):.0f} mm (upper far rim)"
    )
    print("   radius mm at 0,20,..:", (1000 * R_[::4]).round(0).tolist())
    print("   colour", med[::8])
    b = cv2.convertScaleAbs(im, alpha=1.3)
    for z in hs[::4]:
        q, _ = px([[*xy, 0.75 + z]])
        cv2.circle(b, tuple(q[0].round().astype(int)), 2, (0, 255, 0), -1)
    cs, _ = cv2.findContours(m.astype(np.uint8), 0, 2)
    cv2.drawContours(b, cs, -1, (255, 0, 0), 1)
    x0 = int(np.clip(P[:, 0].mean() - 80, 0, 688))
    vis.append(cv2.resize(b[0:200, x0 : x0 + 160], None, fx=2.4, fy=2.4))
cv2.imwrite(
    str(STATION / "bottle_profiles.jpg"), np.vstack([np.hstack(vis[:3]), np.hstack((vis[3:] + [vis[0] * 0] * 3)[:3])])
)
