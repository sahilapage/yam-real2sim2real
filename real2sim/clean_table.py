"""Clean plate of the real table and room, from saved overhead videos (arms and bottles move, the table does not). Reads videos only.
usage: clean_table.py VIDEO_DIR OUT_DIR"""

import cv2, glob, sys, numpy as np
from concurrent.futures import ThreadPoolExecutor

src, out = sys.argv[1], sys.argv[2]


def frames(f):
    c = cv2.VideoCapture(f)
    n = int(c.get(7))
    keep = set(np.linspace(0, n - 1, 70).astype(int))
    r = []
    for i in range(n):
        if not c.grab():
            break
        if i in keep:
            r.append(c.retrieve()[1])
    return r


fs = sorted(glob.glob(src + "/**/observation.images.top/**/*.mp4", recursive=True))
with ThreadPoolExecutor(4) as ex:
    V = [np.array(v) for v in ex.map(frames, fs)]
P = []
for k, v in enumerate(V):
    hsv = np.array([cv2.cvtColor(a, cv2.COLOR_BGR2HSV) for a in v])
    obj = (hsv[..., 2] < 70) | (hsv[..., 1] > 75)  # black arms, coloured box and bottles
    obj = np.array([cv2.dilate(m.astype(np.uint8), np.ones((9, 9))) for m in obj]).astype(bool)
    x = v.astype(np.float32)
    x[obj] = np.nan
    import warnings

    warnings.simplefilter("ignore")
    med = np.nanmedian(x, 0)
    cnt = (~obj).sum(0)
    med[cnt < 3] = np.nan
    P.append(med)
    print(fs[k][-62:-50], "covered %.2f" % np.isfinite(med[..., 0]).mean())
A = np.nanmedian(np.array(P), 0)
hole = ~np.isfinite(A[..., 0])
plain = np.nanmedian(np.concatenate([v[::7] for v in V]), 0)
cv2.imwrite(out + "/plate.png", np.where(hole[..., None], 0, A).astype(np.uint8))
cv2.imwrite(out + "/plate_hole.png", hole.astype(np.uint8) * 255)
cv2.imwrite(out + "/median.png", plain.astype(np.uint8))
f = cv2.inpaint(np.where(hole[..., None], 0, A).astype(np.uint8), hole.astype(np.uint8) * 255, 7, cv2.INPAINT_TELEA)
cv2.imwrite(out + "/plate_full.png", f)
cv2.imwrite(
    out + "/sheet.png",
    np.vstack([np.hstack([V[0][0], V[3][35]]), np.hstack([np.where(hole[..., None], 0, A).astype(np.uint8), f])]),
)
print("holes %.2f" % hole.mean())
