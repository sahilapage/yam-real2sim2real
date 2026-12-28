"""Back wall without bottles, box or arms: middle value over many saved overhead frames, ignoring coloured things.
usage: clean_wall.py STATION_DIR"""

import sys
from pathlib import Path

STATION = Path(sys.argv[1])
import cv2, glob, numpy as np, warnings

warnings.simplefilter("ignore")
F = []
for f in sorted(glob.glob(str(STATION / "photos/**/observation.images.top/**/*.mp4"), recursive=True)) + [
    str(STATION / "demo/top.mkv")
]:
    c = cv2.VideoCapture(f)
    n = int(c.get(7)) if int(c.get(7)) > 0 else 688
    keep = set(np.linspace(0, n - 1, 60).astype(int))
    for i in range(n):
        if not c.grab():
            break
        if i in keep:
            a = c.retrieve()[1]
            a = cv2.resize(a, (848, 477), interpolation=cv2.INTER_AREA) if a.shape[1] != 848 else a[1:478]
            F.append(a[:110])
F = np.array(F)
hsv = np.array([cv2.cvtColor(a, cv2.COLOR_BGR2HSV) for a in F])
red = ((hsv[..., 0] < 28) | (hsv[..., 0] > 165)) & (hsv[..., 1] > 95) & (hsv[..., 2] > 60)
red = np.array([cv2.dilate(m.astype(np.uint8), np.ones((11, 11))) for m in red]) > 0
x = F.astype(np.float32)
x[red] = np.nan
m = np.nanmedian(x, 0)
hole = ~np.isfinite(m[..., 0])
m = cv2.inpaint(np.nan_to_num(m).astype(np.uint8), hole.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
print("holes %.3f" % hole.mean(), len(F))
cv2.imwrite(str(STATION / "wall.png"), m)
