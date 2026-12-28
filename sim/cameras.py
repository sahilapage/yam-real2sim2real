"""The three station cameras: one overhead, one on each wrist."""

import json
from math import atan, cos, sin, degrees
from pathlib import Path
import robosimstudio as rss

HERE = Path(__file__).resolve().parent
L = json.loads((HERE / "camera_config.json").read_text())
A = L["yaw_rad"]


def rot(x, y, z, point=True):
    dx, dy = L["shift_m"] if point else (0, 0)
    o = 0.6 if point else 0
    return (o + dx + (x - o) * cos(A) - y * sin(A), dy + (x - o) * sin(A) + y * cos(A), z)


def cams():
    man = json.loads((HERE / "assets/i2rt_yam/manifest.json").read_text())
    c = {
        "top": rss.CameraSpec(
            name="top",
            width=848,
            height=480,
            fx=604.126831,
            fy=603.535828,
            cx=427.156311,
            cy=241.736923,
            fov_y=43.371,
            eye=rot(0.233302, 0.035242, 1.617894),
            look_at=rot(0.555903, 0.055151, 0.671568),
            up=rot(0.946513, 0, 0.322666, False),
        ),
        "hero": rss.CameraSpec(
            name="hero",
            width=1280,
            height=720,
            fov_y=38.0,
            eye=(1.65, 0.75, 1.42),
            look_at=(0.52, 0.0, 0.86),
            up=(0, 0, 1.0),
        ),
    }
    for s in ("left", "right"):
        K = L[s + "_wrist"]
        c[s + "_wrist"] = rss.CameraSpec(
            name=s + "_wrist",
            parent_frame=s,
            xform=tuple(man["camera_xyzw"][s]),
            fov_y=degrees(2 * atan(K["height"] / (2 * K["fy"]))),
            **{k: K[k] for k in ("width", "height", "fx", "fy", "cx", "cy")},
        )
    return c
