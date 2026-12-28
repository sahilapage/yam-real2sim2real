"""Sim check: replay the recorded joint commands of one real human demo in the sim, with box and bottles where the real ones stood.
The demo is only used here, to compare sim and real. It is never training data.
usage: replay_demo.py STATION_DIR NAME [weight] [extra_height]"""

import json, sys, numpy as np, world
from pathlib import Path

STATION = Path(sys.argv.pop(1))
from scipy.spatial.transform import Rotation as R

sc = json.load(open(STATION / "demo/scene.json"))
z = np.load(STATION / "demo/ep9.npz")
A = z["action"].astype(float)
S = z["state"].astype(float)
mode = sys.argv[1]
p = world.draw(1, nominal=True)
p["box"] = sc["box"]
c = world.CAL
p["box_h"], p["box_l"], p["box_w"] = c["H"], c["Lbox"], c["Wbox"]
sim = None


def build(xy):
    for n, gap, body in (("left", 0.035, 0.072), ("right", 0.045, 0.068)):
        b = p[n]
        b.update(h=sc[n]["h"], cap=gap + 0.001, collar=gap + 0.003, notch=gap, body=body, xy=xy[n], mass=0.045)
    return world.build(p, "cpu")[0]


order = lambda v: np.r_[v[7:14], v[:7]]
sim = build({n: sc[n]["xy"] for n in ("left", "right")})
grasp = {}
for n, o in (("left", 0), ("right", 7)):  # where the fingers really closed, from the recorded joints
    h = np.flatnonzero((S[:, o + 6] > 0.3) & (S[:, o + 6] < 0.8))
    i = h[0] + 4
    ik = sim.arm(n)
    q = sim.state.joint_q.numpy().astype(float)
    q[list(sim.handles.arm(n).arm_coords)] = S[i, o : o + 6]
    with ik.host_fk():
        t, r = ik.fk_ee(q)
    app = R.from_quat(np.array(r, float)).apply([0, 0, 1.0])
    grasp[n] = np.array(t, float)
    print(
        "GRASP",
        n,
        "tip",
        grasp[n].round(3),
        "photo says bottle at",
        (np.array(sc[n]["xy"]) + [0.6, 0]).round(3),
        "height",
        round(sc[n]["h"], 3),
        "tip above table %.3f" % (t[2] - 0.75),
        "pitch %.0f" % np.degrees(np.arcsin(-app[2])),
        flush=True,
    )
w = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
sc["right"]["h"] = max(
    sc["right"]["h"], float(grasp["right"][2] - 0.75) + (float(sys.argv[3]) if len(sys.argv) > 3 else 0.014)
)  # the bottle must reach the fingers
f = {n: [float((1 - w) * sc[n]["xy"][k] + w * (grasp[n][k] - (0.6 if k == 0 else 0))) for k in (0, 1)] for n in grasp}
sim = build(f)
print("SCENE", w, {n: [round(v, 3) for v in f[n]] + [round(sc[n]["h"], 3)] for n in f})
act = order(S[0])
T = np.arange(0, len(A) / 30 - 1 / 30, 0.02)
B = []
J = []
ix = {a: list(sim.handles.arm(a).arm_coords) for a in ("right", "left")}
for _ in range(100):
    sim.step(act.copy(), mode="joint_position")
buf = [act.copy()]
for t in T:
    k = t * 30
    i = int(k)
    a = order(A[i] * (1 - (k - i)) + A[min(i + 1, len(A) - 1)] * (k - i))
    a[[6, 13]] = a[[6, 13]].clip(0, 1)
    buf.append(a)
    sim.step(buf.pop(0), mode="joint_position")
    B.append(sim.state.body_q.numpy().astype(np.float32).copy())
    q = sim.state.joint_q.numpy()
    J.append(np.r_[q[ix["left"]], q[ix["right"]]])
sim.sync()
bx, by, yaw = p["box"]
for n in ("left", "right"):
    x = np.array(sim[n + "_bottle"].pose, float)
    d = x[:2] - [bx + 0.6, by]
    print(
        "END",
        mode,
        n,
        "in box coords",
        [
            round(1000 * (d[0] * np.cos(yaw) + d[1] * np.sin(yaw))),
            round(1000 * (d[1] * np.cos(yaw) - d[0] * np.sin(yaw))),
        ],
        "tilt %.0f" % np.degrees(np.arccos(min(1, R.from_quat(x[3:7]).as_matrix()[2, 2]))),
        "z %.3f" % (x[2] - 0.75),
    )
J = np.array(J)
Sr = np.array([np.interp(T, np.arange(len(S)) / 30, S[:, k]) for k in (*range(6), *range(7, 13))]).T
print(
    "ARM difference sim vs real joints, mrad, median %.1f, 95%% %.1f"
    % (1000 * np.median(abs(J - Sr)), 1000 * np.percentile(abs(J - Sr), 95))
)
np.savez_compressed(STATION / f"{mode}.npz", body=np.array(B), params=json.dumps(p), T=T)
