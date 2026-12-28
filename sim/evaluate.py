"""Closed loop: camera pictures + joint readings in, joint targets out. The policy never sees true positions.
usage: evaluate.py NAME socket seed [seed ...]     validation seeds 800000+, locked test 900000-900099"""

import sys, json, time
from multiprocessing.connection import Client
from pathlib import Path
import numpy as np
import world, visual, real
from episode import Body, start, score

HERE = Path(__file__).resolve().parent
EVERY, TICKS, CH = 10, 1450, 20
BLIND = "blind" in sys.argv[1]
LAG = int(
    __import__("os").environ.get("LAG", 0)
)  # extra delay before the arms react, in steps of 20 ms (0 = as in training)


def run(seed, c, look=True):
    p = world.layout(seed)
    sim, _ = world.build(p, "cpu", visual.small())
    eyes, body = real.Eyes(sim, p), Body(sim)
    eyes.look(5_000_000_000 + seed if look else None)
    act = np.array([v for a in ("right", "left") for v in (*sim.handles.arm(a).home_q, 0.0)])
    buf = [act.copy()]
    start(sim, act, buf, np.random.default_rng([9, seed]))
    buf[:] = buf * (1 + LAG)
    plans = []
    P = {k: [] for k in ("left", "right")}
    truth = np.r_[p["right"]["xy"], p["left"]["xy"], p["box"]]
    rec = []
    top = dict(left=0.0, right=0.0)
    z0 = {k: float(sim[k + "_bottle"].position[2]) for k in top}
    see = None
    for t in range(TICKS):
        if t % EVERY == 0:
            im = np.stack(eyes.see(sim.state))
            c.send((im * 0 + 128 if BLIND else im, body.read()))
            y, a = c.recv()
            plans = [(s, q) for s, q in plans if t - s < 40] + [(t, y)]
            dt = a["dt"] if isinstance(a, dict) else 5.0  # ticks between two planned steps
            if see is None:
                see = [] if isinstance(a, dict) else (np.abs(a - truth)[:6] * 1000).round(1).tolist()
        v = []
        w = []
        for s, q in plans:  # blend overlapping plans, newest counts most
            u = (t - s) / dt
            if u <= len(q) - 1:
                i = int(u)
                f = u - i
                v.append(q[i] * (1 - f) + q[min(i + 1, len(q) - 1)] * f)
                w.append(np.exp(-(t - s) / 15))
        act = np.average(v, 0, w)
        act[[6, 13]] = act[[6, 13]].clip(0, 0.67)
        buf.append(act.copy())
        sim.step(buf.pop(0), mode="joint_position")
        rec.append(sim.state.body_q.numpy().astype(np.float32).copy())
        if t % 10 == 0 or t >= TICKS - 50:
            sim.sync()
            for k in P:
                x = np.array(sim[k + "_bottle"].pose, float).copy()
                top[k] = max(top[k], x[2] - z0[k])
                if t >= TICKS - 50:
                    P[k].append(x)
    ok, info = score(P, p)
    return (
        dict(
            seed=seed,
            success=all(ok.values()),
            ok=ok,
            final=info,
            lift_mm={k: round(1000 * v) for k, v in top.items()},
            first_look_err_mm=see,
        ),
        np.array(rec),
        p,
    )


if __name__ == "__main__":
    name, sock = sys.argv[1:3]
    c = Client(sock, "AF_UNIX")
    d = HERE / "closed" / name
    d.mkdir(parents=True, exist_ok=True)
    for s in map(int, sys.argv[3:]):
        t = time.time()
        try:
            o, b, p = run(s, c)
            np.savez_compressed(d / f"{s}.npz", body=b[::2], params=json.dumps(p))
        except Exception as x:
            o = dict(seed=s, success=False, error=repr(x)[:300])
        o["wall"] = round(time.time() - t, 1)
        print("RES", json.dumps(o), flush=True)
        with open(d / "log.jsonl", "a") as f:
            f.write(json.dumps(o) + "\n")
