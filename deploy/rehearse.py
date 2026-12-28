"""Rehearsal: a simulated station run the way KARMA runs the real one (its timing, speed setting, step limits, arm order, gripper direction, JPEG pictures over HTTP), answered by the real serve_robot.py.
usage: rehearse.py http://host:port speed max_step seed [seed ...]"""

import sys, io, json, time, urllib.request
import numpy as np
from PIL import Image
import world, visual, real
from episode import Body, start, score
from wire import pack, unpack

url, SPEED, STEP = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])


def post(path, o):
    return json.loads(
        urllib.request.urlopen(
            urllib.request.Request(
                url + path, json.dumps(o, default=pack).encode(), {"Content-Type": "application/json"}
            ),
            timeout=60,
        ).read(),
        object_hook=unpack,
    )


def jpg(a):
    b = io.BytesIO()
    Image.fromarray(a).resize((848, 478), Image.BICUBIC).save(b, "JPEG", quality=95)
    return np.frombuffer(b.getvalue(), np.uint8)


def karma(v):
    v = np.r_[v[7:], v[:7]].astype(np.float32)
    v[[6, 13]] = 1 - v[[6, 13]]
    return v


def back(v):
    v = np.r_[v[7:], v[:7]]
    v[[6, 13]] = 1 - v[[6, 13]]
    return v


def stretch(a, s):  # KARMA's time_scale
    if s == 1 or len(a) < 2:
        return a
    L = len(a) - 1
    p = np.minimum(np.arange(int(np.ceil(L / s)) + 1) * s, L)
    i = np.floor(p).astype(int)
    f = (p - i)[:, None]
    return a[i] * (1 - f) + a[np.minimum(i + 1, L)] * f


def run(seed):
    p = world.layout(seed)
    sim, _ = world.build(p, "cpu", visual.small())
    eyes, body = real.Eyes(sim, p), Body(sim)
    eyes.look(5_000_000_000 + seed)
    act = np.array([v for a in ("right", "left") for v in (*sim.handles.arm(a).home_q, 0.0)])
    buf = [act.copy()]
    start(sim, act, buf, np.random.default_rng([9, seed]))
    post("/reset", {})
    tgt = None
    rows = []
    T = int(1450 / SPEED) + 50
    P = {k: [] for k in ("left", "right")}
    fast = 0.0
    cut = 0
    k = -1
    cmd = act.copy()
    lat = []
    for t in range(T):
        if int(t * 0.02 * 30 + 1e-6) > k:  # the next 30 Hz control tick
            k += 1
            if not rows:
                im = eyes.see(sim.state)
                q = karma(body.read())
                a = time.time()
                r = post(
                    "/act",
                    dict(
                        top_cam=jpg(im[0]),
                        left_cam=jpg(im[1]),
                        right_cam=jpg(im[2]),
                        state=q,
                        instruction="pack both bottles",
                        timestamp=time.time(),
                        num_steps=10,
                        normalization_tag="yam_dual_molmoact2",
                        enable_cuda_graph=True,
                    ),
                )
                lat.append(time.time() - a)
                rows = list(stretch(np.asarray(r["actions"]), SPEED))
                tgt = q.astype(float) if tgt is None else tgt
            d = rows.pop(0) - tgt
            m = np.full(14, STEP)
            m[[6, 13]] = 0.3
            c = d.clip(-m, m)
            cut += bool((np.abs(d) > m + 1e-9)[[0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]].any())
            tgt = tgt + c
            fast = max(fast, np.abs(np.delete(c, [6, 13])).max() * 30)
            cmd = back(tgt)
        sim.step(cmd, mode="joint_position")
        if t >= T - 50:
            sim.sync()
            [P[s].append(np.array(sim[s + "_bottle"].pose, float).copy()) for s in P]
    ok, info = score(P, p)
    sim.close()
    return dict(
        seed=seed,
        success=all(ok.values()),
        ok=ok,
        top_speed_rad_s=round(float(fast), 2),
        limited_ticks=cut,
        answer_ms=round(1000 * float(np.median(lat))),
    )


for s in map(int, sys.argv[4:]):
    try:
        o = run(s)
    except Exception as e:
        o = dict(seed=s, success=False, error=repr(e)[:200] + (e.read().decode()[:200] if hasattr(e, "read") else ""))
    print("RES", json.dumps(o), flush=True)
