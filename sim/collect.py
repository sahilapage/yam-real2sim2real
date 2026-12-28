"""Training runs from the scripted teacher. With a socket, the student drives first and the teacher takes over, so the data also covers the student's mistakes.
usage: collect.py OUTDIR first count step [socket]   -> one .npz per packed run; every outcome in OUTDIR/log_*.jsonl"""

import sys, json, time
from pathlib import Path
import numpy as np
import world, visual, real
from episode import Body, start, jpg, score
from teacher import Packer

CH, T = 20, 330


def run(seed, stu=None):
    p = world.layout(seed)
    g = np.random.default_rng([61, seed])
    sim, _ = world.build(p, "cpu", visual.small())
    eyes, body = real.Eyes(sim, p), Body(sim)
    act = np.array([v for a in ("right", "left") for v in (*sim.handles.arm(a).home_q, 0.0)])
    buf = [act.copy()]
    start(sim, act, buf, g)
    te = Packer(sim, p)
    truth = [p["right"]["xy"], p["left"]["xy"], p["box"]]
    hand = int(g.integers(4, 130)) if stu else 0
    knocks = {}
    F, S, K, B, C, bad, ph, plans = [], [], [], [], [], [], [], []
    done = 0
    if not stu and g.random() < 0.65:
        for _ in range(int(g.integers(1, 4))):
            v = np.r_[g.normal(0, 0.02, 6).clip(-0.045, 0.045), 0]
            k0 = int(g.integers(4, 125))
            for k in range(k0, k0 + int(g.integers(2, 7))):
                knocks[k] = v
    for k in range(T):
        old = act.copy()
        mine = k < hand
        hit = k in knocks and not mine
        look = not mine or k % 2 == 0
        if look:
            eyes.look(int(seed) * 1000 + k)
            im = np.stack(eyes.see(sim.state))
            q = body.read()
            if not mine:
                F.append([jpg(v) for v in im])
                S.append(q)
                K.append(k)
                B.append(sim.state.body_q.numpy().astype(np.float32).copy())
        if mine and k % 2 == 0:
            plans = [(s, y) for s, y in plans if 5 * k - s < 40] + [(5 * k, stu(im, q))]
        if hit:
            s = slice(0, 7) if te.busy == "right" else slice(7, 14)
            new = old.copy()
            new[s] = old[s] + knocks[k]
            ph.append("KNOCK")
        elif not mine:
            new = te.step(old)
            ph.append(te.phase)
        else:
            ph.append("STUDENT")
        bad.append(mine or hit)
        for m in range(5):
            if mine:  # same blending as closed.py
                t = 5 * k + m
                v, w = [], []
                for s, y in plans:
                    u = (t - s) / 5
                    if u <= CH - 1:
                        i = int(u)
                        f = u - i
                        v.append(y[i] * (1 - f) + y[min(i + 1, CH - 1)] * f)
                        w.append(np.exp(-(t - s) / 15))
                act = np.average(v, 0, w)
                act[[6, 13]] = act[[6, 13]].clip(0, 0.67)
            else:
                act = old + (new - old) * (m + 1) / 5
            C.append(act.copy())
            buf.append(act.copy())
            sim.step(buf.pop(0), mode="joint_position")
        done = done + 1 if not mine and all(a.placed for a in te.a.values()) and ph[-1].endswith("home") else 0
        if done > 22:
            break
        if ph[-1].endswith("stuck") and ph[-25:].count(ph[-1]) == 25:
            break  # a fallen bottle: give up early
    P = {n: [] for n in ("left", "right")}
    for _ in range(50):
        buf.append(act.copy())
        sim.step(buf.pop(0), mode="joint_position")
        sim.sync()
        for n in P:
            P[n].append(np.array(sim[n + "_bottle"].pose, float).copy())
    ok, info = score(P, p)
    bad = np.array(bad)
    keep = [i for i, k in enumerate(K) if not bad[k : k + CH].any()]
    c = [ph[0]] + [
        y for x, y in zip(ph, ph[1:]) if x != y
    ]  # drop pictures whose next 2 s contain a knock or the student
    out = dict(
        seed=seed,
        success=all(ok.values()) and len(keep) > 10,
        sec=len(ph) / 10,
        hand=hand,
        knocks=len(knocks),
        kept=len(keep),
        seen=len(K),
        final=info,
        phases=">".join(c)[-260:],
    )
    sim.close()
    J = [b for i in keep for b in F[i]]
    return out, dict(
        jpg=np.frombuffer(b"".join(J), np.uint8),
        off=np.cumsum([0] + [len(b) for b in J]),
        state=np.array([S[i] for i in keep]),
        clean=np.array(C, np.float32),
        ticks=np.array([5 * K[i] for i in keep]),
        body=np.array([B[i] for i in keep]),
        truth=np.array(sum(map(list, truth), []), np.float32),
        params=json.dumps(p),
    )


if __name__ == "__main__":
    d = Path(sys.argv[1])
    d.mkdir(parents=True, exist_ok=True)
    a, n, st = map(int, sys.argv[2:5])
    stu = None
    if len(sys.argv) > 5:
        from multiprocessing.connection import Client

        c = Client(sys.argv[5], "AF_UNIX")

        def stu(im, q):
            c.send((im, q))
            return c.recv()[0]

    for s in range(a, a + n * st, st):
        if s >= 800000:
            raise SystemExit("test range")
        if (d / f"{s}.npz").exists():
            continue
        t = time.time()
        try:
            o, z = run(s, stu)
            if o["success"]:
                np.savez(d / f"tmp_{s}.npz", **z)
                (d / f"tmp_{s}.npz").rename(d / f"{s}.npz")
        except Exception as x:
            import traceback

            o = dict(seed=s, success=False, error=repr(x)[:200], where=traceback.format_exc().splitlines()[-3][:160])
        o["wall"] = round(time.time() - t, 1)
        print("RES", json.dumps(o), flush=True)
        with open(d / f"log_{a}.jsonl", "a") as f:
            f.write(json.dumps(o) + "\n")
