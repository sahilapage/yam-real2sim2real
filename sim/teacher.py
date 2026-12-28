"""Bottle-packing teacher. Sees true positions, uses no human demonstration. Decides from the current state only, so it can take over at any moment."""

import os, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

LO, HI = np.array([-2.617, 0, 0, -1.692, -1.570, -2.094]), np.array([3.141, 3.665, 3.141, 1.570, 1.570, 2.094])
STROKE, T = 0.094, 0.75
SQUEEZE = float(os.environ.get("SQUEEZE", 1.5)) / 1000
Z = np.array([0, 0, 1.0])


def frame(app, close):
    y = close - app * (close @ app)
    y /= np.linalg.norm(y)
    return R.from_matrix(np.c_[np.cross(y, app), y, app])


def cap(v, m):
    n = np.linalg.norm(v)
    return v * min(1, m / max(n, 1e-9))


class Arm:
    BACK, IN = 0.09, 0.008

    def __init__(self, sim, p, side):
        self.sim, self.p, self.side, self.b = sim, p, side, p[side]
        self.ik, self.arm = sim.arm(side), sim.handles.arm(side)
        self.ix = list(self.arm.arm_coords)
        self.home = np.array(self.arm.home_q, float)[:6]
        self.phase = "home"
        self.plan = None
        self.around = False
        self.n = 0
        self.sag = np.zeros(3)
        self.last = None
        self.spot = None
        s = 1 if side == "left" else -1
        self.base = np.array([0.2525, s * 0.305])
        x, y, a = p["box"]
        self.box = np.array([x + 0.6, y])
        self.ca, self.sa = np.cos(a), np.sin(a)
        u = -s * 0.0625
        self.slot = self.box + [u * self.ca, u * self.sa]
        self.neck = self.b.get("neck", self.b["h"] * 168.5 / 192)
        self.clr = 0.036 if self.b.get("kind", "green") == "green" else 0.024
        self.open = max(0.0, 1 - (self.b["collar"] + 0.045) / STROKE)
        self.shut = 1 - (self.b["collar"] - SQUEEZE) / STROKE

    def fk(self, j):
        q = self.q.copy()
        q[self.ix] = j
        a, b = self.ik.fk_ee(q)
        return np.array(a, float), R.from_quat(np.array(b, float))

    def solve(self, j0, pos, rot, stay=0.0):
        f = lambda x: np.r_[
            (lambda a, b: np.r_[a - pos, 0.1 * (rot.inv() * b).as_rotvec()])(*self.fk(x)), stay * (x - j0)
        ]
        s = least_squares(f, np.clip(j0, LO + 1e-4, HI - 1e-4), bounds=(LO, HI), max_nfev=25)
        return s.x, np.linalg.norm(s.fun)

    def look(self):
        self.q = self.sim.state.joint_q.numpy().astype(float)
        po = np.array(self.sim[self.side + "_bottle"].pose, float)
        self.o, self.Ro = po[:3], R.from_quat(po[3:7])
        self.up = self.Ro.apply(Z)
        self.bottom = self.o - self.up * self.b["h"] / 2
        self.grip = self.bottom + self.up * self.neck
        self.width = float(np.abs(self.q[[self.ix[-1] + 1, self.ix[-1] + 2]]).sum())
        d = self.o[:2] - self.box
        self.u, self.v = d[0] * self.ca + d[1] * self.sa, d[1] * self.ca - d[0] * self.sa
        s = 1 if self.side == "left" else -1
        self.inbox = abs(self.u) < self.p["box_l"] / 2 - 0.02 and abs(self.v) < self.p["box_w"] / 2 - 0.02
        self.placed = self.inbox and -s * self.u > 0.02 and self.up[2] > 0.995 and self.bottom[2] < T + 0.010 + 0.007

    def grasp(self, j):
        g0 = self.grip
        f = g0[:2] - self.base
        h0 = np.arctan2(f[1], f[0])
        out = []
        good = False
        for tilt in (1.0, 0.85, 1.15, 1.3, 0.7, 1.45):  # 0 = straight down; people came in at about 1.05
            for dh in (0, 0.25, -0.25, 0.5, -0.5):
                fw = np.array([np.cos(h0 + dh), np.sin(h0 + dh), 0])
                app = fw * np.sin(tilt) - Z * np.cos(tilt)
                g = g0 + self.IN * fw
                for sg in (1, -1):
                    r = frame(app, sg * np.cross(Z, fw))
                    jp, e1 = self.solve(j, g - self.BACK * app, r)
                    jg, e2 = self.solve(jp, g, r)
                    if e1 > 2e-3 or e2 > 2e-3:
                        continue
                    hi = T + self.p["box_h"] + self.clr + 0.008 + self.neck
                    e3 = 9.0  # must also reach high enough to pass over the box wall, here and above the slot
                    e4 = self.solve(jg, np.r_[g0[:2], hi], r)[1]
                    for a in (0, 0.3, -0.3, 0.6, -0.6):
                        q = R.from_euler("z", a) * r
                        ju, eu = self.solve(jg, np.r_[self.slot, hi], q)
                        e3 = min(e3, max(eu, e4, self.solve(ju, np.r_[self.slot, T + 0.012 + self.neck], q)[1]))
                        if e3 < 3e-3:
                            break
                    good = good or e3 < 3e-3
                    out.append(
                        (
                            np.abs(jp - j).max() + 0.5 * abs(dh) + 0.6 * abs(tilt - 1.0) + 40 * max(0, e3 - 3e-3),
                            g - g0,
                            r,
                            app,
                            jp,
                        )
                    )
            if len(out) >= 2 and good:
                break
        return min(out, key=lambda x: x[0]) if out else None

    def place(self, j, rc, rel, ut, clear, floor):
        """Turn of the held bottle about its own axis for which the arm can reach the slot both high and low."""
        up = rc.apply(ut)
        base = (
            R.from_rotvec(
                np.cross(up, Z) / max(np.linalg.norm(np.cross(up, Z)), 1e-9) * np.arccos(np.clip(up[2], -1, 1))
            )
            * rc
        )
        out = []
        for w in (0, 0.25, -0.25, 0.5, -0.5, 0.8, -0.8, 1.1, -1.1):
            q = R.from_euler("z", w) * base
            o = q.apply(rel)
            jh, e1 = self.solve(j, np.r_[self.slot, clear + self.neck] - o, q)
            jl, e2 = self.solve(jh, np.r_[self.slot, floor + self.neck] - o, q)
            room = min((jl - LO).min(), (HI - jl).min(), (jh - LO).min(), (HI - jh).min())
            out.append(
                (
                    300 * max(0, max(e1, e2) - 2e-3) + abs(w) + 0.5 * np.abs(jh - j).max() + 3 * max(0, 0.08 - room),
                    q,
                    jh,
                    rel.copy(),
                    jl,
                )
            )
            if w == 0 and out[0][0] < 0.5:
                break
        return min(out, key=lambda x: x[0])

    def go_home(self, act, slow=0.10):
        self.phase = "home"
        d = self.home - act[:6]
        return np.r_[act[:6] + d * min(1, slow / max(np.abs(d).max(), 1e-9)), max(0.0, act[6] - 0.12)]

    def step(self, act):
        """act: this arm's last command (6 joints + gripper). Returns the next one, 0.1 s ahead."""
        self.look()
        j = act[:6].copy()
        b, p = self.b, self.p
        with self.ik.host_fk():
            t, rt = self.fk(self.q[self.ix])
            tc, rc = self.fk(j)
            app = rt.apply(Z)
            rel = rt.inv().apply(self.grip - t)
            up2 = self.bottom[2] > T + 0.02 and not self.inbox
            near = np.linalg.norm(rel) < (0.065 if up2 else 0.045) and abs(rel[1]) < (0.03 if up2 else 0.02)
            closed = act[6] > self.shut - 0.03
            held = closed and near and self.width > b["notch"] - 0.006
            if self.placed:  # let go, leave straight up, then home
                if np.linalg.norm(self.grip - t) < 0.14 and t[2] < T + 0.012 + b["h"] + 0.06:
                    if act[6] > self.open + 0.02 or self.width < b["collar"] + 0.012:
                        self.phase = "release"
                        return np.r_[j, max(self.open, act[6] - 0.12)]
                    self.phase = "leave"
                    goal, r, gr = tc + [0, 0, 0.022], rc, self.open
                else:
                    return self.go_home(act)
            elif held:
                # aim from the COMMANDED pose (the arm lags about 0.15 s, so adding measured errors to the command makes it swing); sag is learnt only while nearly still
                self.n += 1
                lag = t - tc
                if self.last is not None and np.linalg.norm(tc - self.last) < 0.005:
                    self.sag = self.sag + 0.25 * (cap(lag, 0.02) - self.sag)
                self.last = tc.copy()
                ut = rt.inv().apply(self.up)
                gc = tc + self.sag + rc.apply(rel)
                floor = T + 0.010
                clear = T + p["box_h"] + self.clr
                far = np.linalg.norm(self.slot - self.grip[:2])
                low = clear - self.bottom[2]
                q = self.grip[:2] - self.box
                qu, qv = q[0] * self.ca + q[1] * self.sa, q[1] * self.ca - q[0] * self.sa
                edge = np.hypot(max(abs(qu) - p["box_l"] / 2, 0), max(abs(qv) - p["box_w"] / 2, 0))

                if self.spot is None or np.linalg.norm(self.spot[3] - rel) > 0.010:
                    self.spot = self.place(j, rc, rel, ut, clear, floor)
                qt = self.spot[1]
                qt = R.from_rotvec(np.cross(qt.apply(ut), Z)) * qt
                turn = (qt * rc.inv()).as_rotvec()
                if low > 0.012 and edge < 0.06:
                    turn = np.cross(rc.apply(ut), Z)  # beside or inside the box: only stand it up, do not turn it yet
                r = R.from_rotvec(cap(turn, 0.12)) * rc
                gr = min(self.shut, act[6] + 0.12)
                d = self.slot - gc[:2]
                hc = gc[2] - self.neck
                mv = np.zeros(3)
                if (far > 0.012 or np.linalg.norm(turn) > 0.12) and not (far < 0.03 and self.phase == "lower"):
                    self.phase = "lift" if low > 0.006 else "carry"
                    mv[2] = np.clip(clear + 0.006 - hc, -0.01, min(0.03, 0.006 * self.n))
                    if low < 0.012 or edge > 0.06 + 0.5 * max(low, 0):
                        mv[:2] = cap(d, min(0.035, 0.006 * self.n))
                elif low < 0.03 and np.abs(j - self.spot[2]).max() > 0.30 and self.phase != "lower":
                    self.phase = "line"  # right place, other arm pose: change pose up here, in the clear
                else:
                    self.phase = "lower"
                    mv[:2] = cap(d, 0.008)
                    mv[2] = -np.clip((hc - floor) * 0.7 + 0.003, 0 if hc < floor - 0.010 else 0.003, 0.022)
                    if self.bottom[2] - floor < 0.006:
                        gr = self.open
                        self.phase = "release"
                goal = gc + mv - self.sag - r.apply(rel)
            else:
                self.n = 0
                self.sag = np.zeros(3)
                self.last = None
                self.spot = None
                if self.up[2] < 0.9 or (self.inbox and self.bottom[2] < T + 0.05):
                    if self.up[2] < 0.9:
                        self.phase = "stuck"
                        return (
                            self.go_home(act) if np.linalg.norm(t - self.o) > 0.2 else np.r_[j, max(0, act[6] - 0.12)]
                        )
                if self.plan is None or np.linalg.norm(self.plan[5] - self.grip) > 0.006:
                    self.plan = (*(self.grasp(j) or (None,) * 5), self.grip.copy())
                    self.around = False
                _, off, r, ap, jp, _ = self.plan
                if off is None:
                    self.phase = "stuck"
                    return act.copy()
                g = self.grip + off
                e = tc - g
                along = -(e @ ap)
                side = np.linalg.norm(e + along * ap)
                turn = (r.inv() * rc).magnitude()
                v = g - t
                va = v @ ap
                vs = np.linalg.norm(v - va * ap)
                wide = self.open
                closing = act[6] > wide + 0.05
                if (
                    vs < (0.016 if closing else 0.005)
                    and abs(va) < (0.022 if closing else 0.008)
                    and turn < (0.3 if closing else 0.12)
                ):
                    self.phase, goal, gr = "close", tc + (0 if closing else 0.3) * v, min(self.shut, act[6] + 0.12)
                elif turn < 0.12 and (
                    vs < 0.016
                    and abs(va) < 0.022
                    and along < 0.02
                    or side < 0.035
                    and abs(along) < 0.035
                    and vs < 0.035
                    and abs(va) < 0.03
                    and (side > 0.002 or along < 0.002)
                ):
                    self.phase = "settle"
                    goal = g + cap(tc + 0.5 * v - g, 0.03)
                    gr = wide
                    if np.linalg.norm(goal - g) > 0.029 and vs < 0.010:
                        self.phase, gr = "close", min(self.shut, act[6] + 0.12)
                elif side < 0.006 and turn < 0.08 and along < self.BACK + 0.02:
                    self.phase, goal, gr = "in", g - (along - np.clip(along, -0.012, 0.018)) * ap, wide
                elif along < self.BACK - 0.03 and np.linalg.norm(tc[:2] - g[:2]) < 0.10 and tc[2] < g[2] + 0.05:
                    self.phase, goal, gr = (
                        "back",
                        tc - 0.025 * rc.apply(Z),
                        wide,
                    )  # retreat without sweeping the bottle over
                else:
                    self.phase = "reach"
                    pre = g - self.BACK * ap
                    goal, gr = tc + cap(pre - tc, 0.035), wide
            rn = rc * R.from_rotvec(cap((rc.inv() * r).as_rotvec(), 0.16))
            if self.phase == "lower":  # follow the planned arm pose down, so the wrist cannot flip between two answers
                f = np.clip((clear - hc) / (clear - floor), 0, 1)
                jn = self.spot[2] + f * (self.spot[4] - self.spot[2])
                x, err = self.solve(jn, goal, rn, 0.006)
            else:
                x, err = self.solve(
                    j, goal, rn, 0.006
                )  # the small pull towards the present pose stops jumps to another arm pose
            if self.phase == "reach":
                if err > 0.006:
                    self.around = True
                if self.around:
                    x = j + (jp - j) * min(1, 0.13 / max(np.abs(jp - j).max(), 1e-6))
                    if np.abs(jp - j).max() < 0.02:
                        self.around = False
            if self.phase == "carry" and err > 0.006 and self.spot:
                x = j + (self.spot[2] - j) * min(
                    1, 0.10 / max(np.abs(self.spot[2] - j).max(), 1e-6)
                )  # straight line in joint angles when the hand cannot follow
            if self.phase == "line":
                x = self.spot[2]
            m = 0.10 if self.phase == "line" else 0.18
            x = j + (x - j) * min(1, m / max(np.abs(x - j).max(), 1e-9))
        return np.r_[x, gr]


class Packer:
    """Both arms, right first. The other arm waits at home."""

    def __init__(self, sim, p):
        self.sim = sim
        self.a = {s: Arm(sim, p, s) for s in ("right", "left")}

    def step(self, act):
        self.sim.sync()
        out = act.copy()
        S = dict(right=slice(0, 7), left=slice(7, 14))
        for a in self.a.values():
            a.look()
        r = self.a["right"]
        busy = not r.placed or np.abs(act[:6] - r.home).max() > 0.45
        self.busy = "right" if busy else "left"
        o = "left" if busy else "right"
        out[S[self.busy]] = self.a[self.busy].step(act[S[self.busy]])
        if self.a[o].placed or np.linalg.norm(self.a[o].grip - self.a[o].fk_now()) > 0.12:
            out[S[o]] = self.a[o].go_home(act[S[o]])
        self.phase = self.busy[0].upper() + ":" + self.a[self.busy].phase
        return out


def _now(self):
    with self.ik.host_fk():
        return self.fk(self.q[self.ix])[0]


Arm.fk_now = _now
