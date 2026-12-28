"""Pictures that look like the real station: real table, real box, real room behind, soft shadows, camera housings, cables.
Every painted surface is placed by the exact camera geometry, so nothing moves relative to the physics."""

import json, glob, numpy as np, visual
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter, map_coordinates

W, H = visual.W, visual.H
HERE = Path(__file__).resolve().parent
T = 0.75
Z = {k: v.astype(np.float32) for k, v in np.load(HERE / "textures/skins.npz").items()}
Z = {
    k: v if k == "table" else v[6:] for k, v in Z.items()
}  # box pieces only from real scenes 7-19: the green-cap photo and scenes 2-6 are kept for testing
SK = {
    "floor": Z["floor"][:, 24:104, 28:157],
    "right_in": Z["right_in"][:, :, 34:],
    "left_in": Z["left_in"][:, :, 34:],
    "far_in": Z["far_in"][:, :56, 24:96],
    "near_out": Z["near_out"][:, 14:],
}
TAB = Z["table"][0]


def small_real(f):
    i = Image.open(f).convert("RGB")
    a = np.asarray(i.resize((W, round(W * i.height / i.width)), Image.LANCZOS))
    o = (a.shape[0] - H) // 2
    return a[o : o + H].astype(np.float32)


ROOM = [small_real(f) for f in sorted(glob.glob(str(HERE / "textures/room/s*_top.png"))) if int(Path(f).name[1:3]) >= 7]


def tex(t, r, c):
    r = np.clip(r, 0, 1) * (t.shape[0] - 1)
    c = np.clip(c, 0, 1) * (t.shape[1] - 1)
    return np.stack([map_coordinates(t[..., k], [r, c], order=1) for k in range(3)], -1)


_w = np.asarray(
    Image.open(HERE / "textures/wall.png").convert("RGB").resize((W, round(110 * W / 848)), Image.LANCZOS)
).astype(np.float32)[:-2]
for _r in ROOM:
    _r[: len(_w)] = _w  # back wall without anyone's bottles in it
fold = lambda v, a, b: a + np.abs(
    (v - a + (b - a)) % (2 * (b - a)) - (b - a)
)  # mirror at the edge of what the real photo covers
lum = lambda a: a @ np.array([0.3, 0.59, 0.11], np.float32)


class Eyes(visual.Eyes):
    dbg = False
    REAL = 0.7  # share of pictures with the real look; the rest keep wild colours

    def __init__(self, sim, p):
        super().__init__(sim)
        m = self.m
        self.p = p
        self.spec = {c.name: c for c in sim.cameras}
        self.on = False
        self.r.render(sim.state)
        self.panel = {}
        bx, by, yaw = p["box"]
        bx += 0.6
        L, B, Hb = p["box_l"], p["box_w"], p["box_h"]
        ln = p.get("lean", 0.0)  # names are lost here: match by size, then by side
        for i in range(self.m.ngeom):
            z = np.sort(self.m.geom_size[i])
            f = lambda *q: np.abs(z - np.sort(q)).max() < 2e-4
            e = np.array(self.r.mj_data.geom_xpos[i])[:2] - [bx, by]
            if f(L / 2, B / 2 - ln, 0.005):
                self.panel[i] = "floor_panel"
            elif f(0.002, B / 2, Hb / 2 - 0.004):
                self.panel[i] = "far" if e @ [np.cos(yaw), np.sin(yaw)] > 0 else "near"
            elif f(L / 2 - 0.004, 0.002, np.hypot(Hb - 0.008, ln) / 2):
                self.panel[i] = "far_side" if e @ [-np.sin(yaw), np.cos(yaw)] > 0 else "near_side"
        if sorted(self.panel.values()) != ["far", "far_side", "floor_panel", "near", "near_side"]:
            raise RuntimeError(f"box panels not found: {self.panel}")
        cls = {
            n: 2 + k
            for k, n in enumerate(
                sorted(["far", "far_side", "floor_panel", "left_bottle", "near", "near_side", "right_bottle"])
            )
        }
        self.geoms = self.panel
        self.panel = {cls[n]: n for n in self.geoms.values()}
        self.bot = [cls["left_bottle"], cls["right_bottle"]]
        F = self.r.render(sim.state)["top"]
        c, s = np.cos(yaw), np.sin(yaw)
        w = lambda u, v, h: [bx + u * c - v * s, by + u * s + v * c, T + h]  # check the labels against known points
        for n, X in dict(
            floor_panel=w(0, 0, 0.01),
            far=w(L / 2 - 0.004, 0, Hb * 0.6),
            near_side=w(0, -B / 2 + 0.002, Hb),
            far_side=w(0, B / 2 - 0.002, Hb),
            near=w(-L / 2 + 0.002, 0, Hb),
            left_bottle=[p["left"]["xy"][0] + 0.6, p["left"]["xy"][1], T + p["left"]["h"]],
            right_bottle=[p["right"]["xy"][0] + 0.6, p["right"]["xy"][1], T + p["right"]["h"]],
        ).items():
            q = self.proj(0, "top", [X])[0][0].astype(int)
            see = F["seg"][max(q[1] - 2, 0) : q[1] + 3, max(q[0] - 2, 0) : q[0] + 3]
            if (
                n.endswith("bottle") and cls[n] not in see
            ):  # a tall bottle's top can stick out of the overhead picture: look lower down
                b = p[n.split("_")[0]]
                low = self.proj(
                    0, "top", [[b["xy"][0] + 0.6, b["xy"][1], T + b["h"] * f] for f in (0.8, 0.6, 0.4, 0.2)]
                )[0].astype(int)
                see = np.array([F["seg"][r, c_] for c_, r in low if 0 <= r < H and 0 <= c_ < W])
            if cls[n] not in see:
                raise RuntimeError(f"label check failed for {n}: expected {cls[n]}, saw {np.unique(see)} at {q}")
        t = F["seg"] == 1
        self.k = float(np.median(lum(F["rgb"][t].astype(np.float32)))) / (
            255 * float(lum(m.geom_rgba[0, :3]))
        )  # how bright the renderer makes the table

    def look(self, seed=None, real=None):
        super().look(seed)
        self.on = False
        if seed is None and not real:
            return
        g = self.rg = np.random.default_rng([19, 0 if seed is None else seed])
        self.on = g.random() < self.REAL if real is None else real
        if not self.on:
            return
        m = self.m
        m.geom_pos[0] = self.base["geom_pos"][0]
        self.r.mj_data.geom_xpos[0] = m.geom_pos[0]
        m.geom_rgba[0, :3] = np.array([0.70, 0.68, 0.64]) / max(self.k, 0.3)
        b0 = self.base["geom_rgba"]
        pet = [j for j in range(m.ngeom) if abs(b0[j][0] - 0.79) < 0.01 or abs(b0[j][0] - 0.63) < 0.01]
        m.geom_rgba[pet, :3] = g.uniform(0.72, 0.95)
        m.geom_rgba[pet, 3] = g.uniform(0.10, 0.42)  # clear plastic
        for c0 in (
            (0.36, 0.11, 0.12),
            (0.47, 0.09, 0.13),
            (0.84, 0.24, 0.04),
            (0.93, 0.93, 0.93),
            (0.55, 0.29, 0.13),
        ):  # the real bottles keep their hue, only light and shade vary
            ix = [j for j in range(m.ngeom) if np.abs(b0[j][:3] - c0).max() < 0.006]
            m.geom_rgba[ix, :3] = np.clip(np.array(c0) * g.uniform(0.7, 1.3) * (1 + g.normal(0, 0.07, 3)), 0, 1)
        m.geom_rgba[[2, 9], :3] = g.uniform(0.03, 0.5)  # base plates sit behind the black rail on the real table
        dark = [j for j in range(m.ngeom) if b0[j][:3].max() < 0.1]
        m.geom_rgba[dark, :3] = np.clip(g.uniform(0.04, 0.15) + g.normal(0, 0.02, (len(dark), 1)), 0.02, 0.25)
        for i, n in self.geoms.items():
            m.geom_rgba[i, :3] = [0.45, 0.41, 0.33] if n == "floor_panel" else [0.55, 0.42, 0.23]
        self.edge = g.uniform(-0.03, 0.09)
        self.near = g.uniform(-0.03, 0.02)
        self.s = dict(
            tab=(g.uniform(-0.06, 0.06), g.uniform(-0.08, 0.08), g.random() < 0.5),
            k={k: int(g.integers(len(v))) for k, v in SK.items()},
            room=int(g.integers(len(ROOM))),
        )
        self.gain = g.uniform(0.72, 1.12) * (1 + g.normal(0, 0.035, 3))
        self.sh = g.uniform(0.5, 1.0)
        self.dim = g.uniform(0.55, 1.12, 2)
        self.pet = g.uniform(0.12, 0.65) if g.random() < 0.85 else 0.9
        self.card = g.uniform(0.8, 1.15) * (1 + g.normal(0, 0.03, 3))

    def rays(self, i, k):
        c, d = self.spec[k], self.r.mj_data
        C = np.array(d.cam_xpos[i])
        M = np.array(d.cam_xmat[i]).reshape(3, 3)
        u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        return C, M, (np.stack([(u - c.cx) / c.fx, -(v - c.cy) / c.fy, -np.ones_like(u)], -1) @ M.T).astype(np.float32)

    def proj(self, i, k, X):
        c, d = self.spec[k], self.r.mj_data
        q = (np.asarray(X) - d.cam_xpos[i]) @ np.array(d.cam_xmat[i]).reshape(3, 3)
        return np.stack([c.fx * q[:, 0] / -q[:, 2] + c.cx, c.fy * q[:, 1] / q[:, 2] + c.cy], 1), -q[:, 2]

    def see(self, state):
        if not self.on:
            return super().see(state)
        F = self.r.render(state)
        g = self.rg
        out = []
        bx, by, yaw = self.p["box"]
        bx += 0.6
        cs, sn = np.cos(yaw), np.sin(yaw)
        L, B, Hb = self.p["box_l"], self.p["box_w"], self.p["box_h"]
        for i, k in enumerate(visual.VIEWS):
            a = F[k]["rgb"].astype(np.float32)
            sg = F[k]["seg"]
            C, M, D = self.rays(i, k)
            y = a.copy()
            far = 0.82 + self.edge
            close = 0.30 + self.near  # real table edges, measured in the overhead photo: 0.818 and 0.299 m
            shade = np.ones((H, W), np.float32)
            la = lum(a)

            def soft(mask, s):  # shadows and light from the renderer, softened like the real room lights
                ref = np.percentile(la[mask], 90)
                r = np.where(mask, la / max(ref, 1), 1.0)
                w = mask.astype(np.float32)
                return ((gaussian_filter(r * w, s) + 0.02) / (gaussian_filter(w, s) + 0.02)).clip(0.3, 1.1)

            back = sg <= 1
            t = (T - C[2]) / np.where(D[..., 2] < -1e-4, D[..., 2], -1e-4)
            X = C[0] + t * D[..., 0]
            Y = C[1] + t * D[..., 1]
            bot = np.isin(sg, self.bot)
            under = y.copy()
            tab = (back | bot) & (D[..., 2] < -1e-3) & (X < far) & (X > close)
            if tab.any():
                dx, dy, fl = self.s["tab"]
                Yt = -Y if fl else Y
                q = tex(
                    TAB, (fold(Yt[tab] + dy, -0.50, 0.50) + 0.8) / 1.6, (fold(X[tab] + dx, 0.33, 0.80) - 0.10) / 1.06
                )
                under[tab] = (
                    q * (1 - self.sh * (1 - soft(sg == 1, 3 if i else 2)[tab]))[:, None] if (sg == 1).any() else q
                )
                y[tab & back] = under[tab & back]
            room = (back | bot) & ~tab
            if i == 0:
                R = ROOM[self.s["room"]]
                up = np.arange(H)[:, None] < H / 2
                first = 38
                cut = int(np.argmax(tab.any(1))) if tab.any() else 38
                rows = np.where(up[:, 0], np.clip(np.arange(H) + first - cut - 1, 0, first - 2), np.arange(H))
                rm = R[rows]
            else:
                base = np.array([150, 154, 164], np.float32) * g.uniform(0.5, 1.25)
                lo = g.normal(0, 14, (3, 4, 1))
                rm = base + np.stack(
                    [np.asarray(Image.fromarray(lo[..., 0].astype(np.float32)).resize((W, H), 3))] * 3, -1
                )
                if g.random() < 0.7:
                    rm = self.clutter(rm.clip(0, 255).astype(np.uint8)).astype(np.float32)
            under[room] = rm[room]
            y[room & back] = rm[room & back]
            for j, n in self.panel.items():
                m = sg == j
                if not m.any():
                    continue
                if n == "floor_panel":
                    P0, N = np.array([bx, by, T + 0.010]), np.array([0, 0, 1.0])
                elif n.endswith("_side"):
                    s = 1 if n.startswith("far") else -1
                    P0 = np.array([bx, by, T + Hb]) + np.array([-sn, cs, 0]) * s * B / 2
                    ln = self.p.get("lean", 0.0)
                    N = np.array([-sn * s, cs * s, -ln / (Hb - 0.008)])
                    N /= np.linalg.norm(N)
                else:
                    s = 1 if n == "far" else -1
                    N = np.array([cs, sn, 0]) * s
                    P0 = np.array([bx, by, T]) + N * L / 2
                dm = D[m]
                den = dm @ N
                den = np.where(abs(den) < 1e-5, 1e-5, den)
                X3 = C + (((P0 - C) @ N) / den)[:, None] * dm
                e = X3 - [bx, by, T]
                u, v, h = e[:, 0] * cs + e[:, 1] * sn, e[:, 1] * cs - e[:, 0] * sn, e[:, 2]
                inside = (C - P0) @ N < 0
                pick = lambda q: SK[q][self.s["k"][q]]
                hh = 1 - h / Hb
                if n == "floor_panel":
                    q = tex(pick("floor"), v / (B - 2 * self.p.get("lean", 0.0)) + 0.5, u / L + 0.5)
                elif n.endswith("_side"):
                    q = tex(pick("left_in" if s > 0 else "right_in") if inside else pick("near_out"), hh, u / L + 0.5)
                else:
                    q = tex(pick("far_in") if inside else pick("near_out"), hh, v / B + 0.5)
                y[m] = q * self.card * (0.35 + 0.65 * soft(m, 5)[m])[:, None]
            if bot.any():  # clear plastic: show the painted scene through it
                x = a[bot]
                mx, mn = x.max(1), x.min(1)
                clear = (
                    ((mx - mn) < 0.22 * mx + 12)
                    & np.isin(
                        sg[bot],
                        [c for c, n in zip(self.bot, ("left", "right")) if self.p[n].get("kind", "green") == "green"],
                    )
                )[:, None]
                al = np.clip(
                    self.pet + 0.10 * gaussian_filter(g.normal(size=(H, W)), 1.2)[bot][:, None] * 2.5, 0.08, 0.9
                )
                y[bot] = np.where(clear, under[bot] * (1 - al) * 0.93 + x * 0.72 * al, x * 0.85)
            arm = sg == 9
            y[arm] = y[arm] * g.uniform(0.85, 1.25) + g.uniform(0, 14)
            im = Image.fromarray(y.clip(0, 255).astype(np.uint8))
            d = ImageDraw.Draw(im)
            if i == 0:
                self.extras(d, sg, g)
            y = np.asarray(im).astype(np.float32)
            y = gaussian_filter(y, (g.uniform(0.25, 0.75),) * 2 + (0,))
            f = np.asarray(Image.fromarray(g.uniform(-1, 1, (3, 4)).astype(np.float32)).resize((W, H), 3))[..., None]
            v = (1 + g.uniform(0, 0.16) * f) * self.gain * (self.dim[i - 1] if i else 1)
            y = 255 * (np.clip(y * v / 255, 0, 1) ** g.uniform(0.85, 1.2))
            y += g.normal(0, g.uniform(0.3, 2.0), y.shape)
            out.append(y.clip(0, 255).astype(np.uint8))
        return out

    def extras(self, d, sg, g):
        """Seen from above: silver wrist-camera housings, their cables, small green lights."""
        dt = self.r.mj_data
        for i in (1, 2):
            C = np.array(dt.cam_xpos[i])
            M = np.array(dt.cam_xmat[i]).reshape(3, 3)
            K = np.array([[x, y, z] for x in (-0.021, 0.021) for y in (-0.008, 0.008) for z in (0.0, 0.018)])
            q, dep = self.proj(0, "top", C + K @ M.T)
            q = q + g.normal(0, 3, 2)
            if g.random() < 0.25 or (dep < 0.1).any() or not (-40 < q[:, 0].mean() < W + 40):
                continue
            from scipy.spatial import ConvexHull

            h = q[ConvexHull(q).vertices]
            c = int(g.uniform(120, 215))
            d.polygon([tuple(x) for x in h], fill=(c, c, min(255, c + 4)))
            o = q.mean(0)
            if g.random() < 0.7:
                d.ellipse([*(o - 1.2), *(o + 1.2)], fill=(20, 110, 80))
            s = -1 if i == 1 else 1
            e = np.array([[42, 168], [282, 168]][i - 1]) + g.normal(0, 9, 2)
            mid = (o + e) / 2 + [-s * g.uniform(4, 26), g.uniform(-8, 12)]
            t = np.linspace(0, 1, 24)[:, None]
            b = (1 - t) ** 2 * o + 2 * t * (1 - t) * mid + t * t * e
            d.line([tuple(x) for x in b], fill=(int(g.uniform(12, 45)),) * 3, width=int(g.integers(1, 4)))
        dark = np.argwhere(sg == 9)
        dark = dark[dark[:, 0] > 70]
        for _ in range(int(g.integers(0, 5))):
            if len(dark):
                r, c = dark[g.integers(len(dark))]
                d.ellipse([c - 1, r - 1, c + 1, r + 1], fill=(60, 255, 130))
