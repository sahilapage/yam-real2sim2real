"""Small camera views for the policy, with a new random look (colours, light, camera pose, clutter) for every picture."""

import numpy as np
from dataclasses import replace
from scipy.spatial.transform import Rotation as R
import cameras, world
from PIL import Image, ImageDraw, ImageFilter

W, H = 320, 180
VIEWS = ("top", "left_wrist", "right_wrist")


def small():
    out = []
    for k in VIEWS:
        c = cameras.cams()[k]
        s = W / c.width
        out.append(
            replace(c, width=W, height=H, fx=c.fx * s, fy=c.fy * s, cx=c.cx * s, cy=c.cy * s - (c.height * s - H) / 2)
        )
    return out


class Eyes:
    def __init__(self, sim):
        by = {c.name: c for c in sim.cameras}
        self.r = sim.make_renderer("gl", cameras=[by[k] for k in VIEWS], channels=["rgb", "seg"], shadows=True)
        self.m = self.r.mj_model
        m = self.m
        C = world.CAL
        for i, k in enumerate(("top", "Lcam", "Rcam")):  # camera corrections, in each camera's own axes
            r0 = R.from_quat(m.cam_quat[i][[1, 2, 3, 0]])
            d = np.array([C[f"{k}_{a}"] for a in "xyz"])
            m.cam_pos[i] += d if i == 0 else r0.apply(d)
            m.cam_quat[i] = (r0 * R.from_rotvec([C[f"{k}_r{a}"] for a in "xyz"])).as_quat()[[3, 0, 1, 2]]
        self.base = {
            k: getattr(m, k).copy()
            for k in (
                "geom_rgba",
                "light_dir",
                "light_diffuse",
                "cam_pos",
                "cam_quat",
                "mat_rgba",
                "geom_size",
                "geom_pos",
            )
        }
        self.head = (m.vis.headlight.ambient.copy(), m.vis.headlight.diffuse.copy())
        self.bg = None
        self.post = None

    def names(self):
        import mujoco as mj

        m = self.m
        return [
            (
                i,
                mj.mj_id2name(m, 5, i),
                mj.mj_id2name(m, 1, int(m.geom_bodyid[i])),
                m.geom_rgba[i].round(2).tolist(),
                int(m.geom_matid[i]),
            )
            for i in range(m.ngeom)
        ]

    def look(self, seed=None):
        m = self.m
        for k, v in self.base.items():
            getattr(m, k)[:] = v
        self.bg = None
        self.post = None
        self.r.mj_data.geom_xpos[0] = m.geom_pos[0]
        if seed is None:
            return
        g = np.random.default_rng([7, seed])
        rgba = m.geom_rgba
        # recolour each distinct surface colour together; the table leans to the real cream-white one
        keys = [tuple(c) for c in self.base["geom_rgba"].round(3)]
        for c in set(keys):
            ix = [i for i, k in enumerate(keys) if k == c]
            col = np.array(c[:3])
            dark = col.max() < 0.2
            new = col * g.uniform(0.7, 1.3) + g.normal(0, 0.02 if dark else 0.05, 3)
            rgba[ix, :3] = np.clip(new, 0, 1)
        for i in self.table:
            rgba[i, :3] = np.clip(g.uniform(0.45, 0.95) * (1 + g.normal(0, 0.06, 3)), 0, 1)
        pet = [i for i, k in enumerate(keys) if abs(k[0] - 0.79) < 0.01 or abs(k[0] - 0.63) < 0.01]
        rgba[pet, 3] = g.uniform(0.03, 0.45) if g.random() < 0.75 else 1.0  # clear plastic
        # the table edge must say nothing about where things are: slide the table under the scene in every picture
        m.geom_pos[0] = self.base["geom_pos"][0] + [g.uniform(-0.13, 0.16), g.uniform(-0.25, 0.25), 0]
        self.r.mj_data.geom_xpos[0] = m.geom_pos[0]
        if m.nlight:
            for i in range(m.nlight):
                d = np.array([g.normal(0, 0.5), g.normal(0, 0.5), -1.0])
                m.light_dir[i] = d / np.linalg.norm(d)
                m.light_diffuse[i] = self.base["light_diffuse"][i] * g.uniform(0.4, 1.5) * (1 + g.normal(0, 0.05, 3))
        m.vis.headlight.ambient[:] = self.head[0] * g.uniform(0.6, 1.7)
        m.vis.headlight.diffuse[:] = self.head[1] * g.uniform(0.6, 1.4)
        for i in range(m.ncam):
            a, b = (0.012, 1.2) if i == 0 else (0.004, 1.2)
            m.cam_pos[i] = self.base["cam_pos"][i] + g.normal(0, a, 3).clip(-2 * a, 2 * a)
            q = self.base["cam_quat"][i]
            r = R.from_quat(q[[1, 2, 3, 0]]) * R.from_rotvec(np.radians(g.normal(0, b, 3).clip(-2 * b, 2 * b)))
            m.cam_quat[i] = r.as_quat()[[3, 0, 1, 2]]
        self.g = g
        self.wide = g.random() < 0.75
        self.far = int(g.integers(0, 22))
        lo = g.uniform(0, 255, (4, 5, 3)).astype(np.float32)  # random room behind the table
        self.bg = [
            np.asarray(
                Image.fromarray(
                    (g.uniform(0.2, 1) * lo * g.uniform(0.3, 1) + g.uniform(0, 120)).clip(0, 255).astype(np.uint8)
                ).resize((W, H), 3)
            )
            for _ in VIEWS
        ]
        self.bg = [self.clutter(b) for b in self.bg]

    def clutter(self, b):
        g = self.g
        im = Image.fromarray(b)
        d = ImageDraw.Draw(im)
        for _ in range(g.integers(0, 9)):
            x, y = g.uniform(-20, W), g.uniform(-20, H)
            w, h = g.uniform(8, 130, 2)
            c = tuple(int(v) for v in (g.uniform(0, 255, 3) if g.random() < 0.5 else np.full(3, g.uniform(0, 255))))
            (d.rectangle if g.random() < 0.6 else d.ellipse)([x, y, x + w, y + h], fill=c)
        return np.asarray(im.filter(ImageFilter.GaussianBlur(g.uniform(0, 1.5))))

    def room_light(self, a):
        g = self.g
        f = np.asarray(
            Image.fromarray(g.uniform(0, 1, (g.integers(2, 6), g.integers(2, 8))).astype(np.float32)).resize((W, H), 3)
        )
        k = g.uniform(0, 0.5)
        a = a * (1 - k * f[..., None])  # soft shadows
        im = Image.fromarray(a.clip(0, 255).astype(np.uint8))
        if g.random() < 0.35:  # a cable across the view
            p = np.cumsum(np.r_[[[g.uniform(0, W), g.uniform(H * 0.3, H)]], g.normal(0, 28, (5, 2))], 0)
            t = np.linspace(0, 1, 40)[:, None]
            q = sum(
                c * n
                for c, n in zip(
                    p,
                    [
                        (1 - t) ** 5,
                        5 * t * (1 - t) ** 4,
                        10 * t**2 * (1 - t) ** 3,
                        10 * t**3 * (1 - t) ** 2,
                        5 * t**4 * (1 - t),
                        t**5,
                    ],
                )
            )
            ImageDraw.Draw(im).line(
                [tuple(x) for x in q], fill=(int(g.uniform(0, 70)),) * 3, width=int(g.integers(2, 5))
            )
        return np.asarray(im)

    table = (0,)

    def see(self, state):
        F = self.r.render(state)
        out = []
        for i, k in enumerate(VIEWS):
            a = F[k]["rgb"]
            if self.bg is not None:
                sg = F[k]["seg"]
                room = sg == 0
                tab = sg == 1
                b = self.bg[i]
                if i == 0 and tab.any():  # the real table fills the overhead view; its far edge varies
                    rows = np.arange(H)[:, None]
                    col = a[tab].mean(0)
                    first = int(np.argmax(tab.any(1)))
                    if self.wide:
                        b = np.where((rows > first)[..., None], col, b)
                        room = room | (tab & (rows < first + self.far))
                        b = np.where((rows < first + self.far)[..., None], self.bg[i], b)
                a = np.where(room[..., None], b, a).astype(np.uint8)
            out.append(a if self.bg is None else self.room_light(a))
        return out

    bgmax = 0
