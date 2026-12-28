"""Answers "where to next" over HTTP for the robot's own control program. This file never talks to a motor.
The control program (KARMA) sends: left arm then right arm, gripper 1 = open, pictures 848x480 JPEG, 30 actions a second. The policy: right then left, gripper 0 = open, 320x180, 10 steps a second. All conversion happens here.
usage: serve_robot.py ckpt port [logdir]     env HOLD=1: answers "stay where you are" and only writes down what the policy wanted
GET /act health | POST /act next motion | POST /reset new try | POST /hold, /go switch holding on and off while running
"""

import sys, os, io, json, time, base64, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np, torch
from PIL import Image
from policy import *
from wire import pack, unpack

W, H, N, HZ = 320, 180, 6, 30  # N actions per answer = 0.2 s, the same rhythm as in the sim
LO, HI = None, None
ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
HOME = np.array(
    [0.4404, 0.5995, 0.9611, -0.9691, 0.0074, 0.0628, 0, -0.4442, 0.5930, 0.9592, -1.0019, -0.0124, -0.0559, 0],
    np.float32,
)


def picture(a):
    im = Image.open(io.BytesIO(a.tobytes())).convert("RGB") if a.ndim == 1 else Image.fromarray(a)
    h = round(W * im.height / im.width)
    if h < H:
        raise ValueError(f"picture too flat: {im.size}")
    a = np.asarray(im.resize((W, h), Image.LANCZOS))
    o = (h - H) // 2
    return a[o : o + H]


def ours(v):
    v = np.asarray(v, np.float32)
    r = np.r_[v[7:14], v[:7]].copy()
    r[[6, 13]] = 1 - r[[6, 13]]
    return r  # KARMA -> ours


def theirs(v):
    v = np.concatenate([v[:, 7:], v[:, :7]], 1)
    v[:, [6, 13]] = 1 - v[:, [6, 13]]
    return v  # ours -> KARMA


DEV = "cuda" if torch.cuda.is_available() else "cpu"


class Pilot:
    def __init__(self, ckpt, log):
        self.net = Policy().to(DEV).eval()
        self.net.load_state_dict(torch.load(ckpt, map_location=DEV)["net"])
        self.lock = threading.Lock()
        self.hold = os.environ.get("HOLD") == "1"
        self.log = Path(log)
        self.run = None
        self.reset()
        b = np.load(Path(__file__).resolve().parent / "safe_range.npz")
        self.lo, self.hi, self.tlo, self.thi = b["lo"], b["hi"], b["tlo"], b["thi"]
        self.think(np.zeros((3, H, W, 3), np.uint8), HOME)

    def reset(self):
        self.plans = []
        self.t = 0.0
        self.n = 0
        self.run = None
        self.anchor = None
        self.drove = False
        self.bad = ["no picture from the arms yet"]

    def think(self, im, q):
        with torch.no_grad(), torch.autocast(DEV, torch.bfloat16):
            y, a = self.net(
                torch.from_numpy(im).to(DEV).permute(0, 3, 1, 2)[None].float() / 255,
                torch.from_numpy(q).to(DEV)[None].float(),
            )
        return y[0].float().cpu().numpy(), (a[0].float() * self.net.ts + self.net.tm).cpu().numpy()

    def act(self, m):
        t0 = time.time()
        st = np.asarray(m["state"], np.float32)
        if st.shape != (14,) or not np.isfinite(st).all():
            raise ValueError("bad joint state")
        q = ours(st)
        im = np.stack([picture(m[k]) for k in ("top_cam", "left_cam", "right_cam")])
        y, a = self.think(im, q)
        if not self.drove:  # before the first move of a try: is this a situation the brain knows?
            off = np.abs(q - HOME)[ARM].max()
            self.bad = [
                f"{n} at {v*1000:.0f} mm is outside {l*1000:.0f}..{h*1000:.0f}"
                for n, v, l, h in zip(
                    ("right bottle x", "right bottle y", "left bottle x", "left bottle y", "box x", "box y"),
                    a,
                    self.tlo,
                    self.thi,
                )
                if not l <= v <= h
            ]
            if off > 0.25:
                self.bad.append(f"arms are {off:.2f} rad away from the start pose")
            if self.bad and not self.hold:
                raise ValueError("not starting: " + "; ".join(self.bad))
            if self.bad and self.n % 10 == 0:
                print("  note:", "; ".join(self.bad), flush=True)
        if not self.hold:
            self.drove = True
        self.plans = [(s, p) for s, p in self.plans if self.t - s < 0.8 - 1e-6] + [(self.t, y)]
        out = []
        for i in range(N):
            t = self.t + i / HZ
            v, w = [], []
            for s, p in self.plans:  # blend overlapping plans exactly as sim/evaluate.py does
                u = (t - s) * 10
                if u <= CH - 1:
                    j = int(u + 1e-6)
                    f = max(u - j, 0.0)
                    v.append(p[j] * (1 - f) + p[min(j + 1, CH - 1)] * f)
                    w.append(np.exp(-(t - s) * 50 / 15))
            out.append(np.average(v, 0, w))
        want = np.array(out)
        want[:, [6, 13]] = want[:, [6, 13]].clip(0, 0.67)
        r = want.copy()
        r[:, ARM] = r[:, ARM].clip(self.lo[ARM], self.hi[ARM])
        if (
            self.hold
        ):  # one fixed pose for the whole hold: following the measured pose would let sagging arms creep down
            if self.anchor is None:
                self.anchor = q.copy()
                self.anchor[[6, 13]] = self.anchor[[6, 13]].clip(0, 1)
            if np.abs(q - self.anchor)[ARM].max() > 0.15:
                raise ValueError("arms moved while holding")
            r = np.repeat(self.anchor[None], N, 0)
        self.save(m, q, want, r, a, y)
        self.t += N / HZ
        self.n += 1
        return dict(actions=theirs(r).astype(np.float64), dt_ms=1000 * (time.time() - t0))

    def switch(self, hold):
        """Freeze where the arms are, or let the brain drive. Starting a try needs a known scene; carrying on after a freeze does not."""
        if not hold and not self.drove and self.bad:
            print("*** NOT DRIVING:", "; ".join(self.bad), flush=True)
            return
        self.hold = hold
        self.plans = []
        self.anchor = None
        print(
            "*** FROZEN: arms hold still. Type go + Enter to drive." if hold else "*** DRIVING: press Enter to freeze.",
            flush=True,
        )

    def save(self, m, q, want, sent, a, y):
        if self.run is None:
            self.run = self.log / time.strftime("%m%d_%H%M%S")
            self.run.mkdir(parents=True, exist_ok=True)
        for k in ("top_cam", "left_cam", "right_cam"):
            if m[k].ndim == 1:
                (self.run / f"{self.n:04d}_{k}.jpg").write_bytes(m[k].tobytes())
        with open(self.run / "log.jsonl", "a") as f:
            f.write(
                json.dumps(
                    dict(
                        n=self.n,
                        wall=round(time.time(), 3),
                        hold=self.hold,
                        q=q.round(4).tolist(),
                        sees_mm=(a[:6] * 1000).round(1).tolist(),
                        yaw=round(float(a[6]), 3),
                        want=want.round(4).tolist(),
                        sent=sent.round(4).tolist(),
                        plan=y.round(4).tolist(),
                    )
                )
                + "\n"
            )
        if self.n % 5 == 0:
            print(
                f"  {self.n:4d} {'HOLD ' if self.hold else ''}sees right bottle {(a[:2]*1000).round().tolist()} left {(a[2:4]*1000).round().tolist()} box {(a[4:6]*1000).round().tolist()} mm | grippers {want[-1, 6]:.2f} {want[-1, 13]:.2f}",
                flush=True,
            )


if __name__ == "__main__":
    P = Pilot(sys.argv[1], sys.argv[3] if len(sys.argv) > 3 else "real_runs")

    class Web(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def say(self, code, o):
            b = json.dumps(o, default=pack).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self.say(
                200,
                dict(
                    status="ok",
                    norm_tag="yam_dual_molmoact2",
                    state_dim=14,
                    num_cameras=3,
                    brain="yam-real2sim2real",
                    hold=P.hold,
                ),
            )

        def do_POST(self):
            b = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            try:
                with P.lock:
                    if self.path == "/act":
                        return self.say(200, P.act(json.loads(b, object_hook=unpack)))
                    if self.path == "/reset":
                        P.reset()
                        print("new try", flush=True)
                    elif self.path in ("/hold", "/go"):
                        P.switch(self.path == "/hold")
                    else:
                        return self.say(404, dict(status="unknown"))
                    self.say(200, dict(status="ok", hold=P.hold))
            except Exception as e:
                print("REFUSED:", e, flush=True)
                self.say(500, dict(status="error", error=str(e)))

        def log_message(self, *a):
            pass

    def keys():
        for line in sys.stdin:
            w = line.strip().lower()
            with P.lock:
                if w == "go":
                    P.switch(False)
                else:
                    P.switch(True)  # anything else, also a bare Enter, freezes

    if sys.stdin.isatty():
        threading.Thread(target=keys, daemon=True).start()
        print("KEYS: Enter = FREEZE the arms where they are | go + Enter = let the brain drive", flush=True)
    print("ready on port", sys.argv[2], "HOLDING" if P.hold else "driving", flush=True)
    ThreadingHTTPServer(("0.0.0.0", int(sys.argv[2])), Web).serve_forever()
