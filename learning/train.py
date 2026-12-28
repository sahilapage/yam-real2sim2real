"""Behaviour cloning of the teacher's joint targets, plus a side task: say where the bottles and the box are.
usage: train.py DATA[,DATA2,...] OUT minutes [batch] [resume.pt]"""

import sys, time, json, math, copy
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from torchvision.io import decode_jpeg
from policy import *

data, out, mins = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
B = int(sys.argv[4]) if len(sys.argv) > 4 else 128
dev = "cuda"
torch.cuda.set_per_process_memory_fraction(0.42)
out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)
fs = sorted(f for d in sys.argv[1].split(",") for f in Path(d).glob("[0-9]*.npz"))
("," in sys.argv[1]) and np.random.default_rng(1).shuffle(fs)
assert all(int(f.stem) < 900000 for f in fs)
E = []


def now(z):
    """Where the bottles are in each picture (right x,y, left x,y) and the box. The start position cannot be seen once a bottle has moved, so asking for it only teaches memorising."""
    b, t = z["body"], z["truth"]
    o = np.repeat(t[None].astype(np.float32), len(b), 0)
    for k, i in ((0, 26), (2, 25)):
        p = b[:, i, :2] - [0.6, 0]
        assert b.shape[1] == 27 and np.abs(p[0] - t[k : k + 2]).max() < 1.0
        o[:, k : k + 2] = p
    return o


for f in fs:
    z = np.load(f)
    c, t = z["clean"], z["ticks"]
    idx = np.minimum(t[:, None] + 5 * np.arange(CH)[None], len(c) - 1)
    E.append((torch.from_numpy(z["jpg"].copy()), z["off"], z["state"], c[idx], now(z)))
val = max(4, len(E) // 20)
tr, va = E[:-val], E[-val:]
pick = lambda S: np.array([(i, j) for i, e in enumerate(S) for j in range(len(e[2]))])
I, V = pick(tr), pick(va)
print(len(tr), "train", len(va), "val episodes", len(I), "frames", flush=True)
torch.hub.load_state_dict_from_url("https://download.pytorch.org/models/resnet18-f37072fd.pth", map_location="cpu")
net = Policy(weights=str(Path(torch.hub.get_dir()) / "checkpoints/resnet18-f37072fd.pth")).to(dev)
S = np.concatenate([e[2] for e in tr])
base = S.copy()
base[:, [6, 13]] = 0
D = np.concatenate([e[3] for e in tr]) - base[:, None]
T = np.concatenate([e[4] for e in tr])
for k, v in dict(
    qm=S.mean(0), qs=S.std(0) + 0.01, dm=D.mean((0, 1)), ds=D.std((0, 1)) + 0.01, tm=T.mean(0), ts=T.std(0) + 0.005
).items():
    getattr(net, k).copy_(torch.as_tensor(v, dtype=torch.float32))
if len(sys.argv) > 5:
    net.load_state_dict(torch.load(sys.argv[5], map_location=dev)["net"])
ema = copy.deepcopy(net).eval()
g = np.random.default_rng(0)


def batch(SS, ix):
    J = [SS[i][0][SS[i][1][3 * j + k] : SS[i][1][3 * j + k + 1]] for i, j in ix for k in range(3)]
    im = torch.stack(decode_jpeg(J, device=dev)).float().div_(255).view(len(ix), 3, 3, 180, 320)
    a = lambda k: torch.from_numpy(np.stack([SS[i][k][j] for i, j in ix])).float().to(dev)
    return im, a(2), a(3), torch.from_numpy(np.stack([SS[i][4][j] for i, j in ix])).float().to(dev)


def aug(x):
    n = len(x)
    x = x.flatten(0, 1)
    m = len(x)
    r = lambda lo, hi: torch.empty(m, 1, 1, 1, device=dev).uniform_(lo, hi)
    x = x * r(0.7, 1.35) + r(-0.1, 0.1)
    mu = x.mean((1, 2, 3), keepdim=True)
    x = (x - mu) * r(0.7, 1.3) + mu
    gr = x.mean(1, keepdim=True)
    x = (x - gr) * r(0.5, 1.4) + gr
    x = x * torch.empty(m, 3, 1, 1, device=dev).uniform_(0.9, 1.1)
    k = torch.rand(m, device=dev) < 0.3
    x[k] = F.avg_pool2d(x[k], 3, 1, 1)
    x = x + torch.randn_like(x) * r(0, 0.04)
    th = torch.zeros(m, 2, 3, device=dev)
    s = torch.empty(m, device=dev).uniform_(0.99, 1.01)
    th[:, 0, 0] = s
    th[:, 1, 1] = s
    th[:, :, 2] = torch.empty(m, 2, device=dev).uniform_(-0.01, 0.01)
    return (
        F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="border", align_corners=False)
        .clamp(0, 1)
        .view(n, 3, 3, 180, 320)
    )


opt = torch.optim.AdamW(
    [
        dict(params=net.cnn.parameters(), lr=5e-5),
        dict(params=[p for n, p in net.named_parameters() if not n.startswith("cnn")], lr=2e-4),
    ],
    weight_decay=1e-4,
    fused=True,
)
LRK = float(__import__("os").environ.get("LRK", 1))
lr0 = [5e-5 * LRK, 2e-4 * LRK]
low = 1e9
best = 1e9
undo = 0
good = None
from concurrent.futures import ThreadPoolExecutor

NT = int(__import__("os").environ.get("NT", 1))
pool = ThreadPoolExecutor(max(NT, 1))
nxt = lambda: batch(tr, I[g.integers(len(I), size=B)])
Q = [pool.submit(nxt) for _ in range(4 if NT else 0)]
t0 = time.time()
step = 0
run = []
bad = 0


def save(tag):
    torch.save(dict(net=ema.state_dict(), step=step, episodes=len(tr)), out / f"{tag}.pt")


while (el := (time.time() - t0) / 60) < mins:
    im, q, y, tt = Q.pop(0).result() if NT else nxt()
    NT and Q.append(pool.submit(nxt))
    f = min(step / 500, 1) * (0.5 * (1 + math.cos(math.pi * el / mins)) * 0.98 + 0.02)
    for gp, l in zip(opt.param_groups, lr0):
        gp["lr"] = l * f
    qn = q + torch.randn_like(q) * 0.006
    x = aug(im)
    with torch.autocast("cuda", torch.bfloat16):
        p, a = net(x, qn)
    e = (p.float() - y).abs() / net.ds
    w = torch.linspace(1.5, 0.5, CH, device=dev)[None, :, None]
    la = (e * w).mean()
    lx = (a.float() - (tt - net.tm) / net.ts).abs().mean()
    loss = la + 0.1 * lx
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    if not torch.isfinite(gn):  # a rare bad step: throw it away, stop only if it keeps happening
        bad += 1
        opt.zero_grad(set_to_none=True)
        print(f"skipped bad step {step} ({bad})", flush=True)
        if bad > 20:
            raise SystemExit("too many bad steps")
        continue
    opt.step()
    step += 1
    run.append((la.item(), lx.item()))
    with torch.no_grad():
        dc = min(0.999, (1 + step) / (10 + step))
        [
            a.lerp_(b, 1 - dc) if a.is_floating_point() else a.copy_(b)
            for a, b in zip(ema.state_dict().values(), net.state_dict().values())
        ]
    if step % 500 == 0:
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            R = []
            X = []
            for c in np.array_split(V[:: max(1, len(V) // 1000)], 8):
                im, q, y, tt = batch(va, c)
                p, a = ema(im, q)
                R.append((p.float() - y).abs()[:, :10, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]].mean().item())
                X.append(((a.float() * net.ts + net.tm - tt).abs()[:, :6].mean(0) * 1000).cpu().numpy())
        now_ = float(np.mean([a for a, _ in run[-500:]]))
        vj = 1000 * np.mean(R)
        if (
            now_ > 1.3 * low and good is not None and undo < 6
        ):  # training blew up: go back to the last good weights and learn half as fast
            undo += 1
            net.load_state_dict(good)
            ema.load_state_dict(good)
            opt.state.clear()
            lr0 = [v / 2 for v in lr0]
            print(f"UNDO {undo} at step {step}: training error {now_:.3f} against {low:.3f} before", flush=True)
        else:
            low = min(low, now_)
            good = {k: v.detach().clone() for k, v in ema.state_dict().items()}
            if vj < best and step >= 1000:
                best = vj
                save("best")
        print(
            json.dumps(
                dict(
                    step=step,
                    min=round(el, 1),
                    train=[round(v, 4) for v in np.mean(run[-500:], 0)],
                    val_joint_mrad=round(1000 * np.mean(R), 2),
                    val_xy_mm=np.mean(X, 0).round(1).tolist(),
                )
            ),
            flush=True,
        )
    if step % 2000 == 0:
        save("last")
save("final")
print("done", step)
