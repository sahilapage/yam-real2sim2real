"""Policy server on a private local socket. usage: serve.py ckpt socket_path"""

import sys, threading, torch, numpy as np
from multiprocessing.connection import Listener
from policy import *

DEV = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(sys.argv[1], map_location=DEV)
net = Policy().to(DEV).eval()
net.load_state_dict(ck["net"])
lock = threading.Lock()


def talk(c):
    try:
        while True:
            im, q = c.recv()
            with lock, torch.no_grad(), torch.autocast(DEV, torch.bfloat16):
                y, a = net(
                    torch.from_numpy(im).to(DEV).permute(0, 3, 1, 2)[None].float() / 255,
                    torch.from_numpy(q).to(DEV)[None].float(),
                )
                r = (y[0].float().cpu().numpy(), (a[0].float() * net.ts + net.tm).cpu().numpy())
            c.send(r)
    except (EOFError, ConnectionResetError):
        pass


L = Listener(sys.argv[2], "AF_UNIX")
print("serving", ck["step"], flush=True)
while True:
    threading.Thread(target=talk, args=(L.accept(),), daemon=True).start()
