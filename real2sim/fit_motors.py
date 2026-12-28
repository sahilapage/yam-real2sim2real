"""Write the calibrated arm model (bimanual.xml) from the stock one.
Gains and torque limits are the robot's own settings. Friction, armature and gravity compensation were fitted so that replayed joint
commands move the sim like the logged real arms: held-out fingertip error 8.1 -> 3.3 mm (median)."""

import re, shutil
from pathlib import Path

d = Path(__file__).resolve().parents[1] / "sim/assets/i2rt_yam"
stock = d / "bimanual_stock.xml"
if not stock.exists():
    shutil.copy2(d / "bimanual.xml", stock)
KP = [80, 80, 80, 40, 10, 10]
KD = [5, 5, 5, 1.5, 1.5, 1.5]  # from the robot's controller settings
ARM = [0.0461, 0.0896, 0.0311, 0.0037, 0.0026, 0.0037]
FR = [1.021, 2.078, 1.666, 0.295, 0.149, 0.180]
GRAV = 0.794  # fitted
TQ = [27, 27, 27, 7, 7, 7]  # from the robot's controller settings
s = stock.read_text()


def sub(tag, name, **kw):
    global s
    m = re.search(rf'<{tag} name="{name}"[^>]*>', s)
    t = m.group(0)
    for k, v in kw.items():
        t, n = re.subn(rf' {k}="[^"]*"', f' {k}="{v}"', t)
        assert n == 1, (name, k)
    s = s[: m.start()] + t + s[m.end() :]


for a in ("left", "right"):
    for i in range(6):
        kw = dict(armature=ARM[i], damping=0.01, frictionloss=FR[i], actuatorfrcrange=f"-{TQ[i]} {TQ[i]}")
        if i == 3:
            kw["range"] = "-1.69297 1.70"  # real joint 4 measured up to 1.658 rad
        sub("joint", f"{a}_joint{i+1}", **kw)
        sub("position", f"act_{a}_joint{i+1}", kp=KP[i], kv=KD[i], forcerange=f"-{TQ[i]} {TQ[i]}")
s, n = re.subn(r'gravcomp="1"', f'gravcomp="{GRAV}"', s)
print("gravcomp bodies", n)
(d / "bimanual.xml").write_text(s)
