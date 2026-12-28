"""Write the result of fit_arms.py into the sim: joint zeros into the arm model, bases and wrist cameras into station_cal.json.
Run once, on the arm model written by fit_motors.py.

usage: apply_fit.py STATION_DIR FIT.npz
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

SIM = Path(__file__).resolve().parents[1] / "sim"
MODEL = SIM / "assets/i2rt_yam/bimanual.xml"


def add_joint_zeros(xml, side, zeros):
    """Turn each link about its own joint axis by the fitted offset."""
    for j, zero in enumerate(zeros, 1):
        axis = re.search(rf'<joint name="{side}_joint{j}"[^>]*axis="([^"]+)"', xml).group(1)
        axis = np.array(axis.split(), float)
        link = re.search(rf'(<body name="{side}_link{j}"[^>]*quat=")([^"]+)(")', xml)
        w, x, y, z = map(float, link.group(2).split())
        turned = R.from_quat([x, y, z, w]) * R.from_rotvec(axis / np.linalg.norm(axis) * zero)
        x, y, z, w = turned.as_quat()
        xml = xml[: link.start(2)] + " ".join(repr(float(v)) for v in (w, x, y, z)) + xml[link.end(2) :]
    return xml


def main():
    cal = json.loads((Path(sys.argv[1]) / "station_cal.json").read_text())
    fit, xml = np.load(sys.argv[2]), MODEL.read_text()
    for key, side in (("L", "left"), ("R", "right")):
        x = fit[side]
        mount = R.from_rotvec([cal[f"{key}cam_r{a}"] for a in "xyz"])
        shift = np.array([cal[f"{key}cam_{a}"] for a in "xyz"]) + mount.apply(x[15:18])
        turn = (mount * R.from_rotvec(x[12:15])).as_rotvec()
        for i, a in enumerate("xyz"):
            cal[f"{key}cam_{a}"], cal[f"{key}cam_r{a}"] = float(shift[i]), float(turn[i])
            cal[f"{key}fix_{a}"], cal[f"{key}fix_r{a}"] = float(x[i]), float(x[3 + i])
        cal[f"{key}joint_zero"] = x[6:12].tolist()
        xml = add_joint_zeros(xml, side, x[6:12])
    (SIM / "station_cal.json").write_text(json.dumps(cal, indent=1) + "\n")
    MODEL.write_text(xml)


if __name__ == "__main__":
    main()
