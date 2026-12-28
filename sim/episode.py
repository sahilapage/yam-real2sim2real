"""Pieces shared by data collection, evaluation and rehearsal: joint readings, start pose, success check."""

import io
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as R


def jpg(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "JPEG", quality=92)
    return b.getvalue()


REST = {
    0: np.array([-0.039, -0.041, -0.075, 0.043, -0.012, -0.052]),
    7: np.array([0.046, -0.040, -0.085, 0.047, 0.003, 0.035]),
}  # spread of the real rest pose, right and left arm


class Body:
    """Joint readings in the action's own convention: right arm 6 + gripper, left arm 6 + gripper (0 open, 1 closed)."""

    def __init__(self, sim):
        self.sim = sim
        self.ix = {a: list(sim.handles.arm(a).arm_coords) for a in ("right", "left")}
        q = sim.state.joint_q.numpy()
        self.open = {a: float(np.abs(q[[i[-1] + 1, i[-1] + 2]]).sum()) for a, i in self.ix.items()}

    def read(self):
        q = self.sim.state.joint_q.numpy()
        return np.concatenate(
            [
                np.r_[q[i], 1 - np.abs(q[[i[-1] + 1, i[-1] + 2]]).sum() / 0.094]
                for i in (self.ix["right"], self.ix["left"])
            ]
        ).astype(np.float32)


def start(sim, act, buf, g):
    """Settle at a slightly random home pose with the grippers mostly open, as on the real station."""
    for o in (0, 7):
        act[o : o + 6] += g.uniform(-0.2, 1.2) * REST[o] + g.normal(0, 0.025, 6).clip(-0.06, 0.06)
        act[o + 6] = 0.0 if g.random() < 0.8 else g.uniform(0, 1)
    buf[:] = [act.copy()]
    for _ in range(50):
        sim.step(act.copy(), mode="joint_position")
    sim.sync()


def score(P, p):
    """Success: each bottle upright, standing on the box floor in its own half, and not moving for the last second."""
    bx, by, yaw = p["box"]
    bx += 0.6
    ok = {}
    info = {}
    for k in P:
        x = P[k][-1]
        dx, dy = x[0] - bx, x[1] - by
        u, v = dx * np.cos(yaw) + dy * np.sin(yaw), dy * np.cos(yaw) - dx * np.sin(yaw)
        up = R.from_quat(x[3:7]).as_matrix()[2, 2]
        dz = x[2] - (0.75 + 0.01 + p[k]["h"] / 2)
        tilt = np.degrees(np.arccos(min(1, up)))
        info[k] = [round(1000 * u), round(1000 * v), round(float(tilt)), round(1000 * dz)]
        ok[k] = bool(
            (u < 0) == (k == "left")
            and abs(u) < p["box_l"] / 2 - 0.02
            and abs(v) < p["box_w"] / 2 - 0.02
            and tilt < 6
            and abs(dz) < 0.008
            and np.ptp(np.array(P[k])[:, :3], 0).max() < 0.002
        )
    return ok, info
