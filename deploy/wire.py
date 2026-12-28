"""Message packing used by the robot's control program (json_numpy format)."""

import base64, numpy as np


def pack(o):
    if isinstance(o, np.ndarray):
        return {
            "__numpy__": base64.b64encode(np.ascontiguousarray(o).tobytes()).decode(),
            "dtype": np.lib.format.dtype_to_descr(o.dtype),
            "shape": list(o.shape),
        }
    raise TypeError(type(o))


def unpack(d):
    return (
        np.frombuffer(base64.b64decode(d["__numpy__"]), np.dtype(d["dtype"])).reshape(d["shape"])
        if "__numpy__" in d
        else d
    )
