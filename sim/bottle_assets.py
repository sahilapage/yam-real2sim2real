"""Build local OBJ assets for RoboSimStudio's rigid body importer.

Profile heights in millimetres. The lower section is a rounded square,
transitioning to a circular neck. Band colours follow the two wrist views.
"""

from math import cos, sin, pi
from pathlib import Path

folder = Path(__file__).resolve().parent / "assets"
N = 64
palette = dict(
    pet=(0.79, 0.83, 0.83),
    foot=(0.63, 0.71, 0.72),
    rim=(0.91, 0.94, 0.92),
    green=(0.02, 0.47, 0.31),
    shadow=(0.01, 0.31, 0.22),
    cream=(0.98, 0.94, 0.80),
    amber=(0.98, 0.55, 0.09),
    leaf=(0.15, 0.38, 0.16),
    sage=(0.62, 0.67, 0.36),
)
# z, half-width, roundness exponent, material from preceding ring
profile = [
    (0, 28, 3, "foot"),
    (2, 30, 3, "foot"),
    (6, 31, 3.2, "pet"),
    (11, 31, 3.2, "pet"),
    (12, 31, 3.2, "cream"),
    (38, 31, 3.2, "amber"),
    (42, 31, 3.2, "leaf"),
    (49, 31, 3.2, "cream"),
    (67, 31, 3.2, "amber"),
    (72, 31, 3.2, "leaf"),
    (74, 31, 3.2, "cream"),
    (91, 31, 3.2, "pet"),
    (112, 30.5, 3.1, "pet"),
    (121, 29, 3, "pet"),
    (128, 26, 2.7, "pet"),
    (137, 20, 2.3, "pet"),
    (144, 17, 2, "pet"),
    (150, 16, 2, "pet"),
    (161, 16, 2, "pet"),
    (162, 18, 2, "rim"),
    (164, 18, 2, "rim"),
    (165, 16, 2, "pet"),
    (169, 16, 2, "pet"),
    (170, 18, 2, "shadow"),
    (173, 18, 2, "green"),
    (174, 18, 2, "shadow"),
    (190, 18, 2, "green"),
    (192, 16.5, 2, "green"),
]


def mesh(path, levels, height, visual):
    lines = ["mtllib bottle.mtl"] if visual else []
    for k, (z, r, p, mat) in enumerate(levels):
        for j in range(N):
            t = j * 2 * pi / N
            a, b = cos(t), sin(t)
            radius = r / (abs(a) ** p + abs(b) ** p) ** (1 / p)
            lines.append(f"v {a*radius/1000:.8f} {b*radius/1000:.8f} {(z/192-.5)*height:.8f}")
    if visual:
        lines.append("usemtl foot")
    for j in range(2, N):
        lines.append(f"f 1 {j+1} {j}")
    for k, (_, _, _, mat) in enumerate(levels[1:]):
        if visual:
            lines.append("usemtl " + mat)
        for j in range(N):
            a = k * N + j + 1
            b = k * N + (j + 1) % N + 1
            lines.extend((f"f {a} {b} {b+N}", f"f {a} {b+N} {a+N}"))
    a = (len(levels) - 1) * N + 1
    for j in range(1, N - 1):
        lines.append(f"f {a} {a+j} {a+j+1}")
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    folder.mkdir(exist_ok=True)
    (folder / "bottle.mtl").write_text("".join(f"newmtl {k}\nKd {r} {g} {b}\n\n" for k, (r, g, b) in palette.items()))
    for name, h in [("left_bottle", 0.192), ("right_bottle", 0.195)]:
        rings = [(z, r, p, "sage" if name.startswith("right") and m == "amber" else m) for z, r, p, m in profile]
        # One contiguous printed sleeve, keyed separately for each bottle.
        rings = [
            (z, r, p, ("amber" if name.startswith("left") else "sage") if 12 < z <= 72 else m) for z, r, p, m in rings
        ]
        mesh(folder / (name + ".obj"), rings, h, True)
        for i, (a, b) in enumerate(
            [(0, 15), (15, 16), (16, 17), (17, 18), (18, 20), (20, 21), (21, 22), (22, len(rings))]
        ):
            mesh(folder / f"{name}_{i}.obj", rings[a : b + 1], h, False)
