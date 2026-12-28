# Real2sim

From photos and logs of the real station to a calibrated sim. Run in this order:

| Step | Script | Solves |
|---|---|---|
| 1 | `fit_motors.py` | Arm model with the fitted friction, armature and gravity compensation |
| 2 | `fit_cameras.py` | First fit of cameras, arm bases, box and bottles from one photo per view |
| 3 | `locate_box.py` | Where the box stands in every saved photo |
| 4 | `fit_arms.py` | Arm bases, joint zeros and wrist cameras, from outlines and real grasps |
| 5 | `apply_fit.py` | Writes that fit into `sim/station_cal.json` and the arm model |
| 6 | `measure_bottles.py` | Bottle shape from the overhead photos |
| 7 | `clean_table.py`, `clean_wall.py`, `cut_textures.py` | Real table, wall and box textures |
| 8 | `replay_demo.py` | Check: replays a recorded demo in the sim |

Checks on data the arm fit did not use:

| | Left arm | Right arm |
|---|---|---|
| Arm outline from above | 7.2 → 2.7 px | 6.5 → 3.0 px |
| Box outline in the wrist view | 18.5 → 4.2 px | 23.0 → 3.2 px |

One left-arm grasp is still about 23 mm off, so the training data also varies the arm mounting.
