<div align="center">

# YAM Real2Sim2Real

**Two YAM arms pack two bottles. The policy was trained only in simulation.**

<img src="media/real_run.webp" width="100%" alt="Real robot run: both bottles packed, one take"/>

<sub>Real robot, one take, not sped up. Arms run at half speed.</sub>

</div>

| | |
|---|---|
| **Real demonstrations in training** | 0 |
| **Real robot, day one** | both bottles packed in **4 of 9** recorded tries |
| **Same two bottles in sim** | 23 of 25 |
| **Policy** | 28M parameters, 3 cameras + joint angles in, 2 s of joint targets out |
| **Training** | about 3,900 sim episodes, under 7 hours on one RTX 4090 |

## How it works

```mermaid
flowchart LR
    A[Photos and logs<br/>of the real station] -->|real2sim| B[Calibrated sim]
    B --> C[Scripted teacher<br/>packs bottles]
    C -->|behaviour cloning| D[Camera policy]
    D -->|policy drives,<br/>teacher takes over| C
    D -->|sim2real| E[Real YAM arms]
```

### 1. Real2sim

<img src="media/real2sim_replay.webp" width="100%" alt="Real demo next to the same joint commands replayed in the sim"/>

<sub>Left: a real human demo. Right: the same joint commands replayed in the sim. The demo checks the sim and is never training data.</sub>

- **Geometry:** cameras, arm bases, joint zeros and box size are solved from photos and 9 logged grasps.
- **Motors:** friction, armature and gravity compensation are fitted from robot logs. Fingertip error on unseen logs drops from 8.1 to 3.3 mm (median).
- **Looks:** table, box and wall textures are cut from real images.

### 2. Training in sim

<img src="media/sim_training.webp" width="100%" alt="64 simulated training episodes"/>

A scripted teacher that sees true positions packs the bottles under random layouts, masses, friction, lighting, colours and camera poses. The policy (ResNet-18 and a small transformer) learns to copy it from pictures. In correction rounds the policy drives first and the teacher takes over, so it also learns to recover.

### 3. Sim2real

<img src="media/sim_vs_real.webp" width="100%" alt="The same policy in sim and on the real robot"/>

The policy runs on the real arms with no fine-tuning on real data.

## Results

| Test | Bottles | Packed both |
|---|---|---|
| Sim, validation layouts | red and orange | 23 / 25 |
| Sim, validation layouts | all types | 45 / 48 |
| Sim, locked layouts | small green-cap only | 95 / 100 |
| **Real robot** | red and orange | **4 / 9** |

<img src="media/all_9_tries.webp" width="100%" alt="All nine recorded real tries"/>

<sub>All nine recorded tries. One more got both bottles in, but a hand touched a bottle, so it is not counted. Three earlier unrecorded tries had no full success.</sub>

**What fails:** three of the five misses are the red bottle, whose cap is only 34 mm wide. The validation layouts were also used during development.

## Run it

Needs Python 3.12. Training needs an NVIDIA GPU.

```bash
git clone https://github.com/sahilapage/yam-real2sim2real && cd yam-real2sim2real
python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt

# trained weights
gh release download v1.0 -p policy.pt -D checkpoints

# test in sim: checkpoint, name, first and last layout, parallel workers
scripts/evaluate.sh checkpoints/policy.pt v1 810000 810047 8

# teacher data, training and correction rounds
scripts/train_loop.sh
```

The released weights come from a chain of such rounds, run while the calibration and the bottles were being improved.

## Code

| Folder | Contents |
|---|---|
| [`real2sim/`](real2sim) | Fits cameras, arms, motors, bottles and textures from station data |
| [`sim/`](sim) | Scene, rendering, scripted teacher, data collection, evaluation |
| [`learning/`](learning) | Policy, training, policy server |
| [`deploy/`](deploy) | HTTP policy server for the real arms, and a full rehearsal in sim |

The real2sim scripts are tied to our station and its recordings, which are not included. Their results are: `sim/station_cal.json`, `sim/assets/` and `sim/textures/`.

> [!WARNING]
> `deploy/` answers with joint targets for real arms. The limits in `safe_range.npz` are for our station. Rehearse in sim and keep an emergency stop within reach.

## Credits

- Tirth, for the original bottle scene this sim grew from
- [RoboSimStudio](https://github.com/robosimstudio/robosimstudio), the simulator
- [i2rt](https://github.com/i2rt-robotics/i2rt), for the YAM arm models (MIT, see [`LICENSE`](sim/assets/i2rt_yam/LICENSE))
- [Cléo](https://cleo.blog), for the idea
