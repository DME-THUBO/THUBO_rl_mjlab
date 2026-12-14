# DME-THUBO

Simulation training for the 12-DoF THUBO robot using MJLab, MuJoCo and RSL-RL PPO.
Standing, velocity training, replay and model validation default to
[RAINBOW2 I35 L1/R1](models/RAINBOW2/RAINBOW_v2.xml) and its
[17 STL meshes](models/RAINBOW2/meshes/). These are the simulation assets from
the `RAINBOW2-I35-L1-R1` tag. Only L1 and R1 differ visually from I33. The I30
pelvis, I33 lower hip frames, soles, approximate collision volumes, masses and
inertias are retained. MJLab uses its existing position controller with
[STS3250 settings](sts3250_official.json) in place of the standalone MJCF motors.

Set `DME_THUBO_MODEL=legacy` before starting a process to use the
[original THUBO](mjcf/THUBO.xml). Use the same choice for training and replay.
The default is `i35`. Both models have the same policy joint order, but different
joint limits, reset poses and dynamics.

## Setup

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e .
.venv/bin/python scripts/validate_model.py
```

The validator checks the MJCF, meshes, joints, actuators and model metadata before
simulation.

## Tasks

- `THUBO-Flat-Stand`: standing and balance on a plane.
- `THUBO-Flat-Velocity`: commanded velocity tracking on a plane.
- `HoST-GetUp-THUBO`: HoST get-up task for the THUBO robot.

Train a task with:

```bash
.venv/bin/python scripts/train.py THUBO-Flat-Stand
```

For a short smoke run:

```bash
DME_THUBO_NUM_ENVS=8 DME_THUBO_NUM_STEPS=4 DME_THUBO_MAX_ITERATIONS=1 \
  DME_THUBO_LOG_ROOT=/tmp/dme_thubo_smoke \
  .venv/bin/python scripts/train.py THUBO-Flat-Stand
```

To continue the bundled velocity policy on I35 in PowerShell, run the following
from the repository root with the MJLab environment activated.

```powershell
$env:DME_THUBO_MODEL = "i35"
$env:DME_THUBO_RESUME = "logs/rsl_rl/dme_thubo_flat_velocity/model_3500.pt"
python scripts/train.py THUBO-Flat-Velocity
```

Use only trusted checkpoints. This restores the policy, critic, optimizer and
iteration counter into a new run. `DME_THUBO_MAX_ITERATIONS` specifies additional
iterations. Clear `DME_THUBO_RESUME` for a fresh run or before switching tasks.
The Viser launcher accepts the same environment variables and uses the active
Python interpreter. A policy transferred from the original body may fall on I35.

Replay a checkpoint in the native viewer:

```bash
.venv/bin/python scripts/play.py THUBO-Flat-Stand path/to/model.pt
```

Use the Viser training entry point when a browser viewer is needed:

```bash
.venv/bin/python scripts/train_with_viser.py THUBO-Flat-Stand \
  --num-envs 2048 --iterations 4000 --viser-port 8080
```

Open `http://localhost:8080` after the viewer starts. Training runs in simulation;
hardware drivers, deployment and sim-to-real validation are outside this milestone.
See [`AGENTS.md`](AGENTS.md) and [`AAAMigration/TODO.md`](AAAMigration/TODO.md) for
repository constraints and deferred work.
