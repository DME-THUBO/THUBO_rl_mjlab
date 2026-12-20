# DME-THUBO

This branch trains the logikTHubo I35 with MJLab, MuJoCo Warp and RSL-RL PPO.
[`mjcf/THUBO.xml`](mjcf/THUBO.xml) and [`meshes/`](meshes/) mirror the
deployment model `MODEL_I35_FOOT88` (160 × 88 mm soles). The copied masses,
centers of mass, inertia tensors, collision geometry, mesh assets and material
colors come from that model. The gray/black power bank adds 0.200 kg to the pelvis inertia. It is modeled
as a uniform 108 × 20 × 50 mm box at the existing visual position. The
3S battery keeps its original 0.300 kg mass.
The reset pose comes from the deployment's nominal 135 mm standing reference.

For the optional protected, fixed-speed residual controller, see
[logikTHubo-Flat-Velocity-hzw](src/tasks/velocity/hzw/README.md).
Its 49-input policy has a separate checkpoint directory.

## Setup

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e .
.venv/bin/python scripts/validate_model.py
```

The validator checks the MJCF, meshes, joints, actuators and model metadata before
simulation.

## Tasks

- `logikTHubo-Flat-Velocity` trains commanded walking on a plane and is the default.
- `THUBO-Flat-Stand` checks standing and balance with the same I35 model.

The velocity rewards inherit the THUBO flat-velocity recipe from `main`:
linear and angular velocity tracking, the standing baseline, swing-foot clearance,
flat foot contact, and a foot spacing penalty. The height target follows the
deployment stance at 0.392 m. The nominal MJLab position actuator uses
`Kp = 60`, `Kd = 1.68`, and a 2.45 N·m effort limit.
The policy step is 20 ms and the position-action scale is 0.35 rad.

### Training sensor randomization

Each training actor observation perturbs joint angle, joint velocity, angular
rate and projected gravity independently per reading and axis. Noise is uniform
in ±40% of the larger of the absolute reading and its reference floor.
The floors are 0.025 rad, 0.10 rad/s, 0.15 rad/s and 0.10 in unit-gravity
coordinates, respectively. The floors give stationary readings nonzero noise.
Critic observations and the play configuration use clean readings. Commands,
gait phase and previous actions retain their original values.

Train a task with:

```bash
.venv/bin/python scripts/train.py logikTHubo-Flat-Velocity
```

For a short smoke run:

```bash
DME_THUBO_NUM_ENVS=8 DME_THUBO_NUM_STEPS=4 DME_THUBO_MAX_ITERATIONS=1 \
  DME_THUBO_LOG_ROOT=/tmp/dme_thubo_smoke \
  .venv/bin/python scripts/train.py logikTHubo-Flat-Velocity
```

Replay a checkpoint in the native viewer:

```bash
.venv/bin/python scripts/play.py logikTHubo-Flat-Velocity path/to/model.pt
```

Use the Viser training entry point when a browser viewer is needed:

```bash
.venv/bin/python scripts/train_with_viser.py logikTHubo-Flat-Velocity \
  --num-envs 2048 --iterations 4000 --save-interval 20 --viser-port 8080
```

Open `http://127.0.0.1:8080` after the viewer starts. Viser runs the latest saved checkpoint in a separate simulation and refreshes it as training saves new checkpoints. Add `--resume path/to/model.pt` to continue a run, and use `--iterations` to specify the number of additional iterations. Training runs in simulation;
hardware drivers, deployment and sim-to-real validation are outside this milestone.
See [`AGENTS.md`](AGENTS.md) and [`AAAMigration/TODO.md`](AAAMigration/TODO.md) for
repository constraints and deferred work.
