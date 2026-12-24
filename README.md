# THUBO I35 locomotion training

This branch trains the 12-DoF logikTHubo I35 in simulation with MJLab,
MuJoCo Warp, and RSL-RL PPO. The [MJCF](mjcf/THUBO.xml) and [meshes](meshes/)
represent the deployment model with 160 × 88 mm soles. Training and playback
run in simulation.

## Setup

From the repository root, create a Python 3.13 environment with [uv](https://docs.astral.sh/uv/)
and install the HZW dependencies. The training examples use CUDA.

```bash
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -e '.[hzw]'
python scripts/validate_model.py
```

The validator checks the robot model, joint and actuator definitions, and
referenced meshes. Run the local HZW checks with
`python -m unittest discover -s tests -v`.

## Training tasks

| Task ID | Behavior |
| --- | --- |
| `THUBO-Flat-Stand` | Standing and balance on flat ground |
| `logikTHubo-Flat-Velocity` | Baseline commanded walking on flat ground |
| `logikTHubo-Flat-Velocity-hzw` | Protected residual walking at a fixed 0.14 m/s |
| `logikTHubo-Flat-Velocity-hzw-vx_0p3` | Forward walking with IMU observations and base feedback |
| `logikTHubo-Flat-Velocity-hzw-vx_0p3-woIMU` | One-stage PPO with joint encoder observations, constant values in the actor's IMU and line-error slots, and base feedback disabled |

Both `vx_0p3` tasks sample forward commands from 0.10 to 0.30 m/s, with
15% of command samples used for standing. Lateral and yaw commands are zero.
The actor input stays at 49 values in both tasks, and the critic retains
simulator observations during training. Both tasks use a speed-dependent
inverse-kinematics reference with a 0.60 s gait period.

See the [HZW task notes](src/tasks/velocity/hzw/README.md) for reward settings,
joint and collision checks, and simulated servo constraints. The
[gait audit](src/tasks/velocity/hzw/gait_audit.md) describes how to reproduce
the trajectory calculations and simulation checks.

## Train with Viser

Run each command in its own terminal if you want both trainings to run in
parallel. The Viser server starts after the first checkpoint is saved
and reloads newer checkpoints as they appear.

```bash
# With IMU
python scripts/train_with_viser.py logikTHubo-Flat-Velocity-hzw-vx_0p3 \
  --num-envs 4096 --iterations 4000 --save-interval 100 --viser-port 8080

# Without IMU
python scripts/train_with_viser.py logikTHubo-Flat-Velocity-hzw-vx_0p3-woIMU \
  --num-envs 4096 --iterations 4000 --save-interval 100 --viser-port 8081
```

Open [With IMU on port 8080](http://127.0.0.1:8080) or
[Without IMU on port 8081](http://127.0.0.1:8081). In Viser, enable
**Manual command** to set the forward speed or select **Stand**.

For headless training, use `python scripts/train.py TASK_ID`, replacing
`TASK_ID` with one of the IDs above.

## Resume or replay

For the two forward tasks, checkpoints are saved under the following
experiment directories, in a timestamped run subdirectory:

| Policy | Experiment directory |
| --- | --- |
| With IMU | `logs/rsl_rl/logikthubo_i35_flat_velocity_hzw_vx_0p3/` |
| Without IMU | `logs/rsl_rl/logikthubo_i35_flat_velocity_hzw_vx_0p3_woimu/` |

Use the task ID that produced the checkpoint. Replace `RUN` and `N` with
the run directory and checkpoint number:

```bash
task=logikTHubo-Flat-Velocity-hzw-vx_0p3
run_dir=logs/rsl_rl/logikthubo_i35_flat_velocity_hzw_vx_0p3/RUN
checkpoint="$run_dir/model_N.pt"

# Resume in a new run with 1100 additional PPO updates.
python scripts/train_with_viser.py "$task" --resume "$checkpoint" \
  --num-envs 4096 --iterations 1100 --save-interval 100 --viser-port 8080

# Replay a specific checkpoint in MuJoCo.
python scripts/play.py "$task" "$checkpoint"

# Replay the latest checkpoint from a run in Viser.
python scripts/play_hotload.py "$task" "$run_dir" \
  --host 127.0.0.1 --port 8080 --device cpu
```

Run the examples separately when they share a Viser port. On resume, the
runner starts its iteration numbering at the checkpoint's stored iteration.
