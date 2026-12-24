# I35 flat walking with a protected residual policy

`logikTHubo-Flat-Velocity-hzw` uses the loaded I35 MJCF on the
`logikTHubo` branch. It targets straight walking at 0.14 m/s. The original
`logikTHubo-Flat-Velocity` remains the default. HZW appends lateral and yaw
errors to the actor input (49 values instead of 47) and uses a separate
experiment directory. Use only HZW checkpoints for this task.

## Run from the repository root

Use the project's CUDA setup and an activated virtual environment.
An ASCII checkout path avoids Windows path issues in MuJoCo and Warp.

```bash
uv pip install -e '.[hzw]'
python scripts/validate_model.py --model mjcf/THUBO.xml
python -m unittest discover -s tests -p test_hzw.py -v

# Short integration run
DME_THUBO_NUM_ENVS=8 DME_THUBO_NUM_STEPS=8 DME_THUBO_MAX_ITERATIONS=2 \
  python scripts/train.py logikTHubo-Flat-Velocity-hzw

# Normal training
python scripts/train.py logikTHubo-Flat-Velocity-hzw

# Replace RUN and N with the run directory and checkpoint number
ckpt=logs/rsl_rl/logikthubo_i35_flat_velocity_hzw/RUN/model_N.pt
python scripts/play.py logikTHubo-Flat-Velocity-hzw "$ckpt"
DME_THUBO_RESUME_CHECKPOINT="$ckpt" python scripts/train.py logikTHubo-Flat-Velocity-hzw
```

The defaults use 64 environments, 24 steps per update, a fixed learning
rate of 2e-6 and an initial Gaussian standard deviation of 0.04. These
are fine-tuning settings. A fresh run initializes a new policy. The
[simulation replays](https://github.com/DME-THUBO/THUBO_rl_mjlab/issues/9)
come from previous local training runs. This task includes the final
reference coefficients and reward settings. No policy weights are bundled.

## Reward changes

The other tracking, posture and foot rewards come from the flat task.
Let r be the absolute hip roll torque divided by 1.569064 N·m and
e = max(0, r − 1). Torque costs average ten physics samples per policy step.

| Term | Weight | Quantity |
| --- | ---: | --- |
| action_rate | −0.03 | Three times the original penalty on policy action changes |
| drift | −0.80 | (lateral error / 0.065 m)² + (yaw / 0.105 rad)², capped at 10 |
| hip_load | −1.25 | Mean of r² + 5e² over both hips |
| left_hip | −0.65 | Additional r² + 8e² for the left hip |
| trunk_shake | −4.00 | Squared change in trunk angular velocity plus 0.3 times its mean squared magnitude |

Each training reset draws one sliding friction coefficient per environment
from [0.35, 0.75] and applies it to all geoms, including floor and soles.
Play uses 0.55. Both modes start the periodic controller at the standing
pose. Lateral, heading and filtered hip load feedback modify the reference.

## Simulation limits

- The 50 Hz actor supplies 12 bounded residuals (up to 0.022 rad each).
  The controller generates two 10 ms targets per step. It rounds to 4096
  counts per turn, applies joint limits and holds changes of at most two
  counts. Counts are model-relative. See [the gait audit](gait_audit.md)
  for the source of the servo constraints and the trajectory validation tool.
- The termination check samples the two requested motions and the ten
  simulated 2 ms substeps at angular intervals up to 0.25°. It checks
  joint limits and conservative part boxes with a 2 mm inter-leg margin.
  Ambiguous overlaps can terminate a valid episode. Recheck the frozen
  geometry and joint order before using a different model. This is a
  sampled simulation check, with no guarantee of continuous clearance.
- The controller and geometry checks run on the CPU and require host
  transfers. The model uses position actuators limited to 2.45 N·m.
  The torque metrics report absolute peaks. Estimated voltages use a
  12 V source, 50 mΩ shared resistance and 10 mΩ per chain segment.
  Current is estimated as 0.28 + 3.92 × min(|torque| / 4.903325, 1) A.
  Voltage is diagnostic only and has no effect on physics.
- No hardware interface is used. The limits and electrical estimates have
  not been validated on a physical robot.

## Forward velocity experiment

`logikTHubo-Flat-Velocity-hzw-vx_0p3` draws a standing command on 15% of
command resamples and otherwise draws forward speed uniformly from 0.10 to
0.30 m/s. Commands last 3–8 s and lateral and yaw commands are zero.
Viser exposes a manual forward speed slider and a Stand checkbox.

| Term | Configuration |
| --- | --- |
| Root height | Weight 2, target 0.392 m standing and 0.398–0.402 m while walking, interpolated by command, with Gaussian std 0.018 m |
| Low root | Terminate below 0.30 m |
| Forward tracking | Walking only. Gaussian weight 4 and std 0.05 m/s, plus a separate Huber cost with weight −0.20 and scale 0.05 m/s. |
| Standing velocity | Standing only. Weight 1 and std 0.04 m/s for the base linear speed. |
| Swing clearance | Weight 3, 0.10 m sinusoidal peak, 0.02 m tolerance, 75% linear and 25% Gaussian shaping, effective contact cost −1 per swinging foot |
| Swing symmetry | Weight −0.25, with half-period comparison gated on matched speed commands |
| Standing | Weight 0.8 for both soles in contact on a standing command |
| Contact slip | Weight −1 for squared planar velocity of contacting feet while walking |
| Drift | Weight −0.35 on separate Huber costs for lateral offset / 0.065 m and yaw / 0.105 rad. Each is quadratic up to magnitude 1 and then grows linearly. |
| Lateral velocity and yaw rate | Each has weight −0.25 on a squared zero-command error, normalized by 0.12 m/s and 0.50 rad/s, respectively. |

The 0.60 s inverse-kinematics reference scales stride length with commanded
speed and uses 44% swing per foot. It starts from the nominal standing pose,
blends gait amplitude over 0.8 s and sends two quantized targets per policy
step. The policy residual and posture feedback correct the reference.
An internal goal ramp approximates the deployment servo setting of 1200
counts/s. Joint limits, collision checks and the trunk angular-speed guard
remain active. The calculation in [the gait audit](gait_audit.md) supplies
geometric reference values. Speed and stability require policy evaluation.

```bash
python scripts/train_with_viser.py logikTHubo-Flat-Velocity-hzw-vx_0p3 \
  --num-envs 4096 --iterations 4000 --save-interval 100
```

## IMU-free migration

| Task ID | Purpose |
| --- | --- |
| `logikTHubo-Flat-Velocity-hzw-vx_0p3-woIMU` | One-stage PPO with encoder observations, nominal values in the privileged actor slots, and base feedback disabled. |
