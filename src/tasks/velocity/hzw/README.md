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
  counts per turn, applies joint limits, holds changes of at most two
  counts and caps each increment at 12 counts. Counts are model-relative.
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
