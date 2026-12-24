#!/usr/bin/env python3
"""Search THUBO I35 periodic straight-walking trajectories and replay them."""

import argparse
from itertools import product
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
from scipy.optimize import differential_evolution

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dme_thubo.robot import JOINT_NAMES, MJCF_PATH, get_robot_cfg
from src.tasks.velocity.hzw.controller import filtercmd, position_targets, tick
from src.tasks.velocity.hzw.guard import broad, sample_path
from src.tasks.velocity.hzw.parameters import high, hi, lo, low, q0

TARGET_DT = 0.01
POLICY_DT = 2 * TARGET_DT
DEPLOY_SERVO_SPEED_COUNTS_S = 1200
STS3250_NO_LOAD_RAD_S = 75.19 * 2 * np.pi / 60
STS3250_STALL_NM = 50 * 0.0980665


class GaitAudit:
    def __init__(self, friction):
        self.model = mj.MjModel.from_xml_path(str(MJCF_PATH))
        model = self.model
        self.data = mj.MjData(model)
        self.soles = [model.geom(f"{side}_sole_collision").id for side in ("left", "right")]
        self.floor = model.geom("floor").pos[2]
        self.pelvis = model.body("pelvis").id
        joints = np.array([model.joint(name).id for name in JOINT_NAMES])
        if not np.array_equal(model.jnt_qposadr[joints], np.arange(7, 19)):
            raise ValueError("Unexpected I35 joint layout")
        ranges = model.jnt_range[joints]
        self.lower = np.maximum.reduce((ranges[:, 0], lo, low * tick))
        self.upper = np.minimum.reduce((ranges[:, 1], hi, high * tick))
        self.link_a = -model.body("left_knee_pitch").pos[2]
        self.link_b = -model.body("left_ankle_pitch").pos[2]
        self.sole_x = model.body("left_hip_yaw").pos[0] + model.geom_pos[self.soles[0], 0]
        self.sole_y = np.array([model.body(f"{side}_hip_yaw").pos[1] for side in ("left", "right")])
        self.roll_z = sum(model.body(f"left_{name}").pos[2] for name in ("hip_yaw", "hip_roll"))
        self.pitch_drop = -sum(model.body(f"left_{name}").pos[2] for name in ("hip_pitch", "ankle_roll"))
        self.sole_z = model.geom_pos[self.soles[0], 2]
        self.sole_size = model.geom_size[self.soles]
        self.corners = (
            np.array(list(product((-1, 1), (-1, 1), (-1,)))) * self.sole_size[:, None, :]
        )
        self.servo = next(iter(get_robot_cfg().articulation.actuators))
        model.geom_friction[:, 0] = friction
        model.dof_damping[6:] = 0
        model.dof_armature[6:] = self.servo.armature

    def trajectory(self, speed, period, lift, zmp_shift, design, samples):
        height, foot_offset, duty, ramp, x_cos, x_sin, z_cos, z_sin = design
        t = np.linspace(0, period, samples + 1)
        phase = (t[:, None] / period + (duty - 0.5) / 2 + [0.0, 0.5]) % 1
        u = np.clip((phase - duty) / (1 - duty), 0, 1)

        def swing_ramp(s):
            return (s / 2 - ramp * np.sin(np.pi * s / ramp) / (2 * np.pi)) / (1 - ramp)

        progress = np.where(
            u < ramp, swing_ramp(u),
            np.where(u > 1 - ramp, 1 - swing_ramp(1 - u), (u - ramp / 2) / (1 - ramp)),
        )
        target_dx = foot_offset + speed * period * (duty / 2 - phase + progress)
        harmonic = 4 * np.pi * t / period
        root_dx = x_cos * np.cos(harmonic) + x_sin * np.sin(harmonic)
        root_z = height + z_cos * np.cos(harmonic) + z_sin * np.sin(harmonic)
        root = np.tile(q0[:7], (samples + 1, 1))
        root[:, 0] += speed * t + root_dx
        # LIPM: y_zmp = y - h*y_ddot/g. Use a periodic lateral transfer
        # toward each support foot without translating either planted sole.
        sway = zmp_shift / (1 + height * (2 * np.pi / period)**2 / 9.81)
        root[:, 1] += sway * np.sin(2 * np.pi * t / period)
        root[:, 2] = root_z
        feet = np.empty((samples + 1, 2, 3))
        feet[..., 0] = q0[0] + speed * t[:, None] + self.sole_x + target_dx
        feet[..., 1] = q0[1] + self.sole_y
        feet[..., 2] = self.floor + self.sole_size[:, 2] + lift * np.sin(np.pi * u)**2

        dx = target_dx - root_dx[:, None]
        dy = feet[..., 1] - root[:, 1, None] - self.sole_y
        down = root_z[:, None] + self.roll_z + self.sole_z - feet[..., 2]
        roll = np.arctan2(dy, down)
        dz = np.hypot(dy, down) - self.pitch_drop
        a, b = self.link_a, self.link_b
        knee_cos = (dx**2 + dz**2 - a**2 - b**2) / (2 * a * b)
        knee = np.arccos(np.clip(knee_cos, -1, 1))
        hip = np.arctan2(-dx, dz) - np.arctan2(b * np.sin(knee), a + b * np.cos(knee))
        q = np.zeros((samples + 1, 2, 6))
        q[..., 1], q[..., 5] = roll, -roll
        q[..., 2], q[..., 3], q[..., 4] = hip, knee, -hip - knee
        return t, root, feet, phase <= duty, q.reshape(samples + 1, 12), knee_cos

    def fk(self, root, q, feet, stance):
        min_gap, stance_error, position_error = np.inf, 0.0, 0.0
        peak = np.full(2, -np.inf)
        collision = False
        for pose, joints, goal, support in zip(root, q, feet, stance, strict=True):
            self.data.qpos[:] = np.r_[pose, joints]
            mj.mj_forward(self.model, self.data)
            center = self.data.geom_xpos[self.soles]
            rotation = self.data.geom_xmat[self.soles].reshape(2, 3, 3)
            corners = center[:, None, :] + self.corners @ rotation.transpose(0, 2, 1)
            corner_z = corners[..., 2] - self.floor
            min_gap = min(min_gap, corner_z.min())
            peak = np.maximum(peak, corner_z.min(axis=1))
            if support.any():
                stance_error = max(stance_error, np.abs(corner_z[support]).max())
                position_error = max(
                    position_error, np.linalg.norm((center - goal)[support, :2], axis=1).max()
                )
            collision |= any(
                c.dist < -1e-6 and min(self.model.geom_bodyid[[c.geom1, c.geom2]]) > 0
                for c in self.data.contact
            )
        return {
            "ground_penetration_m": float(max(0, -min_gap)),
            "stance_corner_error_m": float(stance_error),
            "stance_xy_error_m": float(position_error),
            "swing_peak_m": peak.tolist(),
            "collision": bool(collision or broad(sample_path(q[-1], q))),
        }

    def replay(self, speed, period, root, ideal_q, targets, stance, servo_speed, args):
        model, data = self.model, self.data
        mj.mj_resetData(model, data)
        data.qpos[:] = np.r_[root[0], ideal_q[0]]
        root_delta = root[1, :3] - root[-2, :3]
        root_delta[0] += speed * period
        data.qvel[:3] = root_delta / (2 * TARGET_DT)
        data.qvel[6:] = (ideal_q[1] - ideal_q[-2]) / (2 * TARGET_DT)
        mj.mj_forward(model, data)
        initial = data.qpos[:3].copy()
        dt = model.opt.timestep
        saturated, speed_limited, peak_tilt, peak_slide = 0, 0, 0.0, 0.0
        fell = False
        floor_id = model.geom("floor").id
        substeps_per_target = round(TARGET_DT / dt)
        prev = np.rint(ideal_q[0] / tick)
        servo_goal = ideal_q[0].copy()
        speed_step = servo_speed * tick * dt
        filtered_vx = data.qvel[0]
        sent = []
        for k in range(round(args.cycles * period / dt)):
            index = 1 + (k // substeps_per_target) % (len(targets) - 1)
            if k % substeps_per_target == 0:
                target = targets[index].copy()
                if args.feedback_scale:
                    rotation = data.xmat[self.pelvis].reshape(3, 3)
                    roll = np.arctan2(rotation[2, 1], rotation[2, 2])
                    pitch = np.arctan2(-rotation[2, 0], np.hypot(rotation[2, 1], rotation[2, 2]))
                    gyro_x, gyro_y = data.qvel[3:5]
                    hip_roll = 0.25 * roll
                    ankle_roll = 0.05 * gyro_x
                    filtered_vx += (1 - np.exp(-TARGET_DT / 0.12)) * (data.qvel[0] - filtered_vx)
                    pitch_ref = np.clip(args.velocity_feedback * (speed - filtered_vx), -0.14, 0.14)
                    ankle_pitch = 0.25 * (pitch - pitch_ref) + 0.05 * gyro_y
                    support = stance[index].astype(float)
                    support /= support.sum()
                    target[[1, 7]] += np.clip(args.feedback_scale * hip_roll, -0.12, 0.12)
                    target[[5, 11]] += np.clip(args.feedback_scale * support * ankle_roll, -0.12, 0.12)
                    target[[4, 10]] += np.clip(args.feedback_scale * support * ankle_pitch, -0.12, 0.12)
                    prev = filtercmd(target / tick, prev, low, high)
                    target = prev * tick
                target = np.clip(target, self.lower, self.upper)
                sent.append(target)
            if servo_speed:
                delta = target - servo_goal
                speed_limited += int(np.any(np.abs(delta) > speed_step))
                servo_goal += np.clip(delta, -speed_step, speed_step)
            else:
                servo_goal[:] = target
            requested = self.servo.stiffness * (servo_goal - data.qpos[7:])
            requested -= self.servo.damping * data.qvel[6:]
            cap = self.servo.effort_limit
            if args.torque_speed:
                # Directional linear DC motor envelope using the datasheet
                # stall and no-load endpoints, limited by the simulated servo.
                ratio = data.qvel[6:] / STS3250_NO_LOAD_RAD_S
                lower_cap = np.minimum(cap, STS3250_STALL_NM * np.maximum(0, 1 + ratio))
                upper_cap = np.minimum(cap, STS3250_STALL_NM * np.maximum(0, 1 - ratio))
                data.ctrl[:] = np.clip(requested, -lower_cap, upper_cap)
            else:
                data.ctrl[:] = np.clip(requested, -cap, cap)
            saturated += int(np.any(np.abs(requested - data.ctrl) > 1e-10))
            mj.mj_step(model, data)
            mj.mj_forward(model, data)
            tilt = np.arccos(np.clip(data.xmat[self.pelvis, 8], -1.0, 1.0))
            peak_tilt = max(peak_tilt, tilt)
            for contact in data.contact:
                if contact.dist > 0 or floor_id not in contact.geom:
                    continue
                foot = next((g for g in contact.geom if g in self.soles), None)
                if foot is not None:
                    velocity = np.empty(6)
                    mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_GEOM, foot, velocity, 0)
                    body_offset = contact.pos - data.geom_xpos[foot]
                    contact_velocity = velocity[3:] + np.cross(velocity[:3], body_offset)
                    peak_slide = max(peak_slide, np.linalg.norm(contact_velocity[:2]))
            fell = data.qpos[2] < 0.20 or tilt > 0.9
            if fell:
                break
        elapsed = (k + 1) * dt
        path = np.asarray(sent)
        return {
            "elapsed_s": elapsed,
            "mean_vx_m_s": float((data.qpos[0] - initial[0]) / elapsed),
            "lateral_displacement_m": float(data.qpos[1] - initial[1]),
            "peak_tilt_deg": float(np.degrees(peak_tilt)),
            "peak_contact_slip_m_s": float(peak_slide),
            "torque_saturation_step_fraction": saturated / (k + 1),
            "servo_speed_limited_step_fraction": speed_limited / (k + 1),
            "feedback_target_collision": bool(broad(sample_path(ideal_q[0], path))),
            "fell": bool(fell),
        }


def audit_period(audit, speed, period, args):
    wave = args.root_wave
    bounds = [tuple(args.height_range), (-0.022, 0.04), (0.51, 0.57), (0.15, 0.45)]
    bounds += [(-wave, wave)] * 4

    def objective(design):
        t, _, _, _, q, knee_cos = audit.trajectory(
            speed, period, args.swing_clearance, args.zmp_shift, design, 140
        )
        margin = min((q - audit.lower).min(), (audit.upper - q).min())
        violation = max(0, tick - margin, np.abs(knee_cos).max() - 1)
        joint_speed = np.abs(np.diff(q, axis=0)).max() / (t[1] - t[0])
        return joint_speed + 20000 * violation

    opt = differential_evolution(objective, bounds, seed=args.seed, maxiter=120, popsize=8)
    samples = round(period / TARGET_DT)
    t, root, feet, stance, q, _ = audit.trajectory(
        speed, period, args.swing_clearance, args.zmp_shift, opt.x, samples
    )
    dense = audit.trajectory(
        speed, period, args.swing_clearance, args.zmp_shift, opt.x, samples * 10
    )
    _, dense_root, dense_feet, dense_stance, dense_q, reach = dense
    ideal = audit.fk(dense_root, dense_q, dense_feet, dense_stance)
    prev = np.rint(q[0] / tick)
    # Warm up the quantizer for three periods to verify periodic operation.
    targets = np.empty_like(q)
    cycle_error = 0.0
    for _ in range(3):
        targets[0] = prev * tick
        for k in range(0, samples, 2):
            first, prev = position_targets(q[k + 2] / tick, prev)
            targets[k + 1] = first * tick
            targets[k + 2] = prev * tick
        cycle_error = np.abs(targets[-1] - targets[0]).max()
    commands = audit.fk(root, targets, feet, stance)
    reach_ok = np.abs(reach).max() <= 1
    ideal_margin = min((dense_q - audit.lower).min(), (audit.upper - dense_q).min())
    target_margin = min((targets - audit.lower).min(), (audit.upper - targets).min())
    geometric = (
        reach_ok and ideal_margin >= 0 and target_margin >= -1e-12
        and not ideal["collision"] and not commands["collision"]
        and ideal["ground_penetration_m"] < 1e-6
        and max(commands[key] for key in (
            "ground_penetration_m", "stance_corner_error_m", "stance_xy_error_m"
        )) <= args.foot_tolerance
        and min(commands["swing_peak_m"]) > 0
        and cycle_error < 1e-12
    )
    dynamic = {}
    if geometric:
        for limit in args.servo_speed_counts:
            replay = audit.replay(speed, period, root, q, targets, stance, limit, args)
            replay["pass"] = (
                not (replay["fell"] or replay["feedback_target_collision"])
                and abs(replay["mean_vx_m_s"] - speed) <= args.speed_tolerance
                and abs(replay["lateral_displacement_m"]) <= args.lateral_tolerance
                and replay["peak_contact_slip_m_s"] <= args.slip_tolerance
            )
            dynamic[str(limit)] = replay
    result = {
        "speed_m_s": speed,
        "period_s": period,
        "mean_root_height_m": float(opt.x[0]),
        "root_height_range_m": [float(dense_root[:, 2].min()), float(dense_root[:, 2].max())],
        "design": opt.x.tolist(),
        "joint_margin_rad": float(ideal_margin),
        "maximum_ideal_joint_speed_rad_s": float(np.abs(np.diff(dense_q, axis=0)).max() / (period / (samples * 10))),
        "target_cycle_mismatch_rad": float(cycle_error),
        "ideal": ideal,
        "commands": commands,
        "geometry_pass": bool(geometric),
        "dynamic_replay": dynamic,
        "dynamic_pass": bool(dynamic) and all(run["pass"] for run in dynamic.values()),
    }
    return result, dict(t=t, root=root, joint_pos=q, joint_targets=targets, feet=feet, stance=stance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speed", type=float, nargs="+", default=[0.2, 0.3])
    parser.add_argument("--period", type=float, nargs="+", default=[0.50, 0.54, 0.58, 0.62, 0.66, 0.70])
    parser.add_argument("--height-range", type=float, nargs=2, default=[0.385, 0.410])
    parser.add_argument("--root-wave", type=float, default=0.008, help="Root harmonic coefficient bound, m")
    parser.add_argument("--swing-clearance", type=float, default=0.004, help="Reference swing peak, m")
    parser.add_argument("--foot-tolerance", type=float, default=0.002, help="Maximum FK position error, m")
    parser.add_argument("--speed-tolerance", type=float, default=0.03, help="Mean replay speed error, m/s")
    parser.add_argument("--lateral-tolerance", type=float, default=0.05, help="Total replay lateral displacement, m")
    parser.add_argument("--slip-tolerance", type=float, default=0.25, help="Maximum instantaneous contact slip, m/s")
    parser.add_argument("--zmp-shift", type=float, default=0.03, help="Lateral ZMP harmonic amplitude, m")
    parser.add_argument("--feedback-scale", type=float, default=1.0, help="Scale position feedback gains")
    parser.add_argument("--velocity-feedback", type=float, default=0.8, help="Pitch reference gain, rad per m/s")
    parser.add_argument("--servo-speed-counts", type=float, nargs="+", default=[0, DEPLOY_SERVO_SPEED_COUNTS_S],
                        help="Servo registers to model in counts/s (0 disables the internal speed model)")
    parser.add_argument("--torque-speed", action=argparse.BooleanOptionalAction, default=True,
                        help="Apply the ST-3250-C001 datasheet torque-speed envelope")
    parser.add_argument("--friction", type=float, default=0.55)
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(t <= 0 or abs(t / POLICY_DT - round(t / POLICY_DT)) > 1e-8 for t in args.period):
        parser.error("periods must be positive multiples of 0.02 s")
    if min(args.speed) <= 0 or args.cycles < 1 or args.height_range[1] < args.height_range[0]:
        parser.error("speed and cycles must be positive and height bounds must be ordered")
    if min(args.root_wave, args.friction, args.foot_tolerance, args.speed_tolerance,
           args.lateral_tolerance, args.slip_tolerance, args.zmp_shift,
           args.feedback_scale, args.velocity_feedback, *args.servo_speed_counts) < 0 or args.swing_clearance <= 0:
        parser.error("tolerances, friction and root wave must be nonnegative, and swing clearance positive")
    args.output.mkdir(parents=True, exist_ok=True)
    audit = GaitAudit(args.friction)
    results = []
    for speed in args.speed:
        for period in args.period:
            result, trajectory = audit_period(audit, speed, period, args)
            results.append(result)
            print(json.dumps(result), flush=True)
            if result["geometry_pass"]:
                name = f"vx_{speed:g}_period_{period:g}.npz"
                np.savez(args.output / name, **trajectory)
    config = vars(args) | {"output": str(args.output)}
    (args.output / "report.json").write_text(json.dumps({"config": config, "results": results}, indent=2))


if __name__ == "__main__":
    main()
