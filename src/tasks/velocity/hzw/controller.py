"""CPU implementation of the bounded HZW periodic controller, shared by train and play."""

import math

import numpy as np
from numba import njit

from .parameters import (
    CORRECTION,
    VELOCITY_PERIOD,
    VELOCITY_RANGE,
    VELOCITY_ROOT_RANGE,
    VELOCITY_SWING_RATIO,
    high,
    low,
    q0,
)
from .parameters import PERIOD_COEFFICIENTS as p

tick = 2 * np.pi / 4096
phase = 0.215 * np.pi * 2 / 19
NOMINAL = np.rint(q0[7:] / tick)
SCALE = 0.022


@njit(cache=True)
def act(p, t, phase, obs):
    # Oscillator plus state-feedback policy evaluated at 50 Hz.
    a = np.empty(12)
    ramp = min(1.0, t / 0.46)
    u = t * 2 * math.pi / p[0] + phase
    sn = math.sin(u)
    cs = math.cos(u)
    roll, pitch, yaw, wx, wy = obs
    for j in range(2):
        s = 1 - 2 * j
        i = j * 6
        swing = max(0.0, s * sn)
        lift = p[3] * swing + p[10] * sn * s
        move = s * p[4] * cs
        a[i] = ramp * (s * (p[13] * sn + p[14] * cs) + p[21]) - yaw * 0.18
        a[i + 1] = (
            ramp * (p[1] * math.sin(u + p[2]) + p[9] + s * p[22])
            + p[17] * roll
            + p[18] * wx
        )
        a[i + 2] = ramp * (p[6] + move - 0.60 * lift + p[11] * s * sn + p[15] * s)
        a[i + 3] = ramp * (p[7] + lift + p[16] * s * cs + p[23] * s)
        a[i + 4] = (
            ramp * (p[8] - s * p[5] * cs - 0.40 * lift) - p[19] * pitch - p[20] * wy
        )
        a[i + 5] = ramp * (-p[1] * sn + p[12] * cs - p[9]) - p[17] * roll - p[18] * wx
    return a


@njit(cache=True)
def filtercmd(goal, prev, L, H):
    cc = np.empty(12)
    for j in range(12):
        x = min(H[j], max(L[j], round(goal[j])))
        # Feetech STS configures speed and acceleration separately from the
        # absolute position target; see the upstream sources in gait_audit.md.
        cc[j] = prev[j] if abs(x - prev[j]) <= 2 else x
    return cc


@njit(cache=True)
def position_targets(target, prev):
    first = filtercmd((prev + target) * 0.5, prev, low, high)
    return first, filtercmd(target, first, low, high)


@njit(cache=True)
def command(q, v, t, prev, filt, residual, memory, state, load, feedback, tuning):
    n = len(t)
    result = np.empty((n, 2, 12))
    for i in range(n):
        w, x, y, z = q[i, 3:7]
        obs = np.array(
            [
                np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
                np.arcsin(min(1.0, max(-1.0, 2 * (w * y - z * x)))),
                np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
                v[i, 3],
                v[i, 4],
            ]
        )
        if t[i] == 0:
            state[i] = 0.0
            prev[i] = NOMINAL
            filt[i] = 0.0
            memory[i] = 0.0
        filt[i] = 0.8 * filt[i] + 0.2 * obs
        memory[i] = 0.75 * memory[i] + 0.25 * np.tanh(residual[i])
        ramp = min(1.0, t[i] / 23)
        raw = act(p, t[i] * 0.02, phase, filt[i]) + ramp * SCALE * memory[i]
        if feedback:
            state[i, 0] = 0.94 * state[i, 0] + 0.06 * (q[i, 1] - q0[1])
            state[i, 1] = 0.92 * state[i, 1] + 0.08 * obs[2]
            delta = (
                ramp
                * min(0.030, max(-0.030, 0.6 * state[i, 0] + 0.17 * state[i, 1]))
                * math.cos(t[i] * 0.02 * 2 * math.pi / p[0] + phase)
            )
            for j in range(2):
                raw[6 * j + 2] += delta
                raw[6 * j + 4] -= delta
                bias = 0.006
                raw[6 * j + 1] += ramp * (bias - 0.0026 * state[i, 2 + j])
                raw[6 * j + 5] -= ramp * bias
                state[i, 2 + j] = 0.55 * state[i, 2 + j] + 0.45 * load[i, j]
        u = t[i] * 0.02 * 2 * math.pi / p[0] + phase
        sn, cs = math.sin(u), math.cos(u)
        for j in range(2):
            s = 1 - 2 * j
            k = j * 6
            raw[k + 1] += ramp * (
                tuning[0]
                + s * tuning[1]
                + sn * tuning[2]
                + cs * tuning[3]
                + s * sn * tuning[4]
                + s * cs * tuning[5]
                + tuning[6] * math.sin(2 * u)
                + tuning[7] * math.cos(2 * u)
            )
            raw[k + 5] += ramp * (
                -tuning[0]
                + tuning[8]
                + s * tuning[9]
                + sn * tuning[10]
                + cs * tuning[11]
                + s * sn * tuning[12]
                + s * cs * tuning[13]
            )
            raw[k + 2] += ramp * (s * cs * tuning[14] + s * sn * tuning[15])
            raw[k + 4] += ramp * (s * cs * tuning[16] + s * sn * tuning[17])
            raw[k + 3] += ramp * (max(0.0, s * sn) * tuning[18] + s * cs * tuning[19])
        target = (q0[7:] + raw) / tick
        first, last = position_targets(target, prev[i])
        result[i, 0] = first * tick
        result[i, 1] = last * tick
        prev[i] = last
    return result


class Driver:
    def __init__(self, n, tuning=None):
        self.tuning = CORRECTION if tuning is None else tuning
        self.state = np.zeros((n, 4))
        self.previous = np.tile(NOMINAL, (n, 1))
        self.filt = np.zeros((n, 5))
        self.memory = np.zeros((n, 12))

    def step(self, q, v, t, u, load, feedback=True):
        return command(
            q,
            v,
            t,
            self.previous,
            self.filt,
            u,
            self.memory,
            self.state,
            load,
            feedback,
            self.tuning,
        )


@njit(cache=True)
def velocity_root_height(speed):
    lo_speed, hi_speed = VELOCITY_RANGE
    lo_height, hi_height = VELOCITY_ROOT_RANGE
    fraction = min(1.0, max(0.0, (speed - lo_speed) / (hi_speed - lo_speed)))
    return lo_height + fraction * (hi_height - lo_height)


@njit(cache=True)
def gait_reference(speed, phase, geometry):
    """I35 two-link inverse kinematics with horizontal soles and lateral sway."""
    a, b, roll_z, fixed_drop, sole_z, sole_half = geometry
    h = velocity_root_height(speed)
    angle = 2 * math.pi * phase
    lateral = -0.03 * math.sin(angle) / (1 + h * (2 * math.pi / VELOCITY_PERIOD)**2 / 9.81)
    h -= 0.004 * math.cos(2 * angle)
    reference = np.zeros(12)
    for leg in range(2):
        i = leg * 6
        foot_phase = (phase + 0.5 * leg) % 1.0
        stance_phase = (foot_phase - VELOCITY_SWING_RATIO) % 1.0
        stance_ratio = 1.0 - VELOCITY_SWING_RATIO
        u = max(0.0, (stance_phase - stance_ratio) / VELOCITY_SWING_RATIO)
        # A quintic step holds the stance foot fixed and stops at touchdown.
        advance = u**3 * (10 - 15 * u + 6 * u**2)
        dx = speed * VELOCITY_PERIOD * (0.5 * stance_ratio - stance_phase + advance)
        lift = 0.006 * math.sin(math.pi * u)**2
        down = h + roll_z + sole_z - sole_half - lift
        roll = math.atan2(-lateral, down)
        dz = math.hypot(lateral, down) - fixed_drop
        cosine = (dx**2 + dz**2 - a*a - b*b) / (2 * a * b)
        knee = math.acos(min(1.0, max(-1.0, cosine)))
        hip = math.atan2(-dx, dz) - math.atan2(b * math.sin(knee), a + b * math.cos(knee))
        reference[i + 1] = roll
        reference[i + 2] = hip
        reference[i + 3] = knee
        reference[i + 4] = -hip - knee
        reference[i + 5] = -roll
    return reference


@njit(cache=True)
def velocity_command(q, v, steps, actions, speeds, geometry, prev, state, memory, feedback=True):
    targets = np.empty((len(steps), 2, 12))
    for i in range(len(steps)):
        if steps[i] == 0:
            prev[i] = NOMINAL
            state[i] = 0.0
            memory[i] = 0.0
        speed = speeds[i]
        moving = speed >= VELOCITY_RANGE[0] - 1e-6
        # Keep both the posture and the policy's authority smooth at command changes.
        blend = min(1.0, state[i, 0] + 0.025) if moving else max(0.0, state[i, 0] - 0.025)
        state[i, 0] = blend
        if moving:
            if state[i, 1] == 0.0:
                state[i, 1] = speed
            state[i, 1] += 0.12 * (speed - state[i, 1])
        gait_phase = (steps[i] * 0.02 / VELOCITY_PERIOD) % 1.0
        reference = gait_reference(state[i, 1], gait_phase, geometry)
        target = q0[7:] + blend * (reference - q0[7:])
        memory[i] = 0.6 * memory[i] + 0.4 * np.tanh(actions[i])
        target += (0.06 + 0.19 * blend) * memory[i]

        if feedback:
            w, x, y, z = q[i, 3:7]
            roll = math.atan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y))
            pitch = math.asin(min(1.0, max(-1.0, 2 * (w*y - z*x))))
            for leg in range(2):
                j = leg * 6
                foot_phase = (gait_phase + 0.5 * leg) % 1.0
                support = 1.0 if foot_phase >= VELOCITY_SWING_RATIO else 1.0 - blend
                target[j + 1] += min(0.08, max(-0.08, 0.25 * roll))
                target[j + 4] += support * min(0.10, max(-0.10, 0.25 * pitch + 0.05 * v[i, 4]))
                target[j + 5] += support * min(0.10, max(-0.10, 0.05 * v[i, 3]))
        first, last = position_targets(target / tick, prev[i])
        targets[i, 0] = first * tick
        targets[i, 1] = last * tick
        prev[i] = last
    return targets


class VelocityDriver:
    def __init__(self, n, model):
        def height(name):
            return model.body(f"robot/left_{name}").pos[2]

        sole = model.geom("robot/left_sole_collision")
        self.geometry = np.array([
            -height("knee_pitch"), -height("ankle_pitch"),
            height("hip_yaw") + height("hip_roll"),
            -height("hip_pitch") - height("ankle_roll"),
            sole.pos[2], sole.size[2],
        ])
        self.previous = np.tile(NOMINAL, (n, 1))
        self.state = np.zeros((n, 2))
        self.memory = np.zeros((n, 12))

    def step(self, q, v, t, u, speed, feedback=True):
        return velocity_command(q, v, t, u, speed, self.geometry,
                                self.previous, self.state, self.memory, feedback)
