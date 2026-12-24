"""HZW rewards and 50 Hz policy / 100 Hz target / 500 Hz simulation adapter."""

from dataclasses import dataclass
from math import ceil, floor

import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.tasks.velocity.mdp import UniformVelocityCommand, UniformVelocityCommandCfg

from dme_thubo.mdp import _gait_phase, gait_phase_observation
from dme_thubo.robot import JOINT_NAMES
from .parameters import VELOCITY_RANGE, VELOCITY_ROOT_RANGE, VELOCITY_STAND_HEIGHT

REFERENCE_NM = 1.569064


def no_imu_placeholder(env, values):
    """Keep the teacher observation schema without reading IMU state.

    JOSE's estimator will replace this placeholder in the deployment adapter.
    The critic continues to receive simulator truth during the migration phase.
    """
    return torch.tensor(values, device=env.device, dtype=torch.float32).expand(env.num_envs, -1)


class ForwardVelocityCommand(UniformVelocityCommand):
    """Expose the trained forward range and zero-velocity standing in Viser."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._manual_controls = None

    def create_gui(self, name, server, get_env_idx, on_change=None, request_action=None):
        low, high = self.cfg.ranges.lin_vel_x
        with server.gui.add_folder(name.capitalize()):
            enable = server.gui.add_checkbox("Manual command", initial_value=False)
            stand = server.gui.add_checkbox("Stand", initial_value=False)
            speed = server.gui.add_slider(
                "Forward speed (m/s)", min=low, max=high, step=0.01,
                initial_value=(low + high) / 2,
            )
        self._manual_controls = enable, stand, speed, get_env_idx
        if on_change is not None:
            for control in (enable, stand, speed):
                control.on_update(lambda _: on_change())

    def compute(self, dt, env_ids=None):
        super().compute(dt, env_ids)
        if self._manual_controls is not None:
            enable, stand, speed, get_env_idx = self._manual_controls
            if enable.value:
                self.vel_command_b[get_env_idx(), 0] = 0.0 if stand.value else speed.value


@dataclass(kw_only=True)
class ForwardVelocityCommandCfg(UniformVelocityCommandCfg):
    def build(self, env):
        return ForwardVelocityCommand(self, env)


class SwingMirrorCost:
    """Compare each swinging sole with the opposite sole half a cycle earlier."""

    def __init__(self, cfg, env):
        params = cfg.params
        lag = params["period"] / (2 * env.step_dt)
        self._recent_age = floor(lag)
        self._older_age = ceil(lag)
        self._contact_age = round(lag)
        self._fraction = lag - self._recent_age
        self._capacity = self._older_age + 1
        self._slot = 0
        shape = (self._capacity, env.num_envs, 2)
        self._heights = torch.zeros(shape, device=env.device)
        self._contacts = torch.zeros(shape, device=env.device, dtype=torch.bool)
        self._samples = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self._speed_match = params.get("speed_match")
        if self._speed_match is not None:
            self._speeds = torch.zeros(shape[:2], device=env.device)
        names = env.scene[params["sensor_name"]].primary_names
        self._contact_indices = [names.index(name) for name in params["asset_cfg"].geom_names]

    def reset(self, env_ids):
        self._samples[env_ids] = 0

    def __call__(
        self, env, *, sensor_name, asset_cfg, period, swing_ratio,
        command_name, height_tolerance, sole_half_thickness=0.001,
        command_threshold=0.05, speed_match=None,
    ):
        found = env.scene[sensor_name].data.found
        if found is None:
            raise RuntimeError(f"Sensor '{sensor_name}' must expose contact findings")
        found = found.reshape(env.num_envs, 2, -1).any(dim=-1)
        contact = found[:, self._contact_indices]
        asset = env.scene[asset_cfg.name]
        height = (asset.data.geom_pos_w[:, asset_cfg.geom_ids, 2] - sole_half_thickness)
        height = height.clamp_min(0.0)

        slot = self._slot
        recent = self._heights[(slot - self._recent_age) % self._capacity]
        older = self._heights[(slot - self._older_age) % self._capacity]
        mirrored_height = torch.lerp(recent, older, self._fraction).flip(dims=(1,))
        mirrored_contact = self._contacts[(slot - self._contact_age) % self._capacity].flip(
            dims=(1,)
        )
        phase = _gait_phase(env, period, stagger=False)
        foot_phase = torch.stack((phase, (phase + 0.5).remainder(1.0)), dim=1)
        command = env.command_manager.get_command(command_name)
        moving = torch.linalg.vector_norm(command[:, :3], dim=1) > command_threshold
        ready = self._samples >= self._older_age
        if speed_match is not None:
            old_speed = self._speeds[(slot - self._contact_age) % self._capacity]
            ready &= (command[:, 0] - old_speed).abs() <= self._speed_match
            self._speeds[slot] = command[:, 0]
        compare = (foot_phase < swing_ratio) & (moving & ready)[:, None]
        height_cost = ((height - mirrored_height).abs() / height_tolerance).clamp(max=1.0)
        cost = height_cost + 0.5 * (contact != mirrored_contact)

        self._heights[slot] = height
        self._contacts[slot] = contact
        self._slot = (slot + 1) % self._capacity
        self._samples.add_(1).clamp_(max=self._older_age)
        return torch.where(compare, cost, 0.0).sum(dim=1)


class ProtectedAction(JointPositionAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        from .controller import Driver, VelocityDriver, tick

        if env.cfg.decimation != 10 or abs(env.step_dt - 0.02) > 1e-7:
            raise ValueError("HZW requires ten 2 ms substeps")
        self.command_name = cfg.velocity_command_name
        self.base_feedback = cfg.base_feedback
        if self.command_name is None:
            self.driver = Driver(env.num_envs)
        else:
            self.driver = VelocityDriver(env.num_envs, env.sim.mj_model)
            self.servo_goal = torch.zeros((env.num_envs, 12), device=env.device)
            self.servo_increment = cfg.servo_speed_counts_s * tick * env.step_dt / env.cfg.decimation
        self.resistance = torch.tensor(
            [
                [
                    0.05
                    + (0.01 * min(i % 6 + 1, j % 6 + 1) if i // 6 == j // 6 else 0.0)
                    for j in range(12)
                ]
                for i in range(12)
            ],
            device=env.device,
        )
        self.omega = torch.zeros((env.num_envs, 11, 3), device=env.device)
        self.all_tau = torch.zeros((env.num_envs, 10, 12), device=env.device)
        self.path = torch.zeros((env.num_envs, 13, 12), device=env.device)
        self.spin = torch.zeros((env.num_envs, 3), device=env.device)
        self.sub = 0
        names = tuple(
            env.sim.mj_model.actuator(j).name.split("/")[-1] for j in range(12)
        )
        if tuple(self._target_names) != JOINT_NAMES or names != JOINT_NAMES:
            raise ValueError("Expected left then right I35 joint/actuator order")

    def process_actions(self, actions):
        # One host transfer for the CPU controller. Layout is 19 positions,
        # 18 velocities, one step count, 12 actions, 2 hip torques and origin Y.
        self._raw_actions[:] = actions
        self.sub = 0
        e = self._env
        d = e.sim.data
        values = (
            d.qpos[:],
            d.qvel[:],
            e.episode_length_buf[:, None],
            actions,
            d.actuator_force[:, [1, 7]],
            e.scene.env_origins[:, 1:2],
        )
        if self.command_name is not None:
            speed = e.command_manager.get_command(self.command_name)[:, :1]
            values += (speed,)
            reset = (e.episode_length_buf == 0)[:, None]
            self.servo_goal.copy_(torch.where(reset, d.qpos[:, 7:], self.servo_goal))
        raw = (
            torch.cat(values, dim=-1)
            .detach()
            .cpu()
            .double()
            .numpy()
        )
        raw[:, 1] -= raw[:, 52]
        args = (raw[:, :19], raw[:, 19:37], raw[:, 37], raw[:, 38:50])
        if self.command_name is None:
            target = self.driver.step(*args, raw[:, 50:52])
        else:
            target = self.driver.step(*args, raw[:, 53], feedback=self.base_feedback)
        self.path[:, 1:3] = torch.as_tensor(
            target, device=e.device, dtype=torch.float32
        )

    def apply_actions(self):
        # path holds the start pose, two targets and ten simulated poses.
        # MJLab applies actions before each physics step. stop_guard collects
        # the last sample before the reward and metrics managers run.
        k = self.sub
        data = self._env.sim.data
        self.omega[:, k] = data.qvel[:, 3:6]
        if k:
            self.all_tau[:, k - 1] = data.actuator_force[:]
        self.path[:, 0 if k == 0 else k + 2] = data.qpos[:, 7:]
        if k % 5 == 0:
            self.spin[:, k // 5] = torch.linalg.vector_norm(data.qvel[:, 3:6], dim=1)
        if self.command_name is not None and self.servo_increment > 0:
            goal = self.path[:, 1 + k // 5]
            self.servo_goal.add_((goal - self.servo_goal).clamp(-self.servo_increment, self.servo_increment))
            self._processed_actions = self.servo_goal
        elif k % 5 == 0:
            self._processed_actions = self.path[:, 1 + k // 5]
        super().apply_actions()
        self.sub += 1


@dataclass(kw_only=True)
class ProtectedCfg(JointPositionActionCfg):
    velocity_command_name: str | None = None
    servo_speed_counts_s: float = 0.0
    base_feedback: bool = True

    def build(self, env):
        return ProtectedAction(self, env)


def commanded_phase(env, period, command_name="twist"):
    phase = gait_phase_observation(env, period, stagger=False)
    moving = env.command_manager.get_command(command_name)[:, 0] > 0.05
    return torch.where(moving[:, None], phase, 0.0)


def commanded_root_height(env, std, command_name="twist"):
    speed = env.command_manager.get_command(command_name)[:, 0]
    lo_speed, hi_speed = VELOCITY_RANGE
    lo_height, hi_height = VELOCITY_ROOT_RANGE
    fraction = ((speed - lo_speed) / (hi_speed - lo_speed)).clamp(0.0, 1.0)
    target = torch.where(speed > 0.05, lo_height + fraction * (hi_height - lo_height), VELOCITY_STAND_HEIGHT)
    height = env.scene["robot"].data.root_link_pos_w[:, 2]
    return torch.exp(-0.5 * ((height - target) / std).square())


def standing_support(env, sensor_name="feet_contact", command_name="twist"):
    found = env.scene[sensor_name].data.found
    pairs = found.reshape(env.num_envs, 2, -1).any(dim=-1)
    return standing_command_fraction(env, command_name) * pairs.all(dim=-1)


def standing_command_fraction(env, command_name="twist"):
    return (env.command_manager.get_command(command_name)[:, 0] <= 0.05).float()


def _forward_velocity_error(env, command_name):
    commanded = env.command_manager.get_command(command_name)[:, 0]
    actual = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    return commanded - actual, commanded > 0.05


def track_forward_velocity(env, std, command_name="twist"):
    error, walking = _forward_velocity_error(env, command_name)
    return torch.exp(-(error / std).square()) * walking


def forward_velocity_huber(env, scale, command_name="twist"):
    error, walking = _forward_velocity_error(env, command_name)
    return _huber_cost(error / scale) * walking


def standing_velocity_reward(env, std, command_name="twist"):
    velocity = env.scene["robot"].data.root_link_lin_vel_b
    return torch.exp(-(velocity / std).square().sum(dim=1)) * standing_command_fraction(
        env, command_name
    )


def stop_guard(env):
    a = env.action_manager.get_term("joint_pos")
    a.omega[:, 10] = env.sim.data.qvel[:, 3:6]
    a.all_tau[:, -1] = env.sim.data.actuator_force[:]
    a.path[:, -1] = env.sim.data.qpos[:, 7:]
    a.spin[:, 2] = torch.linalg.vector_norm(env.sim.data.qvel[:, 3:6], dim=1)
    from .guard import check_geom

    bad = check_geom(a.path.detach().cpu().double().numpy())
    # Open-loop voltage scenario only. No voltage feedback enters the policy.
    current = 0.28 + 3.92 * (a.all_tau.abs() / 4.903325).clamp(max=1.0)
    a.estimated_volts = 12 - current.mean(1) @ a.resistance
    return torch.as_tensor(bad, device=env.device) | (a.spin > 2).any(1)


def peak(env, index):
    return env.action_manager.get_term("joint_pos").all_tau[:, :, index].abs().amax(1)


def voltage(env, index):
    return env.action_manager.get_term("joint_pos").estimated_volts[:, index]


def line_errors(env):
    d = env.sim.data.qpos[:]
    lateral = d[:, 1] - env.scene.env_origins[:, 1] + 0.00000556
    w, x, y, z = d[:, 3:7].unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return lateral, yaw


def feedback(env):
    lateral, yaw = line_errors(env)
    return torch.stack((lateral / 0.05, yaw / 0.10), dim=1).clamp(-3.0, 3.0)


def drift(env):
    lateral, yaw = line_errors(env)
    return ((lateral / 0.065).square() + (yaw / 0.105).square()).clamp(max=10.0)


def line_drift_huber(env):
    lateral, yaw = line_errors(env)
    errors = torch.stack((lateral / 0.065, yaw / 0.105), dim=1)
    return _huber_cost(errors).sum(dim=1)


def _huber_cost(error):
    magnitude = error.abs()
    return torch.where(magnitude <= 1.0, magnitude.square(), 2.0 * magnitude - 1.0)


def lateral_velocity_l2(env, scale):
    velocity = env.scene["robot"].data.root_link_lin_vel_b[:, 1]
    return (velocity / scale).square()


def yaw_velocity_l2(env, scale):
    velocity = env.scene["robot"].data.root_link_ang_vel_b[:, 2]
    return (velocity / scale).square()


@requires_model_fields("geom_friction")
def randomize(env, env_ids, bounds):
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    mu = torch.empty(len(env_ids), device=env.device).uniform_(*bounds)
    # Include both soles and floor: contact friction combines both geom values.
    env.sim.model.geom_friction[env_ids, :, 0] = mu[:, None]


def hip_cost(env):
    forces = (
        env.action_manager.get_term("joint_pos").all_tau[:, :, [1, 7]].abs()
        / REFERENCE_NM
    )
    return (forces.square() + 5 * torch.relu(forces - 1).square()).mean((1, 2))


def left_cost(env):
    x = env.action_manager.get_term("joint_pos").all_tau[:, :, 1].abs() / REFERENCE_NM
    return (x.square() + 8 * torch.relu(x - 1.0).square()).mean(1)


def shake_cost(env):
    w = env.action_manager.get_term("joint_pos").omega
    return (w[:, -1] - w[:, 0]).square().sum(1) + 0.3 * w[:, 1:].square().sum(2).mean(1)
