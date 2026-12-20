"""HZW rewards and 50 Hz policy / 100 Hz target / 500 Hz simulation adapter."""

from dataclasses import dataclass

import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers.event_manager import requires_model_fields

from dme_thubo.robot import JOINT_NAMES

REFERENCE_NM = 1.569064


class ProtectedAction(JointPositionAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        from .controller import Driver

        if env.cfg.decimation != 10 or abs(env.step_dt - 0.02) > 1e-7:
            raise ValueError("HZW requires ten 2 ms substeps")
        self.driver = Driver(env.num_envs)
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
        raw = (
            torch.cat(
                (
                    d.qpos[:],
                    d.qvel[:],
                    e.episode_length_buf[:, None],
                    actions,
                    d.actuator_force[:, [1, 7]],
                    e.scene.env_origins[:, 1:2],
                ),
                dim=-1,
            )
            .detach()
            .cpu()
            .double()
            .numpy()
        )
        raw[:, 1] -= raw[:, 52]
        target = self.driver.step(
            raw[:, :19], raw[:, 19:37], raw[:, 37], raw[:, 38:50], raw[:, 50:52]
        )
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
            self._processed_actions = self.path[:, 1 + k // 5]
        super().apply_actions()
        self.sub += 1


@dataclass(kw_only=True)
class ProtectedCfg(JointPositionActionCfg):
    def build(self, env):
        return ProtectedAction(self, env)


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
