"""Offline HZW config, reward, command and conservative geometry checks."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from mjlab.rl import MjlabOnPolicyRunner
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from src.tasks.velocity import THUBO_FLAT_VELOCITY as BASE
from src.tasks.velocity import THUBO_HZW_VELOCITY as HZW
from src.tasks.velocity.hzw import THUBO_HZW_VX_0P3, THUBO_HZW_VX_0P3_WOIMU, terms
from src.tasks.velocity.hzw.controller import Driver, filtercmd, tick
from src.tasks.velocity.hzw.guard import check_geom
from src.tasks.velocity.hzw.parameters import hi, high, lo, low, q0


class TestHzw(unittest.TestCase):
    def test_woimu_task_registration_and_schema(self):
        cfg = load_env_cfg(THUBO_HZW_VX_0P3_WOIMU)
        self.assertEqual(THUBO_HZW_VX_0P3_WOIMU, THUBO_HZW_VX_0P3 + "-woIMU")
        self.assertNotEqual(
            load_rl_cfg(THUBO_HZW_VX_0P3_WOIMU).experiment_name,
            load_rl_cfg(THUBO_HZW_VX_0P3).experiment_name,
        )
        baseline = load_env_cfg(THUBO_HZW_VX_0P3)
        actor = cfg.observations["actor"].terms
        self.assertEqual(list(actor), list(baseline.observations["actor"].terms))
        for name in ("base_ang_vel", "projected_gravity", "line"):
            self.assertIs(actor[name].func, terms.no_imu_placeholder)
            self.assertIs(cfg.observations["critic"].terms[name].func,
                          baseline.observations["critic"].terms[name].func)
        self.assertFalse(cfg.actions["joint_pos"].base_feedback)
        self.assertTrue(baseline.actions["joint_pos"].base_feedback)

    def test_forward_experiment_command_and_rewards(self):
        cfg = load_env_cfg(THUBO_HZW_VX_0P3)
        twist = cfg.commands["twist"]
        self.assertEqual(twist.ranges.lin_vel_x, (0.10, 0.30))
        self.assertEqual(twist.rel_standing_envs, 0.15)
        self.assertEqual(load_env_cfg(HZW).commands["twist"].ranges.lin_vel_x, (0.14, 0.14))
        self.assertEqual(
            cfg.rewards["feet_clearance_swing"].params["period"],
            cfg.rewards["swing_mirror"].params["period"],
        )
        commands = torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.3, 0.0, 0.0]])
        root = torch.tensor([[0.0, 0.0, 0.392], [0.0, 0.0, 0.398], [0.0, 0.0, 0.402]])
        env = SimpleNamespace(
            num_envs=3, step_dt=0.02, episode_length_buf=torch.ones(3),
            scene={"robot": SimpleNamespace(data=SimpleNamespace(root_link_pos_w=root))},
            command_manager=SimpleNamespace(get_command=lambda _: commands),
        )
        torch.testing.assert_close(terms.commanded_root_height(env, 0.018), torch.ones(3))
        phase = terms.commanded_phase(env, 0.60)
        torch.testing.assert_close(phase[0], torch.zeros(2))
        torch.testing.assert_close(phase[1:].norm(dim=1), torch.ones(2))

    def test_forward_drift_recovers_gradient_after_old_cap(self):
        distances = torch.tensor([0.0, 0.5, 1.0, 4.0, 5.0]) * 0.065
        lateral_velocity = torch.tensor([[0.0, -0.12, 0.0], [0.0, 0.24, 0.0]])
        angular_velocity = torch.tensor([[0.0, 0.0, 0.5], [0.0, 0.0, -1.0]])
        env = SimpleNamespace(scene={"robot": SimpleNamespace(data=SimpleNamespace(
            root_link_lin_vel_b=lateral_velocity, root_link_ang_vel_b=angular_velocity,
        ))})
        with patch.object(terms, "line_errors", return_value=(distances, torch.zeros_like(distances))):
            torch.testing.assert_close(terms.line_drift_huber(env), torch.tensor([0., 0.25, 1., 7., 9.]))
            torch.testing.assert_close(terms.drift(env), torch.tensor([0., 0.25, 1., 10., 10.]))
        torch.testing.assert_close(terms.lateral_velocity_l2(env, 0.12), torch.tensor([1., 4.]))
        torch.testing.assert_close(terms.yaw_velocity_l2(env, 0.50), torch.tensor([1., 4.]))

    def test_forward_tracking_separates_walking_and_standing(self):
        command = torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]])
        velocity = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.2, 0.12, 0.04]])
        env = SimpleNamespace(
            scene={"robot": SimpleNamespace(data=SimpleNamespace(root_link_lin_vel_b=velocity))},
            command_manager=SimpleNamespace(get_command=lambda _: command),
        )
        torch.testing.assert_close(
            terms.track_forward_velocity(env, 0.05), torch.tensor([0.0, np.exp(-4), 1.0]).float()
        )
        torch.testing.assert_close(terms.forward_velocity_huber(env, 0.05), torch.tensor([0., 3., 0.]))
        torch.testing.assert_close(terms.standing_velocity_reward(env, 0.04), torch.tensor([1., 0., 0.]))

    def test_reference_starts_at_rest(self):
        cls = load_runner_cls(HZW)
        self.assertIsNot(cls, load_runner_cls(BASE))
        with patch.object(MjlabOnPolicyRunner, "learn") as learn:
            cls.learn(object.__new__(cls), 2, init_at_random_ep_len=True)
            learn.assert_called_once_with(2, init_at_random_ep_len=False)

    def test_isolation(self):
        a, b = load_env_cfg(BASE), load_env_cfg(HZW)
        self.assertEqual(HZW, BASE + "-hzw")
        self.assertEqual(a.rewards["action_rate"].weight, -0.01)
        self.assertNotIn("line", a.observations["actor"].terms)
        self.assertNotIn("friction", a.events)
        self.assertNotIn("protection", a.terminations)
        self.assertNotEqual(
            load_rl_cfg(HZW).experiment_name, load_rl_cfg(BASE).experiment_name
        )
        for name, weight in {
            "action_rate": -0.03,
            "hip_load": -1.25,
            "drift": -0.8,
            "left_hip": -0.65,
            "trunk_shake": -4,
        }.items():
            self.assertEqual(b.rewards[name].weight, weight)
        self.assertEqual(b.events["friction"].params["bounds"], (0.35, 0.75))
        self.assertEqual(
            load_env_cfg(HZW, play=True).events["friction"].params["bounds"],
            (0.55, 0.55),
        )
        env = SimpleNamespace(
            num_envs=2, device="cpu", step_dt=0.02, episode_length_buf=torch.zeros(2)
        )
        for cfg, staggered in [(a, True), (b, False)]:
            term = cfg.observations["actor"].terms["gait_phase"]
            phases = term.func(env, **term.params)
            self.assertEqual(torch.equal(phases[0], phases[1]), not staggered)

    def test_friction_subset(self):
        friction = torch.ones(4, 5, 3)
        env = SimpleNamespace(
            sim=SimpleNamespace(model=SimpleNamespace(geom_friction=friction)),
            device="cpu",
        )
        terms.randomize(env, torch.tensor([0, 2]), (0.35, 0.75))
        self.assertTrue(
            torch.all((friction[::2, :, 0] >= 0.35) & (friction[::2, :, 0] <= 0.75))
        )
        self.assertTrue(torch.all(friction[::2, :, 0] == friction[::2, :1, 0]))
        self.assertTrue(torch.all(friction[1::2] == 1))
        self.assertTrue(torch.all(friction[:, :, 1:] == 1))

    def test_costs(self):
        term = SimpleNamespace(
            all_tau=torch.zeros(2, 10, 12), omega=torch.zeros(2, 11, 3)
        )
        env = SimpleNamespace(action_manager=SimpleNamespace(get_term=lambda _: term))
        term.all_tau[0, :, 1] = -2 * terms.REFERENCE_NM
        term.all_tau[1, :, 7] = terms.REFERENCE_NM
        term.omega[1, -1, 0] = 1
        torch.testing.assert_close(terms.hip_cost(env), torch.tensor([4.5, 0.5]))
        torch.testing.assert_close(terms.left_cost(env), torch.tensor([12.0, 0.0]))
        torch.testing.assert_close(terms.shake_cost(env), torch.tensor([0.0, 1.03]))

    def test_limit_and_deadband(self):
        prev = np.rint((low + high) / 2)
        for jump, expected in [(-2, 0), (2, 0), (3, 3), (-40, -40), (40, 40)]:
            result = filtercmd(prev + jump, prev, low, high)
            np.testing.assert_array_equal(result, prev + expected)
        np.testing.assert_array_equal(filtercmd(high + 50, high, low, high), high)
        np.testing.assert_array_equal(filtercmd(low - 50, low, low, high), low)

    def test_reset_history(self):
        d = Driver(2)
        state = np.tile(q0, (2, 1))

        def step(t):
            return d.step(
                state,
                np.zeros((2, 18)),
                np.array(t),
                np.ones((2, 12)),
                np.zeros((2, 2)),
            )

        initial = step([0, 0])
        for t in range(1, 15):
            step([t, t])
        restarted = step([0, 15])
        np.testing.assert_array_equal(initial[0], restarted[0])
        self.assertFalse(np.array_equal(initial[1], restarted[1]))

    def test_guard(self):
        path = np.tile(q0[7:], (4, 13, 1))
        path[1, 5, 2] = hi[2] + 0.01
        path[2, 2, 8] = np.nan
        # L5 frame vs R6 integrated frame, within all individual limits.
        pose = np.deg2rad(
            [
                -5.84318,
                -1.50394,
                -29.2058,
                21.3762,
                -3.02127,
                -14.74651,
                3.64587,
                1.22076,
                -39.73478,
                49.04091,
                -14.74203,
                28.91912,
            ]
        )
        self.assertTrue(np.all((lo <= pose) & (pose <= hi)))
        path[3, :, :] = pose
        np.testing.assert_array_equal(check_geom(path), [False, True, True, True])


if __name__ == "__main__":
    unittest.main()
