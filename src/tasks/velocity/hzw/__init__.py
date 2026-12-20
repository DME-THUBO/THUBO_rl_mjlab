"""Task-specific I35 velocity tracking. No changes to the base velocity instance."""

from dataclasses import replace

from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import MjlabOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task

from dme_thubo.rl_cfg import dme_thubo_ppo_runner_cfg
from dme_thubo.robot import JOINT_NAMES

from ..config import THUBO_FLAT_VELOCITY, thubo_velocity_env_cfg
from . import terms
from .parameters import PERIOD

THUBO_HZW_VELOCITY = THUBO_FLAT_VELOCITY + "-hzw"


def hzw_env_cfg(*, play=False):
    cfg = thubo_velocity_env_cfg(play=play, terrain="flat")
    cfg.scene.num_envs = 1 if play else 64
    cfg.sim.nconmax = 48
    cfg.sim.njmax = 160
    cfg.actions["joint_pos"] = terms.ProtectedCfg(
        entity_name="robot",
        actuator_names=JOINT_NAMES,
        scale=0.35,
        use_default_offset=True,
    )
    cfg.terminations["protection"] = TerminationTermCfg(func=terms.stop_guard)
    twist = cfg.commands["twist"]
    twist.rel_standing_envs = 0.0
    twist.rel_heading_envs = 0.0
    twist.ranges.lin_vel_x = (0.14, 0.14)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.ranges.ang_vel_z = (0.0, 0.0)
    # The reference controller starts each episode at the same phase.
    for group in cfg.observations.values():
        group.terms["gait_phase"].params.update(period=PERIOD, stagger=False)
        group.terms["line"] = ObservationTermCfg(func=terms.feedback)
    cfg.rewards["feet_clearance_swing"].params.update(period=PERIOD, stagger=False)
    cfg.events["friction"] = EventTermCfg(
        func=terms.randomize,
        mode="reset",
        params={"bounds": (0.55, 0.55) if play else (0.35, 0.75)},
    )
    cfg.rewards["action_rate"].weight = -0.03
    cfg.rewards["drift"] = RewardTermCfg(func=terms.drift, weight=-0.8)
    cfg.rewards["left_hip"] = RewardTermCfg(func=terms.left_cost, weight=-0.65)
    cfg.rewards["trunk_shake"] = RewardTermCfg(func=terms.shake_cost, weight=-4.0)
    cfg.rewards["hip_load"] = RewardTermCfg(func=terms.hip_cost, weight=-1.25)
    # MetricsManager was added after the original task's minimum MJLab version.
    if hasattr(cfg, "metrics"):
        from mjlab.managers.metrics_manager import MetricsTermCfg

        for j, name in enumerate(JOINT_NAMES):
            cfg.metrics[f"{name}_peak_Nm"] = MetricsTermCfg(
                func=terms.peak, params={"index": j}, reduce="max"
            )
            cfg.metrics[f"{name}_estimated_mean_V"] = MetricsTermCfg(
                func=terms.voltage, params={"index": j}
            )
    return cfg


def hzw_rl_cfg():
    rl = replace(
        dme_thubo_ppo_runner_cfg(), experiment_name="logikthubo_i35_flat_velocity_hzw"
    )
    rl.algorithm.schedule = "fixed"
    rl.algorithm.learning_rate = 2e-6
    rl.actor.distribution_cfg["init_std"] = 0.04
    rl.save_interval = 10
    return rl


class HzwRunner(MjlabOnPolicyRunner):
    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        # MJLab's CLI requests random episode lengths on startup. Here the
        # episode counter drives the reference ramp from the standing pose.
        return super().learn(num_learning_iterations, init_at_random_ep_len=False)


register_mjlab_task(
    task_id=THUBO_HZW_VELOCITY,
    env_cfg=hzw_env_cfg(),
    play_env_cfg=hzw_env_cfg(play=True),
    rl_cfg=hzw_rl_cfg(),
    runner_cls=HzwRunner,
)
