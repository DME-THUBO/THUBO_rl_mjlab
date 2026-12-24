"""Task-specific I35 velocity tracking. No changes to the base velocity instance."""

from dataclasses import replace

from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import MjlabOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.mdp import feet_slip

from dme_thubo.rl_cfg import dme_thubo_ppo_runner_cfg
from dme_thubo.robot import JOINT_NAMES

from ..config import THUBO_FLAT_VELOCITY, thubo_velocity_env_cfg
from . import terms
from .parameters import PERIOD, VELOCITY_PERIOD, VELOCITY_RANGE, VELOCITY_SWING_RATIO

THUBO_HZW_VELOCITY = THUBO_FLAT_VELOCITY + "-hzw"
THUBO_HZW_VX_0P3 = THUBO_HZW_VELOCITY + "-vx_0p3"
THUBO_HZW_VX_0P3_WOIMU = THUBO_HZW_VX_0P3 + "-woIMU"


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
    clearance = cfg.rewards["feet_clearance_swing"]
    # Increase the height reward while preserving the effective contact penalty.
    clearance.params["contact_penalty"] *= clearance.weight / 3.0
    clearance.weight = 3.0
    clearance.params.update(period=PERIOD, stagger=False, linear_reward_fraction=0.5)
    cfg.rewards["swing_mirror"] = RewardTermCfg(
        func=terms.SwingMirrorCost,
        weight=-0.25,
        params={
            key: clearance.params[key]
            for key in ("sensor_name", "asset_cfg", "command_name", "period", "swing_ratio")
        }
        | {"height_tolerance": clearance.params["clearance_tolerance"]},
    )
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


def hzw_vx_env_cfg(*, play=False):
    cfg = hzw_env_cfg(play=play)
    cfg.commands["twist"] = terms.ForwardVelocityCommandCfg(
        entity_name="robot",
        resampling_time_range=cfg.commands["twist"].resampling_time_range,
        rel_standing_envs=0.15,
        ranges=terms.ForwardVelocityCommandCfg.Ranges(
            lin_vel_x=VELOCITY_RANGE, lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0)
        ),
    )
    joint_pos = cfg.actions["joint_pos"]
    joint_pos.velocity_command_name = "twist"
    joint_pos.servo_speed_counts_s = 1200.0
    for group in cfg.observations.values():
        group.terms["gait_phase"] = ObservationTermCfg(
            func=terms.commanded_phase, params={"period": VELOCITY_PERIOD}
        )

    rewards = cfg.rewards
    rewards["root_height"] = RewardTermCfg(
        func=terms.commanded_root_height, weight=2.0, params={"std": 0.018}
    )
    cfg.terminations["low_root"].params["minimum_height"] = 0.30
    del rewards["track_linear_velocity"]
    rewards["track_forward_velocity"] = RewardTermCfg(
        func=terms.track_forward_velocity, weight=4.0, params={"std": 0.05}
    )
    rewards["forward_velocity_huber"] = RewardTermCfg(
        func=terms.forward_velocity_huber, weight=-0.20, params={"scale": 0.05}
    )
    rewards["standing_velocity"] = RewardTermCfg(
        func=terms.standing_velocity_reward, weight=1.0, params={"std": 0.04}
    )
    rewards["track_angular_velocity"].params["std"] = 0.25
    rewards["feet_clearance_swing"].params.update(
        period=VELOCITY_PERIOD,
        swing_ratio=VELOCITY_SWING_RATIO,
        min_swing_height=0.0,
        linear_reward_fraction=0.75,
    )
    rewards["swing_mirror"].params.update(
        period=VELOCITY_PERIOD, swing_ratio=VELOCITY_SWING_RATIO, speed_match=0.025
    )
    rewards["standing_support"] = RewardTermCfg(func=terms.standing_support, weight=0.8)
    rewards["contact_slip"] = RewardTermCfg(
        func=feet_slip,
        weight=-1.0,
        params={
            "sensor_name": "feet_contact",
            "command_name": "twist",
            "asset_cfg": SceneEntityCfg("robot", site_names=("left_sole", "right_sole")),
        },
    )
    del rewards["left_hip"]
    rewards["hip_load"].weight = -0.45
    rewards["trunk_shake"].weight = -1.0
    rewards["drift"] = RewardTermCfg(func=terms.line_drift_huber, weight=-0.35)
    rewards["lateral_velocity_l2"] = RewardTermCfg(
        func=terms.lateral_velocity_l2, weight=-0.25, params={"scale": 0.12}
    )
    rewards["yaw_velocity_l2"] = RewardTermCfg(
        func=terms.yaw_velocity_l2, weight=-0.25, params={"scale": 0.50}
    )
    if hasattr(cfg, "metrics"):
        from mjlab.managers.metrics_manager import MetricsTermCfg

        cfg.metrics["standing_command_fraction"] = MetricsTermCfg(func=terms.standing_command_fraction)
    return cfg


def hzw_vx_rl_cfg():
    rl = dme_thubo_ppo_runner_cfg()
    rl.experiment_name = "logikthubo_i35_flat_velocity_hzw_vx_0p3"
    rl.algorithm.learning_rate = 1.0e-4
    rl.actor.distribution_cfg["init_std"] = 0.20
    return rl


def hzw_vx_woimu_env_cfg(*, play=False):
    cfg = hzw_vx_env_cfg(play=play)
    actor = cfg.observations["actor"]
    for name, values in {
        "base_ang_vel": (0.0, 0.0, 0.0),
        "projected_gravity": (0.0, 0.0, -1.0),
        "line": (0.0, 0.0),
    }.items():
        actor.terms[name] = ObservationTermCfg(
            func=terms.no_imu_placeholder, params={"values": values}
        )
    cfg.actions["joint_pos"].base_feedback = False
    return cfg


def hzw_vx_woimu_rl_cfg():
    rl = hzw_vx_rl_cfg()
    rl.experiment_name = "logikthubo_i35_flat_velocity_hzw_vx_0p3_woimu"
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

register_mjlab_task(
    task_id=THUBO_HZW_VX_0P3_WOIMU,
    env_cfg=hzw_vx_woimu_env_cfg(),
    play_env_cfg=hzw_vx_woimu_env_cfg(play=True),
    rl_cfg=hzw_vx_woimu_rl_cfg(),
    runner_cls=HzwRunner,
)

register_mjlab_task(
    task_id=THUBO_HZW_VX_0P3,
    env_cfg=hzw_vx_env_cfg(),
    play_env_cfg=hzw_vx_env_cfg(play=True),
    rl_cfg=hzw_vx_rl_cfg(),
    runner_cls=HzwRunner,
)
