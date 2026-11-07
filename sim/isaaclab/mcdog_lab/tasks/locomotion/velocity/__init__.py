"""Register the mcdog velocity-tracking tasks with gymnasium."""
import gymnasium as gym

from . import agents

_ENTRY = "isaaclab.envs:ManagerBasedRLEnv"

for name, env_cfg, ppo_cfg in (
    ("Mcdog-Velocity-Flat-v0", "flat_env_cfg:McdogFlatEnvCfg", "McdogFlatPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Play-v0", "flat_env_cfg:McdogFlatEnvCfg_PLAY", "McdogFlatPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-NoImu-v0", "flat_env_cfg:McdogFlatNoImuEnvCfg", "McdogFlatNoImuPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-NoImu-Play-v0", "flat_env_cfg:McdogFlatNoImuEnvCfg_PLAY", "McdogFlatNoImuPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Fast-v0", "fast_env_cfg:McdogFlatFastEnvCfg", "McdogFlatFastPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Fast-Play-v0", "fast_env_cfg:McdogFlatFastEnvCfg_PLAY", "McdogFlatFastPPORunnerCfg"),
    # architecture variants of the fast task
    ("Mcdog-Velocity-Flat-Fast-Asym-v0", "fast_env_cfg:McdogFlatFastAsymEnvCfg", "McdogFlatFastPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Fast-Asym-Play-v0", "fast_env_cfg:McdogFlatFastAsymEnvCfg_PLAY", "McdogFlatFastPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Fast-Hist-v0", "fast_env_cfg:McdogFlatFastHistEnvCfg", "McdogFlatFastPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Fast-Hist-Play-v0", "fast_env_cfg:McdogFlatFastHistEnvCfg_PLAY", "McdogFlatFastPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Fast-NoImu-v0", "fast_env_cfg:McdogFlatFastNoImuEnvCfg", "McdogFlatFastNoImuPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Fast-NoImu-Play-v0", "fast_env_cfg:McdogFlatFastNoImuEnvCfg_PLAY",
     "McdogFlatFastNoImuPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Fast-Gru-v0", "fast_env_cfg:McdogFlatFastAsymEnvCfg", "McdogFlatFastGruPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Fast-Gru-Play-v0", "fast_env_cfg:McdogFlatFastAsymEnvCfg_PLAY",
     "McdogFlatFastGruPPORunnerCfg"),
    # calm trot at low speed (round g1)
    ("Mcdog-Velocity-Flat-Gait-v0", "gait_env_cfg:McdogFlatGaitEnvCfg", "McdogGaitPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Gait-Play-v0", "gait_env_cfg:McdogFlatGaitEnvCfg_PLAY", "McdogGaitPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Gait2-v0", "gait_env_cfg:McdogFlatGait2EnvCfg", "McdogGaitPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Gait2-Play-v0", "gait_env_cfg:McdogFlatGait2EnvCfg_PLAY", "McdogGaitPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Gait2-Filt-v0", "gait_env_cfg:McdogFlatGait2FiltEnvCfg", "McdogGaitPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Gait2-Filt-Play-v0", "gait_env_cfg:McdogFlatGait2FiltEnvCfg_PLAY", "McdogGaitPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Gait3-Filt-v0", "gait_env_cfg:McdogFlatGait3FiltEnvCfg", "McdogGaitPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Gait3-Filt-Play-v0", "gait_env_cfg:McdogFlatGait3FiltEnvCfg_PLAY", "McdogGaitPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Gait3-FiltStrong-v0", "gait_env_cfg:McdogFlatGait3FiltStrongEnvCfg", "McdogGaitPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Gait3-FiltStrong-Play-v0", "gait_env_cfg:McdogFlatGait3FiltStrongEnvCfg_PLAY",
     "McdogGaitPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Gait4-Filt-v0", "gait_env_cfg:McdogFlatGait4FiltEnvCfg", "McdogGaitPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Gait4-Filt-Play-v0", "gait_env_cfg:McdogFlatGait4FiltEnvCfg_PLAY", "McdogGaitPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Gait5-Filt-v0", "gait_env_cfg:McdogFlatGait5FiltEnvCfg", "McdogGaitPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Gait5-Filt-Play-v0", "gait_env_cfg:McdogFlatGait5FiltEnvCfg_PLAY", "McdogGaitPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Gait5-FiltStrong-v0", "gait_env_cfg:McdogFlatGait5FiltStrongEnvCfg", "McdogGaitPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Gait5-FiltStrong-Play-v0", "gait_env_cfg:McdogFlatGait5FiltStrongEnvCfg_PLAY",
     "McdogGaitPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Gait6-Filt-v0", "gait_env_cfg:McdogFlatGait6FiltEnvCfg", "McdogGaitPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Gait6-Filt-Play-v0", "gait_env_cfg:McdogFlatGait6FiltEnvCfg_PLAY", "McdogGaitPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Gait6-FiltStrong-v0", "gait_env_cfg:McdogFlatGait6FiltStrongEnvCfg", "McdogGaitPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Gait6-FiltStrong-Play-v0", "gait_env_cfg:McdogFlatGait6FiltStrongEnvCfg_PLAY",
     "McdogGaitPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Gait-Filt-v0", "gait_env_cfg:McdogFlatGaitFiltEnvCfg", "McdogGaitPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Gait-Filt-Play-v0", "gait_env_cfg:McdogFlatGaitFiltEnvCfg_PLAY", "McdogGaitPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Gait-NoImu-v0", "gait_env_cfg:McdogFlatGaitNoImuEnvCfg", "McdogGaitNoImuPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Gait-NoImu-Play-v0", "gait_env_cfg:McdogFlatGaitNoImuEnvCfg_PLAY",
     "McdogGaitNoImuPPORunnerCfg"),
    # crawling: walking low around the crouch pose
    ("Mcdog-Velocity-Flat-Crawl-v0", "crawl_env_cfg:McdogFlatCrawlEnvCfg", "McdogCrawlPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Crawl-Play-v0", "crawl_env_cfg:McdogFlatCrawlEnvCfg_PLAY", "McdogCrawlPPORunnerCfg"),
    # getting up from any position (separate policy, run by the controller after a fall)
    ("Mcdog-Recovery-v0", "recovery_env_cfg:McdogRecoveryEnvCfg", "McdogRecoveryPPORunnerCfg"),
    ("Mcdog-Recovery-Play-v0", "recovery_env_cfg:McdogRecoveryEnvCfg_PLAY", "McdogRecoveryPPORunnerCfg"),
    ("Mcdog-Recovery-Full-v0", "recovery_env_cfg:McdogRecoveryFullEnvCfg", "McdogRecoveryPPORunnerCfg"),
    ("Mcdog-Velocity-Rough-v0", "rough_env_cfg:McdogRoughEnvCfg", "McdogRoughPPORunnerCfg"),
    ("Mcdog-Velocity-Rough-Play-v0", "rough_env_cfg:McdogRoughEnvCfg_PLAY", "McdogRoughPPORunnerCfg"),
):
    gym.register(
        id=name,
        entry_point=_ENTRY,
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.{env_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{ppo_cfg}",
        },
    )
