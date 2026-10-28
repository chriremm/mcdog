"""Register the mcdog velocity-tracking tasks with gymnasium."""
import gymnasium as gym

from . import agents

_ENTRY = "isaaclab.envs:ManagerBasedRLEnv"

for name, env_cfg, ppo_cfg in (
    ("Mcdog-Velocity-Flat-v0", "flat_env_cfg:McdogFlatEnvCfg", "McdogFlatPPORunnerCfg"),
    ("Mcdog-Velocity-Flat-Play-v0", "flat_env_cfg:McdogFlatEnvCfg_PLAY", "McdogFlatPPORunnerCfg"),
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
