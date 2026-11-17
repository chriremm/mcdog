from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoActorCriticRecurrentCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class McdogRoughPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 100
    experiment_name = "mcdog_rough"
    logger = "tensorboard"
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[256, 128, 64],   # small: runs in < 1 ms on a Raspberry Pi 5
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class McdogFlatPPORunnerCfg(McdogRoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 1500
        self.experiment_name = "mcdog_flat"


@configclass
class McdogFlatNoImuPPORunnerCfg(McdogFlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "mcdog_flat_noimu"


@configclass
class McdogFlatFastPPORunnerCfg(McdogRoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 3000  # the speed curriculum needs time to climb
        self.experiment_name = "mcdog_flat_fast"


@configclass
class McdogFlatFastNoImuPPORunnerCfg(McdogFlatFastPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "mcdog_flat_fast_noimu"


@configclass
class McdogGaitPPORunnerCfg(McdogFlatFastPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 4000
        self.experiment_name = "mcdog_gait"


@configclass
class McdogGaitNoImuPPORunnerCfg(McdogGaitPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "mcdog_gait_noimu"


@configclass
class McdogCrawlPPORunnerCfg(McdogFlatFastPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 4000
        self.experiment_name = "mcdog_crawl"


@configclass
class McdogRecoveryPPORunnerCfg(McdogRoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 4000
        self.experiment_name = "mcdog_recovery"
        self.clip_actions = 10.0  # r1 diverged with unbounded actions (x0.5 rad = +-5 rad offset is plenty)


@configclass
class McdogFlatFastGruPPORunnerCfg(McdogFlatFastPPORunnerCfg):
    """GRU memory in front of a smaller MLP; the policy keeps a hidden state between steps."""

    def __post_init__(self):
        super().__post_init__()
        self.policy = RslRlPpoActorCriticRecurrentCfg(
            init_noise_std=1.0,
            actor_hidden_dims=[128, 64],
            critic_hidden_dims=[256, 128],
            activation="elu",
            rnn_type="gru",
            rnn_hidden_dim=128,
            rnn_num_layers=1,
        )


@configclass
class McdogGaitSymPPORunnerCfg(McdogGaitPPORunnerCfg):
    """Gait with left-right symmetry augmentation (symmetry.py): every sample is also trained mirrored.
    v5_lift2 held one hind leg up for good (three legs); a mirrored policy cannot prefer one side."""

    def __post_init__(self):
        super().__post_init__()
        from isaaclab_rl.rsl_rl import RslRlSymmetryCfg

        from ..symmetry import mirror_left_right
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=True, use_mirror_loss=False, data_augmentation_func=mirror_left_right)


@configclass
class McdogGaitMirrorPPORunnerCfg(McdogGaitPPORunnerCfg):
    """Gait with the left-right mirror loss only (no augmented samples): softer than augmentation."""

    def __post_init__(self):
        super().__post_init__()
        from isaaclab_rl.rsl_rl import RslRlSymmetryCfg

        from ..symmetry import mirror_left_right
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=False, use_mirror_loss=True, mirror_loss_coeff=1.0,
            data_augmentation_func=mirror_left_right)
