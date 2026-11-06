"""mcdog-specific action terms."""
from __future__ import annotations

from collections.abc import Sequence

import torch
from isaaclab.envs.mdp.actions import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass


class SettleJointPositionAction(JointPositionAction):
    """Joint position action with a "lying" phase at the start of each episode.

    For a random 0..``max_settle_time`` s per episode the policy is ignored and every joint
    target follows the measured joint position, so the PD only damps: the robot sags into a
    resting position on the ground like after a fall with the torque off. Then the policy takes
    over and has to get up from rest instead of catching itself in the air.
    """

    cfg: SettleJointPositionActionCfg

    def __init__(self, cfg: SettleJointPositionActionCfg, env):
        super().__init__(cfg, env)
        self._settle_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._max_steps = int(round(cfg.max_settle_time / env.step_dt))

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        num = self.num_envs if env_ids is None else len(env_ids)
        self._settle_steps[ids] = torch.randint(0, self._max_steps + 1, (num,), device=self.device)

    def apply_actions(self):
        settling = (self._env.episode_length_buf < self._settle_steps).unsqueeze(1)
        q = self._asset.data.joint_pos[:, self._joint_ids]
        targets = torch.where(settling, q, self.processed_actions)
        self._asset.set_joint_position_target(targets, joint_ids=self._joint_ids)


class CalibratedJointPositionAction(JointPositionAction):
    """Joint position action of a robot whose joints are calibrated by hand.

    Per episode every joint gets a constant zero error ``bias`` (uniform +-``max_offset``):
    the real servo reads ``q + bias`` and drives that reading to the target, so the joint
    really ends up at ``target - bias``. The policy observation adds the same ``bias`` to
    the joint angles (observations.joint_pos_rel_calibrated).

    ``filter_alpha`` > 0: the joint targets are low-pass filtered, target = alpha * previous
    target + (1 - alpha) * new target (exported to deploy.yaml as ``action_filter``, the robot
    runtime applies the same filter). The "actions" observation stays the raw policy output."""

    cfg: CalibratedJointPositionActionCfg

    def __init__(self, cfg: CalibratedJointPositionActionCfg, env):
        super().__init__(cfg, env)
        self.bias = torch.zeros(self.num_envs, self.action_dim, device=self.device)
        self._filtered = None

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        alpha = self.cfg.filter_alpha
        if alpha > 0.0:
            if self._filtered is None:
                self._filtered = self._processed_actions.clone()
            self._filtered = alpha * self._filtered + (1.0 - alpha) * self._processed_actions
            self._processed_actions = self._filtered.clone()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        num = self.num_envs if env_ids is None else len(env_ids)
        self.bias[ids] = (2 * torch.rand(num, self.action_dim, device=self.device) - 1) * self.cfg.max_offset
        if self._filtered is not None:  # start from the default pose, like the robot (walk starts in stand)
            off = self._offset
            if not isinstance(off, torch.Tensor):
                off = torch.full_like(self._filtered, off)
            self._filtered[ids] = off[ids]

    def apply_actions(self):
        self._asset.set_joint_position_target(self.processed_actions - self.bias, joint_ids=self._joint_ids)


@configclass
class CalibratedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = CalibratedJointPositionAction

    max_offset: float = 0.0
    """rad, calibration error per joint and episode, uniform +-max_offset."""

    filter_alpha: float = 0.0
    """Low-pass on the joint targets: weight of the previous target (0 = off)."""


@configclass
class SettleJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = SettleJointPositionAction

    max_settle_time: float = 1.5
    """s, upper end of the random lying phase at the start of an episode (0 = never)."""
