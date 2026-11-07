"""MuJoCo harness for testing the model-based controllers (needs ``mujoco``, extra ``sim``).

``TorqueSim`` loads sim/mujoco/scene.xml (fixed base: mcdog.xml) and turns the position actuators into direct joint
torque actuators (``force = ctrl``, still clipped to the stall torque 2.94 N m). The joint
damping (0.64, the servo's own loop/back-EMF), armature and friction of the MJCF stay unless
they are overridden. A controller runs at ``rate`` Hz and its torque reaches the joints
``delay`` seconds later, to see what the measured bus timing of the real robot does.
With ``torque_actuators=False`` the MJCF's position actuators stay and the controller returns
joint position targets instead (used for the crawl gait).
"""
from __future__ import annotations

from collections import deque

import numpy as np

from mcdog.config import repo_root
from mcdog.dynamics.model import RobotModel


def load_mujoco(fixed_base: bool = False, torque_actuators: bool = True, damping: float | None = None,
                frictionloss: float | None = None, path=None):
    import mujoco
    # floating base: scene.xml (robot + floor), fixed base: the robot alone, hanging in the air
    default = "mcdog.xml" if fixed_base else "scene.xml"
    spec = mujoco.MjSpec.from_file(str(path or repo_root() / "sim" / "mujoco" / default))
    if fixed_base:
        for k in list(spec.keys):
            spec.delete(k)
        spec.delete(spec.joint("root"))
        spec.body("base_link").pos = [0.0, 0.0, 0.4]
    m = spec.compile()
    if torque_actuators:
        m.actuator_gainprm[:, :] = 0.0
        m.actuator_gainprm[:, 0] = 1.0
        m.actuator_biasprm[:, :] = 0.0
    if damping is not None:
        m.dof_damping[-12:] = damping
    if frictionloss is not None:
        m.dof_frictionloss[-12:] = frictionloss
    return m


class TorqueSim:
    def __init__(self, model: RobotModel, fixed_base: bool = False, rate: float = 500.0, delay: float = 0.0,
                 **kwargs):
        import mujoco
        self.mujoco = mujoco
        self.model = model
        self.fixed_base = fixed_base
        self.m = load_mujoco(fixed_base, **kwargs)
        self.d = mujoco.MjData(self.m)
        self.rate = rate
        self.delay = delay
        jid = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in model.joint_names]
        self.qj_idx = np.array([self.m.jnt_qposadr[j] for j in jid])
        self.uj_idx = np.array([self.m.jnt_dofadr[j] for j in jid])
        aid = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in model.joint_names]
        self.act_idx = np.array(aid)
        self._queue: deque = deque()
        self._tau = np.zeros(model.n_j)

    # state in the lecture coordinates q = (r, xi, q_j), u = (v, B_omega, q_j_dot)
    def set_state(self, q, u=None) -> None:
        u = np.zeros(self.model.n_u) if u is None else np.asarray(u)
        if not self.fixed_base:
            self.d.qpos[:7] = q[:7]
            self.d.qvel[:6] = u[:6]
        self.d.qpos[self.qj_idx] = q[7:]
        self.d.qvel[self.uj_idx] = u[6:]
        self.mujoco.mj_forward(self.m, self.d)

    def state(self) -> tuple[np.ndarray, np.ndarray]:
        if self.fixed_base:
            base_q = np.array([0.0, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0])
            base_u = np.zeros(6)
        else:
            base_q, base_u = self.d.qpos[:7].copy(), self.d.qvel[:6].copy()
        return (np.concatenate([base_q, self.d.qpos[self.qj_idx]]),
                np.concatenate([base_u, self.d.qvel[self.uj_idx]]))

    @property
    def time(self) -> float:
        return float(self.d.time)

    def run(self, controller, duration: float, log_every: int = 1) -> dict:
        """Run ``tau = controller(t, q, u)`` at ``rate`` Hz for ``duration`` s, applied after ``delay``."""
        dt = self.m.opt.timestep
        n_sub = max(1, int(round(1.0 / (self.rate * dt))))
        steps = int(round(duration / dt))
        log = {"t": [], "q": [], "u": [], "tau": []}
        for i in range(steps):
            if i % n_sub == 0:
                q, u = self.state()
                self._queue.append((self.time + self.delay, np.asarray(controller(self.time, q, u), float)))
            while self._queue and self._queue[0][0] <= self.time + 1e-12:
                self._tau = self._queue.popleft()[1]
            self.d.ctrl[self.act_idx] = self._tau
            self.mujoco.mj_step(self.m, self.d)
            if i % log_every == 0:
                q, u = self.state()
                log["t"].append(self.time)
                log["q"].append(q)
                log["u"].append(u)
                log["tau"].append(self._tau.copy())
        return {k: np.array(v) for k, v in log.items()}
