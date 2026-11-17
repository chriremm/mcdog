#!/usr/bin/env python3
"""Replay the joint targets of an air recording (tools/actuator_excite.py air) in Isaac Lab with
the base fixed in the air, and compare the simulated joint angles with the measured ones.

    python sysid/actuator/replay_in_sim.py logs/actuator_data/npz/actuator_*_air.npz [--model pwm|position]

Prints per joint the RMS error between simulation and robot (deg) and the RMS of the motion.
"""
import argparse

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("npz")
ap.add_argument("--model", default="pwm", choices=["pwm", "position"])
ap.add_argument("--seconds", type=float, default=140.0)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import ArticulationCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402

from mcdog_lab.assets import MCDOG_CFG, actuator_cfg, pwm_actuator_cfg  # noqa: E402

d = np.load(args.npz, allow_pickle=True)
names = [str(n) for n in d["joint_names"]]
t_rec, q_tgt, q_rec = d["t"] - d["t"][0], d["q_target"], d["q"]
active = np.any(d["duty"] != 0, axis=1)


@configclass
class SceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = MCDOG_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=MCDOG_CFG.spawn.replace(fix_base=True),
        init_state=MCDOG_CFG.init_state.replace(pos=(0.0, 0.0, 0.5)),
        actuators={"legs": pwm_actuator_cfg() if args.model == "pwm" else actuator_cfg("delayed_dc_motor")},
    )


sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device="cuda:0"))
scene = InteractiveScene(SceneCfg(num_envs=1, env_spacing=2.0))
sim.reset()
robot = scene["robot"]
ids = [robot.joint_names.index(n) for n in names]
start = int(np.argmax(active))
q0 = torch.tensor(q_rec[start], dtype=torch.float32, device="cuda:0")[None]
jp = robot.data.default_joint_pos.clone()
jp[:, ids] = q0
robot.write_joint_state_to_sim(jp, torch.zeros_like(jp))
scene.reset()
t0 = t_rec[start]
sim_q, k = [], start
n_steps = int(min(args.seconds, t_rec[-1] - t0) / 0.005)
for step in range(n_steps):
    t = t0 + step * 0.005
    while k + 1 < len(t_rec) and t_rec[k + 1] <= t:
        k += 1
    tgt = robot.data.default_joint_pos.clone()
    tgt[:, ids] = torch.tensor(q_tgt[k], dtype=torch.float32, device="cuda:0")
    robot.set_joint_position_target(tgt)
    scene.write_data_to_sim()
    sim.step()
    scene.update(0.005)
    sim_q.append((t, robot.data.joint_pos[0, ids].cpu().numpy().copy()))

ts = np.array([s[0] for s in sim_q])
qs = np.array([s[1] for s in sim_q])
q_real = np.stack([np.interp(ts, t_rec, q_rec[:, i]) for i in range(12)], 1)
err = np.degrees(np.sqrt(np.mean((qs - q_real) ** 2, axis=0)))
mot = np.degrees(np.std(q_real, axis=0))
print(f"[replay] model {args.model}, {ts[-1] - ts[0]:.0f} s")
for i, n in enumerate(names):
    print(f"[replay] {n:8} RMS sim-real {err[i]:5.2f} deg   (motion RMS {mot[i]:5.1f} deg)", flush=True)
print(f"[replay] mean RMS (without RF_HFE) {np.mean([e for n, e in zip(names, err) if n != 'RF_HFE']):.2f} deg",
      flush=True)
app.close()
