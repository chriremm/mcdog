"""Replay a real actuator recording (mcdog-sysid) in Isaac Lab and compare.

    ./isaaclab.sh -p sim/isaaclab/scripts/sysid_replay.py sysid/LF_KFE/cv_chirp.csv --headless
    ./isaaclab.sh -p sim/isaaclab/scripts/sysid_replay.py sysid/LF_KFE/prbs.csv --headless \
        --kp 4 6 8 12 --kd 0.1 0.25 0.5          # grid search, one environment per combination

The robot is fixed in the air (like on the stand), all other joints hold the
stand pose and the recorded command is played on the recorded joint at the
recorded rate (zero-order hold). Prints the position RMS error per gain
combination; the best one goes into config/robot.yaml -> actuator.
"""
import argparse
import itertools
import json

import numpy as np
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("csv")
parser.add_argument("--kp", type=float, nargs="*", help="stiffness values to try (default: robot.yaml)")
parser.add_argument("--kd", type=float, nargs="*", help="damping values to try (default: robot.yaml)")
parser.add_argument("--delay", type=float, default=None, help="s, command delay (default: actuator.latency)")
parser.add_argument("--out", help="write simulated trajectories to this .npz")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils  # noqa: E402
import torch  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402

from mcdog_lab.assets import MCDOG_CFG  # noqa: E402
from mcdog_lab.paths import robot_config  # noqa: E402


def load_recording(path):
    lines = open(path).read().splitlines()
    meta = json.loads(lines[0][1:]) if lines[0].startswith("#") else {}
    body = lines[1:] if meta else lines
    header = body[0].split(",")
    data = np.loadtxt(body[1:], delimiter=",", ndmin=2)
    return meta, {h: data[:, i] for i, h in enumerate(header)}


@configclass
class ReplaySceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))
    robot = MCDOG_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


def main():
    meta, rec = load_recording(args_cli.csv)
    joint = meta["joint"]
    act = robot_config()["actuator"]
    kps = args_cli.kp or [act["stiffness"]]
    kds = args_cli.kd or [act["damping"]]
    combos = list(itertools.product(kps, kds))
    delay = act.get("latency", 0.0) if args_cli.delay is None else args_cli.delay

    scene_cfg = ReplaySceneCfg(num_envs=len(combos), env_spacing=1.0)
    scene_cfg.robot.spawn.articulation_props.fix_root_link = True
    scene_cfg.robot.init_state.pos = (0.0, 0.0, 0.5)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.002, device=args_cli.device))
    scene = InteractiveScene(scene_cfg)
    sim.reset()
    robot = scene["robot"]
    jid = robot.find_joints(joint)[0][0]
    legs = robot.actuators["legs"]
    local = legs.joint_indices.index(jid) if isinstance(legs.joint_indices, list) else \
        int((legs.joint_indices == jid).nonzero()[0])
    for i, (kp, kd) in enumerate(combos):
        legs.stiffness[i, local] = kp
        legs.damping[i, local] = kd

    t_rec, q_cmd = rec["t"], rec["q_cmd"]
    q0 = float(rec["q"][0])
    target = robot.data.default_joint_pos.clone()
    target[:, jid] = q0
    state = robot.data.default_joint_pos.clone()
    state[:, jid] = q0
    robot.write_joint_state_to_sim(state, torch.zeros_like(state))
    dt = sim.get_physics_dt()
    t = 0.0
    ts, qs = [], []
    while t < t_rec[-1] and simulation_app.is_running():
        # zero-order hold of the recorded command, shifted by the bus latency
        k = max(0, int(np.searchsorted(t_rec, t - delay, side="right")) - 1)
        target[:, jid] = float(q_cmd[k])
        robot.set_joint_position_target(target)
        scene.write_data_to_sim()
        sim.step()
        scene.update(dt)
        t += dt
        ts.append(t)
        qs.append(robot.data.joint_pos[:, jid].cpu().numpy())
    ts, qs = np.array(ts), np.array(qs)
    q_meas = np.interp(ts, t_rec, rec["q"])
    rms = np.degrees(np.sqrt(np.mean((qs - q_meas[:, None]) ** 2, axis=0)))
    print(f"[mcdog] replay of {args_cli.csv} on {joint} ({meta.get('signal')}), delay {delay*1e3:.0f} ms")
    for (kp, kd), e in sorted(zip(combos, rms), key=lambda x: x[1]):
        print(f"           kp {kp:7.3f}  kd {kd:6.3f}  ->  rms {e:6.2f} deg")
    best = combos[int(np.argmin(rms))]
    print(f"[mcdog] best: actuator.stiffness {best[0]}, actuator.damping {best[1]}")
    if args_cli.out:
        np.savez(args_cli.out, t=ts, q_sim=qs, q_meas=q_meas, combos=np.array(combos))


if __name__ == "__main__":
    main()
    simulation_app.close()
