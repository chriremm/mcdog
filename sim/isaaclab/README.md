# mcdog_lab: Isaac Lab extension

```
mcdog_lab/
├── paths.py                    repo / robot.yaml lookup, URDF copy with absolute mesh paths
├── assets/mcdog.py             ArticulationCfg from the URDF + STS3215 actuator model
└── tasks/locomotion/velocity/  Mcdog-Velocity-{Flat,Rough}[-Play]-v0, RSL-RL PPO configs
scripts/
├── check_asset.py              does the robot stand? masses, joints, torques
├── train.py                    RSL-RL PPO training
├── play.py                     play + export policy.onnx and deploy.yaml
└── sysid_replay.py             replay a real mcdog-sysid recording, grid-search kp/kd
```

```bash
./isaaclab.sh -p -m pip install -e /path/to/mcdog/sim/isaaclab
./isaaclab.sh -p /path/to/mcdog/sim/isaaclab/scripts/train.py --task Mcdog-Velocity-Flat-v0 --headless
```

Full guide: [docs/simulation.md](../../docs/simulation.md), sim-to-real: [docs/sim2real.md](../../docs/sim2real.md).
