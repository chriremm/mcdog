# mcdog (Python package)

Hardware tools and robot runtime, independent of ROS:

| Module | |
|---|---|
| `mcdog.servo` | Feetech STS3215 protocol, control table, bus (sync read/write), virtual servos, calibration, `mcdog-servo` CLI |
| `mcdog.sysid` | excitation signals, recording, frequency response, servo model fit, `mcdog-sysid` CLI |
| `mcdog.config` | loads `config/robot.yaml`, `config/calibration.yaml` and the URDF joint limits |
| `mcdog.policy` | `deploy.yaml` spec, observation builder, ONNX runner |
| `mcdog.controller` | stand / walk / sit state machine with fall detection (used by the ROS node) |

```bash
pip install -e "python[dev]"          # + [policy] for onnxruntime, [plot] for matplotlib
mcdog-servo --help
mcdog-sysid --help
pytest python/tests
```

Guides: [servo setup](../docs/servo-setup.md) · [system identification](../docs/sim2real.md)
