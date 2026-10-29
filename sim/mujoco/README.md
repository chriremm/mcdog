# MuJoCo model

| File | |
|---|---|
| `mcdog.xml` | robot with 12 position actuators, IMU sensors, `stand` keyframe. **Generated**, do not edit |
| `scene.xml` | floor + light, includes `mcdog.xml` |
| `stand_test.py` | does the model stand? (contacts, self-collisions, torques) |

`mcdog.xml` is written by `python tools/import_urdf.py` (or `python tools/urdf_to_mjcf.py` for
the current description). Actuator gains, torque limit, joint damping, armature and friction come
from `config/robot.yaml → actuator / servo`. Meshes are referenced from
`ros2/mcdog_description/meshes/`.

```bash
pip install mujoco
python sim/mujoco/stand_test.py [--view]
python -m mujoco.viewer --mjcf sim/mujoco/scene.xml    # actuator sliders in the right panel
```

Actuator: `tau = kp (ctrl − q) − kd q̇`, clipped to ± stall torque (the DC-motor torque-speed
curve of the Isaac Lab model is not reproduced here).
