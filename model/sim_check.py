"""
MuJoCo smoke test of the generated URDF:
  load, add floor + free base, PD-hold the stand pose with torque clipped to
  servo STALL torque, simulate 4 s, report height, torque use, self-contacts.
  pip install mujoco ; python sim_check.py [urdf]
"""
import sys
import numpy as np
import mujoco
import params as P

urdf = sys.argv[1] if len(sys.argv) > 1 else "urdf/quadruped.urdf"
spec = mujoco.MjSpec.from_file(urdf)
spec.option.timestep = 0.001
spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1], friction=[P.CONTACT["mu"], 0.005, 1e-4])
base = spec.body("base_link")
base.add_freejoint()
m = spec.compile()
d = mujoco.MjData(m)

stall = P.SERVO_VARIANTS[P.SERVO_VARIANT]["stall"]
jids = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in jids]
qdes = np.array([P.STAND[n.split("_")[1]] for n in names])
qadr = m.jnt_qposadr[jids]; vadr = m.jnt_dofadr[jids]

d.qpos[2] = 0.20
d.qpos[qadr] = qdes
kp, kd = 12.0, 0.15          # rough servo-like stiffness [Nm/rad], [Nms/rad]
peak = np.zeros(len(jids))
heights = []
for i in range(4000):
    tau = kp * (qdes - d.qpos[qadr]) - kd * d.qvel[vadr]
    tau = np.clip(tau, -stall, stall)
    d.qfrc_applied[:] = 0
    d.qfrc_applied[vadr] = tau
    mujoco.mj_step(m, d)
    if i > 1000:
        peak = np.maximum(peak, np.abs(tau))
    heights.append(d.qpos[2])

self_contacts = set()
for c in d.contact[:d.ncon]:
    b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
    if b1 and b2:
        self_contacts.add((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b1),
                           mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b2)))
feet = sum(1 for c in d.contact[:d.ncon] if m.geom_bodyid[c.geom1] == 0 or m.geom_bodyid[c.geom2] == 0)
print(f"model: nbody={m.nbody} njnt={m.njnt} total mass={sum(m.body_mass):.3f} kg")
print(f"base height: start {heights[0]:.3f}  end {heights[-1]:.4f} m  (drift last 1 s: {np.ptp(heights[-1000:])*1e3:.2f} mm)")
print(f"ground contacts at end: {feet}, self-contacts: {sorted(self_contacts) or 'none'}")
for k in ("HAA", "HFE", "KFE"):
    v = [peak[i] for i, n in enumerate(names) if n.endswith(k)]
    print(f"{k}: peak |tau| holding stand = {max(v):.3f} Nm  ({max(v)/stall*100:.0f} % of stall)")
