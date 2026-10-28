# Parametric generator: quadruped v1.1 with 12 × Feetech STS3215 (12 V), 3 DoF per leg

A minimalist robot dog. Goals: large range of motion, all load-bearing parts FDM-printed
in PLA, **every servo supported on both sides** (horn + idler disc → fork/clevis at every
joint). The servo geometry comes from the official `../vendor/sts3215.step`.

## Key figures

| | |
|---|---|
| Total mass | 2.05 kg (servos 0.66 kg, PLA ≈ 0.9 kg, 3S 1300 mAh battery 0.12 kg) |
| Size (zero pose) | 279 × 247 × 258 mm (L × W × H) |
| Leg lengths | thigh 100 mm, shank 100 mm (axis → foot center) |
| Stand height (stand pose) | 182 mm body center above ground (MuJoCo) |
| Hip spacing / track | 212 mm lengthwise, feet 182 mm apart |
| Range of motion (URDF) | HAA −84…+90°, HFE −129…+132°, KFE ±144° |
| Servo | STS3215 **C018, 12 V**, 30 kg·cm stall |

The range of motion is collision-free against the robot's own leg and body (1.5 mm
clearance, 5° margin), cable plugs included. Leg-to-leg contacts depend on the gait and
are handled by collision in the simulator.

## Coordinate frames

* **base_link**: origin in the center of the body tray. **+x forward, +y left, +z up** (REP-103).
* All link frames are parallel to base_link at the zero pose, so every `<joint>` has `rpy="0 0 0"`.
* Every link frame lies **on the servo shaft, in the mid-plane of the servo case**
  (case faces at ±15.9 mm).
* Zero pose: all legs straight down.

| Joint | Axis | Origin in parent frame (LF) | + direction |
|---|---|---|---|
| `LF_HAA` | +x | (106.0, 52.0, 0) mm in base_link | leg rolls counter-clockwise (seen from behind) |
| `LF_HFE` | +y | (0, 39.2, −20) mm in LF_hip | foot swings backward |
| `LF_KFE` | +y | (0, 0, −100) mm in LF_thigh | shank swings backward |
| `LF_foot_fixed` | – | (0, 0, −100) mm in LF_shank | foot sphere center |

The other legs are mirrored: x sign for hind, y sign for right.

**All horns point inward** (toward the body or the leg center), the cable plugs outward.
Servo sign: `q_servo = SIGN · q_urdf + offset` with SIGN = −1 for front HAA, +1 for hind HAA,
−1 for left HFE/KFE, +1 for right HFE/KFE (`params.SERVO_SIGN`, also in `config/robot.yaml`).

## Joint construction

| Joint | Servo case sits in | Horn (inside) | Idler (outside, 9.8 mm standoff for the plugs) |
|---|---|---|---|
| HAA | U-frame of the hip block | tray end wall | fork plate with center web |
| HFE | cradle in the hip block | thigh inside | thigh outside |
| KFE | cradle in the shank | thigh inside | thigh outside |

**Cradle** = side cheeks + back pad (2 × M2 into the back) + **cover strips** on the horn
side (4 × M2 into the front, 4 × M2 into the cheeks). The servo is screwed to the strips
and then slid into the cradle from the front. That is the only way the plugs at the back
get past.

The thigh is a closed box made of two halves, joined with 2 × M3 through the web. It
carries 4 servo flanges.

## Printed parts (`cad_out/parts/`, every part in its link frame)

Part list, quantities and print settings: [`../README.md#print`](../README.md#print).
Masses are estimates.

**PLA rules:** only screw into PLA through heat-set inserts. Give the servos large contact
areas. PLA creeps and softens from about 55 °C, and the servos get warm. The weakest part
is the top beam of the hip block (see `build/report.txt`).

## Checks (reproducible)

| Script | checks |
|---|---|
| `analysis.py` | masses, inertias, collision sweep → `build/limits.json`, torques, stresses, URDF FK (error 1e-16 m) |
| `tools_interference.py` | exact interference of the real servo geometry with the printed parts (OpenCascade) |
| `sim_check.py` | MuJoCo: stands stably, no self-collision, knee at 13 % of stall |

**Torques (12 V, stall 2.94 Nm), knee as the most loaded joint:**

| Load case | Torque | Share of stall |
|---|---|---|
| standing on 4 legs | 0.32 Nm | 11 % |
| trot on 2 legs | 0.65 Nm | 22 % |
| landing on 1 leg, 3 g | 1.29 Nm | 44 % |

A full 3S pack is 12.6 V: check the maximum allowed voltage of the C018 in the datasheet.

## Workflow with SolidWorks

1. Open `cad_out/assembly.step`. It contains all printed parts and 12 × STS3215, one
   sub-assembly per URDF link, in the zero pose.
2. The single parts in `cad_out/parts/` are in their link frame: origin = joint point.
3. Add details: fillets, pockets to save weight, cable channels, insert and head pockets,
   print supports.
4. **Do not change:**
   * part origins and joint axes
   * servo seats
   * arm faces at +21.0 mm (horn) and −27.5 mm (idler)
   * clearance around the discs (r 11 mm) and the plugs
5. Masses back into the URDF: export with the SolidWorks-to-URDF exporter into
   `../export/` and import with `tools/import_urdf.py` (see `docs/model-pipeline.md`).
6. Make fundamental changes in `params.py` and regenerate everything.

```bash
cd model/generator
pip install build123d mujoco numpy matplotlib
python analysis.py && python cad.py && python urdf_gen.py --limits build/limits.json \
  && cp cad_out/meshes/*.stl urdf/meshes/ \
  && python urdf_gen.py --meshes --limits build/limits.json -o urdf/quadruped_meshes.urdf \
  && python sim_check.py && python render.py && python tools_interference.py
cd ../.. && python tools/import_urdf.py model/generator/urdf/quadruped_meshes.urdf \
  --collisions-from model/generator/urdf/quadruped.urdf --limits model/generator/build/limits.json
```

## Files

```
params.py             all dimensions, materials, frames, limits (single source)
model.py              kinematics + mass model, cradles/forks as primitives
cad.py                build123d → cad_out/ (parts, link meshes, full assembly)
urdf_gen.py           → urdf/quadruped.urdf (primitives) / quadruped_meshes.urdf (meshes)
analysis.py           range of motion, torques, stresses, URDF check → build/
tools_interference.py exact interference check
sim_check.py          MuJoCo stand test
render.py             preview images → build/
../vendor/sts3215.step official servo model
```

## Still to check on the real servo

* Depth and thread of the M2 holes in the case front and back. The vendor STEP shows
  only 1.5 mm, probably simplified.
* Whether the idler disc is included and which hole pattern it has
  (STEP: 4 × Ø2.5 on a 14 mm pitch circle).
* Cable routing: the plugs are on the outside. About 6 mm of bend room is planned for
  the cables between standoff and arm.
* `<dynamics>` (damping and friction) in the URDF are placeholders. Identify them with
  `mcdog-sysid` (docs/sim2real.md).
