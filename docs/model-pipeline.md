# Model pipeline: CAD → URDF → simulation and ROS

```mermaid
flowchart LR
    SW[model/cad<br/>SolidWorks] -->|SolidWorks to URDF Exporter| EX[model/export/]
    EX --> IMP[tools/import_urdf.py]
    REC[model/import.yaml<br/>names · fixes · limits · feet · masses · collisions] --> IMP
    IMP --> D[ros2/mcdog_description<br/>urdf/mcdog.urdf + meshes + report]
    IMP --> MJ[sim/mujoco/mcdog.xml<br/>actuated MuJoCo model]
    D --> ISAAC[Isaac Lab: spawned from the URDF]
    D --> ROS[ROS 2: robot_state_publisher, RViz]
    D --> TOOLS[mcdog-servo: joint limits]
```

There is exactly one robot description, `ros2/mcdog_description/urdf/mcdog.urdf`.
Isaac Lab spawns straight from it (a copy with absolute mesh paths is cached in
`~/.cache/mcdog/`), so there is **no manual USD conversion step**. The MuJoCo model is
generated from the same file.

## Exporting from SolidWorks

Use the [SolidWorks to URDF Exporter](http://wiki.ros.org/sw_urdf_exporter).

1. Open the top-level assembly **in the zero pose** (legs straight down, HAA 0).
2. One coordinate system per link **on its joint axis**, axes parallel to the assembly frame
   (+x forward, +y left, +z up), one reference axis per joint.
3. Link tree: `base_link` → 4 × (`<leg>_abduction` → `<leg>_hip` → `<leg>_knee`), with
   `<leg>` = `lf`, `rf`, `lb`, `rb`. All 12 joints **revolute**. The axis sign does not matter,
   the import flips it to the convention.
4. Limits: set them in the exporter, or leave 0..0 and they come from `model/import.yaml`.
5. Masses: assign materials. Missing parts (battery, electronics) go into `import.yaml`.
6. Export into `model/export/`, replacing its whole content.

Other names or another exporter (Onshape, Fusion 360): adapt `rename` in `model/import.yaml`.

## Importing

```bash
python tools/import_urdf.py --check-only   # check only
python tools/import_urdf.py                # check + write description, meshes, MuJoCo model
python tools/import_urdf.py --validate ros2/mcdog_description/urdf/mcdog.urdf
```

| Check | Fails when |
|---|---|
| names | any of the 17 links / 12 actuated joints is missing after renaming |
| structure | a joint connects the wrong links, foot not on a fixed joint |
| axes | HAA not ±x, HFE/KFE not ±y in `base_link` (the sign is fixed automatically) |
| limits | the range does not contain the zero pose |
| zero pose | feet not ≥ 0.1 m below the hips, legs on the wrong side |
| inertia | mass ≤ 0, non-positive or non-physical inertia (triangle inequality) |
| warnings | frames rotated against the body, legs not symmetric (> 2 mm), masses differ > 10 % between legs, empty meshes, mesh collisions |

The report is saved as `ros2/mcdog_description/urdf/mcdog.report.txt`. Commit it together
with the URDF.

## After every import

```bash
python sim/mujoco/stand_test.py                                   # stands? torques? self-collisions?
python sim/isaaclab/scripts/check_asset.py --headless             # same in Isaac Lab
ros2 launch mcdog_description display.launch.py                   # visual check with joint sliders
pytest python/tests tools/tests
```

Re-check the servo limits on the robot after a change of limits: `mcdog-servo calibrate`
writes the URDF limits into the servo EEPROM.

## Masses

The CAD masses are only as good as the materials assigned in SolidWorks. Corrections
without a new export, in `model/import.yaml → masses`:

- `links`: mass per link (`LF_hip`) or per segment for all legs (`thigh`). The inertia is
  scaled with it, the center of mass stays.
- `extra`: parts not in the CAD as solid boxes (battery, electronics, wiring).
- `total`: scale everything to the weighed robot.

The import report lists the mass per segment and the total.

## Collision geometry

RL needs simple shapes. With `collisions.mode: boxes` every link gets one box from its mesh
bounding box (shrunk by `box_scale`) and every foot a sphere at the ball center
(`feet.xyz`, `feet.radius`). `mesh` keeps the CAD meshes (slow), `keep` uses the export as is.
