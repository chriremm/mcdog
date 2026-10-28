# Model pipeline: CAD → URDF → simulation and ROS

```mermaid
flowchart LR
    GEN[model/generator<br/>params.py] -->|urdf_gen.py| GU[generator URDF]
    SW[model/cad<br/>SolidWorks] -->|URDF exporter| EX[model/export/]
    GU --> IMP[tools/import_urdf.py<br/>rename · meshes · collisions · limits · checks]
    EX --> IMP
    IMP --> D[ros2/mcdog_description/urdf/mcdog.urdf<br/>+ meshes + report]
    D --> ISAAC[Isaac Lab: spawned from the URDF]
    D --> ROS[ROS 2: robot_state_publisher, RViz]
    D --> TOOLS[mcdog-servo: joint limits]
```

There is exactly one robot description, `ros2/mcdog_description/urdf/mcdog.urdf`.
Everything reads it. Isaac Lab spawns straight from it (a copy with absolute mesh paths is
cached in `~/.cache/mcdog/`), so **there is no manual USD conversion step**.

## Exporting the final model from SolidWorks

Use the [SolidWorks to URDF Exporter](http://wiki.ros.org/sw_urdf_exporter) (or Onshape-to-robot,
Fusion360 URDF exporters; the import tool does not care).

1. Open the top-level assembly **in the zero pose** (legs straight down, HAA 0).
2. Create one coordinate system per link **on the joint axis**, axes parallel to the
   assembly frame (+x forward, +y left, +z up), and one reference axis per joint.
3. Link tree: `base_link` → 4 × (`hip` → `thigh` → `shank` → `foot`). Joint types: HAA/HFE/KFE
   `revolute`, foot `fixed`. Axis direction: **+x for HAA, +y for HFE/KFE on every leg**.
4. Name links and joints by the convention (`LF_HAA`, `LF_hip`, …). If the exporter forces other
   names, list them in `model/export/rename.yaml`.
5. Joint limits: leave them empty. The import fills them from
   `model/generator/build/limits.json` if missing, effort/velocity from `config/robot.yaml`.
6. Make sure the masses are real (materials assigned, or override with measured masses).
   The import fails on zero/negative masses or impossible inertias.
7. Export the package into `model/export/mcdog/`.

## Importing

```bash
python tools/import_urdf.py model/export/mcdog/urdf/mcdog.urdf \
    --rename model/export/rename.yaml \
    --collisions-from model/generator/urdf/quadruped.urdf
```

| Check | Fails when |
|---|---|
| names | any of the 17 links / 12 actuated joints is missing |
| structure | a joint connects the wrong links, foot not on a fixed joint |
| axes | HAA not +x, HFE/KFE not +y (in `base_link`) |
| limits | the range does not contain the zero pose |
| zero pose | feet not ≥ 0.1 m below the hips, legs on the wrong side |
| inertia | mass ≤ 0, non-positive or non-physical inertia (triangle inequality) |
| warnings | frames not parallel, legs not symmetric (> 2 mm), masses differ > 10 % between legs, mesh collisions |

Use `--check-only` to validate without writing. The report is saved as
`ros2/mcdog_description/urdf/mcdog.report.txt`. Commit it together with the URDF.

## After every import

```bash
ros2 launch mcdog_description display.launch.py                    # visual check, joint sliders
./isaaclab.sh -p sim/isaaclab/scripts/check_asset.py --headless    # stands, mass, height
pytest python/tests tools/tests                                    # limits used by the servo tools
```

Then re-check the servo limits on the robot: `mcdog-servo calibrate` writes the new URDF
limits into the servo EEPROM.

## Collision geometry

RL needs simple, convex collision shapes. The generator's boxes + foot spheres are a good
default (`--collisions-from`). If you model your own, use one sphere per foot (radius =
TPU foot radius) and boxes/capsules for thigh, shank and body.
