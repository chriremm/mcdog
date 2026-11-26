# model/: mechanical design

```
model/
├── cad/           SolidWorks sources (parts, sub-assemblies, top-level assembly)
├── export/        raw output of the SolidWorks to URDF exporter (replace it on every export)
│   ├── urdf/assembly.urdf
│   └── meshes/*.STL
├── import.yaml    recipe: how the export becomes the robot description
├── print/3mf/     print-ready plates
└── vendor/        models of bought parts (servo model: download, see vendor/README.md)
```

Nothing in here is read directly by the simulation or by ROS. The robot description
everything uses is generated from `export/` with `import.yaml`:

```
model/export/ + model/import.yaml ──tools/import_urdf.py──▶ ros2/mcdog_description/urdf/mcdog.urdf (+ meshes)
                                                       └──▶ sim/mujoco/mcdog.xml
```

## Changing or swapping a part

1. Change the part in `cad/` (keep the link frames: origin on the joint axis, axes parallel
   to the body frame at the zero pose, see [docs/conventions.md](../docs/conventions.md)).
2. Export with the SolidWorks to URDF exporter and **replace the whole content of `export/`**
   (delete the old `meshes/` first so no stale files remain).
3. Run the import and the checks:

```bash
python tools/import_urdf.py              # writes the description + MuJoCo model and a report
python sim/mujoco/stand_test.py          # does it stand?
```

4. Commit `model/`, `ros2/mcdog_description/` and `sim/mujoco/mcdog.xml` together.

Everything that is not in the CAD lives in `import.yaml` and needs no new export:

| Section | What |
|---|---|
| `source` | path of the exported URDF |
| `rename` | how exported names map to the convention (`lf_abduction` → `LF_hip`, `lf_hip` → `LF_thigh`, `lf_knee` → `LF_shank`) |
| `fixes` | flip joint axes exported with the wrong sign, fixed → revolute |
| `joint_limits` | limits for joints the export leaves at 0..0 |
| `feet` | foot ball center and radius (contact sphere for the simulation) |
| `masses` | per-part corrections, extra parts not in CAD (battery, electronics, …), total weight |
| `collisions` | simple boxes from the mesh bounding boxes (fast, stable for RL) |

The report of the last import is `ros2/mcdog_description/urdf/mcdog.report.txt`.

## Exporter settings (SolidWorks to URDF Exporter)

- Assembly in the **zero pose**: all legs straight down, hip ab/adduction 0.
- Link tree per leg: `base_link` → `<leg>_abduction` → `<leg>_hip` → `<leg>_knee`
  (`<leg>` = `lf`, `rf`, `lb`, `rb`). The foot ball is part of the knee link.
- All three joints of a leg are **revolute**. Axis sign does not matter (fixed on import),
  but the axis must be the x axis (abduction) or the y axis (hip, knee) of the body.
- One coordinate system per link on its joint axis, axes parallel to the body frame.
- Assign materials (PLA ≈ 1.24 g/cm³, ~1.05 effective with infill) and 55 g per servo,
  or correct the masses in `import.yaml → masses`.

## Print

Plates with settings are in `print/3mf/`. Defaults: 0.4 mm nozzle, 0.2 mm layers,
4 perimeters, 5 top/bottom layers, 30 % gyroid. Feet in TPU 95A with 100 % infill.
**PLA rules:** only screw into PLA through heat-set inserts, give the servos large contact
areas, PLA creeps and softens from about 55 °C.

## License

Design files: [CERN-OHL-P-2.0](../LICENSE-HARDWARE). `vendor/` partly holds third-party
content under its own licence, see [NOTICE](../NOTICE) and [vendor/README.md](vendor/README.md).
