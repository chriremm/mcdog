# model/: mechanical design

```
model/
├── generator/     parametric v1 design in Python (the current source of the URDF)
│   ├── params.py          all dimensions, materials, frames, limits (single source)
│   ├── *.py               CAD, URDF, analysis, MuJoCo check, renders
│   ├── build/             analysis reports, limits.json, preview images
│   ├── cad_out/           generated STEP/STL (assembly, parts, link meshes)
│   └── urdf/              generated URDFs (primitives / meshes)
├── cad/           native CAD sources (SolidWorks parts, assemblies, drawings)
├── export/        drop zone: CAD → URDF export of the final model (+ rename.yaml)
├── print/         print-ready files
│   ├── 3mf/               plates with slicer settings
│   └── stl/               single parts for other slicers (optional)
└── vendor/        third-party models (official Feetech STS3215 STEP)
```

## Where the URDF comes from

The robot description used by ROS 2 and Isaac Lab is **always**
`ros2/mcdog_description/urdf/mcdog.urdf`. It is produced by `tools/import_urdf.py`
from one of two sources:

| Source | Command |
|---|---|
| parametric generator (current) | `python tools/import_urdf.py model/generator/urdf/quadruped_meshes.urdf --collisions-from model/generator/urdf/quadruped.urdf --limits model/generator/build/limits.json` |
| final CAD export | `python tools/import_urdf.py model/export/mcdog/urdf/mcdog.urdf --rename model/export/rename.yaml --collisions-from model/generator/urdf/quadruped.urdf` |

The import checks names, axes, frames, masses, inertias and symmetry, and writes a
report next to the URDF. After an import:

```bash
./isaaclab.sh -p sim/isaaclab/scripts/check_asset.py --headless   # stands in sim?
ros2 launch mcdog_description display.launch.py                   # looks right?
```

The full CAD → URDF guide (export settings, naming, frames) is in
[docs/model-pipeline.md](../docs/model-pipeline.md).

## Print

| Part | Qty | Material | Orientation | ≈ g each |
|---|---:|---|---|---:|
| `body_tray` | 1 | PLA | bottom down | 100 |
| `body_lid` | 1 | PLA | flat | 42 |
| `body_fork_front`, `body_fork_hind` | 1 each | PLA | on the outer face of the fork plate | 38 |
| `hip_block_LF/RF/LH/RH` | 1 each | PLA | upside down on the top beam, supports in the cradle | 64 |
| `cover_HAA_LF/RF/LH/RH` | 1 each (2 strips) | PLA | flat | 3 |
| `cover_servo` | 8 (2 strips each) | PLA | flat | 2 |
| `thigh_half_horn` | 4 | PLA | flat on the outer arm face | 20 |
| `thigh_half_idler` | 4 | PLA | flat on the outer arm face | 26 |
| `shank` | 4 (identical) | PLA | on one cheek | 47 |
| `foot_TPU` | 4 | TPU 95A | peg up, 100 % infill | 8 |

Slicer: 0.4 mm nozzle, 0.2 mm layers, 4 perimeters, 5 top/bottom layers, 30 % gyroid.
The 3MF plates in `print/3mf/` contain these settings.

## License

The design files are licensed under [CERN-OHL-P-2.0](../LICENSE-HARDWARE), the Python
scripts in `generator/` under [Apache-2.0](../LICENSE). `vendor/` is third-party content,
see [NOTICE](../NOTICE).
