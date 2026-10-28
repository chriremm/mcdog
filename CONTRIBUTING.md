# Contributing to mcdog

Thanks for helping! Bug reports, build logs, photos of your robot, policies,
CAD improvements and code are all welcome.

## Ground rules

- **One robot description.** Geometry, masses and limits live in the URDF
  (`ros2/mcdog_description/urdf/mcdog.urdf`), hardware mapping and actuator
  model in `config/robot.yaml`. Do not copy numbers from these into code.
- **Generated files are generated.** Change the source (CAD export or
  `model/generator/params.py`) and re-run `tools/import_urdf.py` instead of
  editing `mcdog.urdf` by hand.
- **Never commit a robot's calibration** (`config/calibration.yaml` is git-ignored).
- Follow the [conventions](docs/conventions.md): REP-103 frames, joint names
  `<LEG>_<HAA|HFE|KFE>`, SI units.

## Development setup

```bash
pip install -e "python[dev]" pre-commit
pre-commit install            # ruff + basic checks on every commit
pytest python/tests tools/tests
python tools/import_urdf.py model/generator/urdf/quadruped_meshes.urdf --check-only
```

ROS 2 packages (Ubuntu 24.04 + ROS 2 Jazzy):

```bash
cd ros2 && colcon build --symlink-install && colcon test
```

Isaac Lab code needs a GPU and is not covered by the unit tests. If you change `sim/isaaclab/`,
run `scripts/check_asset.py` and a short training run (`--max_iterations 50`) locally
and say so in the pull request.

## Pull requests

1. Fork, create a branch, keep the change focused.
2. Make sure `ruff check .` and the tests pass.
3. Describe **what** changed and **how you tested it**: virtual servos, real
   hardware, simulation.
4. Hardware changes: include the updated export (STEP/STL/3MF) and the import
   report (`ros2/mcdog_description/urdf/mcdog.report.txt`).
5. Add yourself to [AUTHORS.md](AUTHORS.md).

By contributing you agree that your code is licensed under Apache-2.0 and your
hardware design files under CERN-OHL-P-2.0, like the rest of the project.

## Commit messages

Imperative mood, short summary line (≤ 72 chars), a body that explains *why*.
