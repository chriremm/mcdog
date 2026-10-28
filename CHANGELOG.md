# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Parametric v1 mechanical design (`model/generator/`) with URDF, STEP and print files.
- Repository layout for an open source release: config, Python package, ROS 2, Isaac Lab, docs, BOM.
- `config/robot.yaml` as single source of truth for servo IDs, signs, safety limits, poses and actuator model.
- `mcdog-servo` CLI for the Feetech STS3215: ID assignment, EEPROM setup, calibration,
  sign check, range test, live monitor, system identification; virtual servos for testing.
- `tools/import_urdf.py` to import and validate the final CAD URDF.
- ROS 2 Jazzy packages `mcdog_description`, `mcdog_driver`, `mcdog_control`, `mcdog_bringup`.
- Isaac Lab extension `mcdog_lab` with flat/rough velocity tasks, training, play and ONNX export.
