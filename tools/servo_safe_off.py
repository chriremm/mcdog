#!/usr/bin/env python3
"""Leave the servos in a defined, safe state: duty 0, torque off, OPERATING_MODE 0 (position),
each verified by reading back (mcdog.servo.robot.set_mode).

Run by mcdog.service before the stack starts (ExecStartPre: a power cut while the servo bridge
ran leaves OPERATING_MODE 2 in the EEPROM) and after it ended (ExecStopPost, also after a
crash: a servo in PWM mode keeps turning with its last duty when nobody writes to it).
Harmless in position mode. Exit code 1 if a servo could not be made safe (logged by systemd).

    python3 tools/servo_safe_off.py [--port /dev/mcdog_bus]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from mcdog.config import load_config  # noqa: E402
from mcdog.servo.bus import ServoBus  # noqa: E402
from mcdog.servo.robot import MODE_POSITION, ModeError, set_mode  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--port", help="default: /dev/mcdog_bus if it exists, else bus.port from robot.yaml")
args = ap.parse_args()
cfg = load_config(None)
port = args.port or ("/dev/mcdog_bus" if Path("/dev/mcdog_bus").exists() else cfg.bus["port"])
try:
    bus = ServoBus(port, int(cfg.bus["baudrate"]), 0.05)
except Exception as e:  # noqa: BLE001
    sys.exit(f"servo_safe_off: cannot open {port}: {e}")
try:
    switched = set_mode(bus, [j.id for j in cfg.joints], MODE_POSITION)
except ModeError as e:
    print(f"servo_safe_off: PROBLEM - {e}", file=sys.stderr)
    sys.exit(1)
print("servo_safe_off: duty 0, torque off, position mode (verified)"
      + (f", switched from PWM: ids {switched}" if switched else ""))
