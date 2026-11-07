#!/usr/bin/env python3
"""Leave the servos safe after the robot stack ended (systemd ExecStopPost, also after a crash):
duty 0, torque off, OPERATING_MODE 0 (position). A servo in PWM mode keeps turning with its last
duty when nobody writes to it any more, so this must run whenever the servo bridge is gone.
Does nothing harmful in position mode. Errors per servo are reported, never raised."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from mcdog.config import load_config  # noqa: E402
from mcdog.servo.bus import ServoBus  # noqa: E402

cfg = load_config(None)
try:
    bus = ServoBus(cfg.bus["port"], int(cfg.bus["baudrate"]), 0.05)
except Exception as e:  # noqa: BLE001
    sys.exit(f"servo_safe_off: cannot open {cfg.bus['port']}: {e}")
ids = [j.id for j in cfg.joints]
for _ in range(2):  # sync writes get no reply: send twice
    bus.sync_write("GOAL_PWM", {i: 0 for i in ids})
    bus.sync_write("TORQUE_ENABLE", {i: 0 for i in ids})
bad = []
for i in ids:
    try:
        if bus.read(i, "OPERATING_MODE") != 0:
            bus.write_eeprom(i, {"OPERATING_MODE": 0})
        if bus.read(i, "TORQUE_ENABLE") != 0:
            bad.append(f"id {i}: torque still on")
    except Exception as e:  # noqa: BLE001
        bad.append(f"id {i}: {e}")
print("servo_safe_off: duty 0, torque off, position mode" + (" - problems: " + "; ".join(bad) if bad else ""))
