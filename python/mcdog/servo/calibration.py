"""EEPROM setup and zero-pose calibration of the STS3215 servos."""
from __future__ import annotations

from ..config import JointConfig, RobotConfig
from .bus import ServoBus
from .protocol import ProtocolError
from .robot import tick_limits

MAX_HOMING_OFFSET = 2047  # 11-bit magnitude


def eeprom_defaults(cfg: RobotConfig) -> dict[str, int]:
    e = cfg.servo["eeprom"]
    return {
        "RETURN_DELAY": int(e["return_delay"]),
        "MAX_TEMPERATURE_LIMIT": int(e["max_temperature"]),
        "MAX_VOLTAGE_LIMIT": int(round(float(e["max_voltage"]) * 10)),
        "MIN_VOLTAGE_LIMIT": int(round(float(e["min_voltage"]) * 10)),
        "MAX_TORQUE_LIMIT": int(e["max_torque"]),
        "P_COEFFICIENT": int(e["p_coefficient"]),
        "D_COEFFICIENT": int(e["d_coefficient"]),
        "I_COEFFICIENT": int(e["i_coefficient"]),
        "OPERATING_MODE": 0,  # position servo mode
    }


def apply_eeprom_defaults(bus: ServoBus, servo_id: int, cfg: RobotConfig) -> dict[str, int]:
    values = eeprom_defaults(cfg)
    bus.write(servo_id, "TORQUE_ENABLE", 0)
    bus.write_eeprom(servo_id, values)
    return values


def reset_limits(bus: ServoBus, servo_id: int, ticks_per_rev: int = 4096) -> None:
    """Full range, no homing offset: the state of a servo before calibration."""
    bus.write_eeprom(servo_id, {"HOMING_OFFSET": 0, "MIN_POSITION_LIMIT": 0,
                                "MAX_POSITION_LIMIT": ticks_per_rev - 1})


def calibrate_zero(bus: ServoBus, j: JointConfig, center_tick: int = 2048, tolerance: int = 3) -> int:
    """The joint must be held in its URDF zero pose. Writes the homing offset
    so that this pose reads ``center_tick`` and returns the offset."""
    bus.write(j.id, "TORQUE_ENABLE", 0)
    bus.write_eeprom(j.id, {"HOMING_OFFSET": 0})
    raw = bus.read(j.id, "PRESENT_POSITION")
    offset = raw - center_tick
    if abs(offset) > MAX_HOMING_OFFSET:
        raise ProtocolError(f"{j.name}: offset {offset} out of range")
    bus.write_eeprom(j.id, {"HOMING_OFFSET": offset})
    after = bus.read(j.id, "PRESENT_POSITION")
    bus.write(j.id, "GOAL_POSITION", after)  # no stale goal from before the offset change
    bus.write(j.id, "TORQUE_ENABLE", 0)        # writing a goal switches the torque on: off again
    if abs(after - center_tick) > tolerance:
        raise ProtocolError(
            f"{j.name}: after writing offset {offset} the servo reads {after}, expected {center_tick}. "
            "Firmware with a different offset convention? Check docs/servo-setup.md"
        )
    j.homing_offset = offset
    j.zero_tick = center_tick
    j.calibrated = True
    return offset


def write_position_limits(bus: ServoBus, j: JointConfig, margin: float = 0.0,
                          ticks_per_rev: int = 4096) -> tuple[int, int]:
    """URDF joint limits -> servo EEPROM angle limits (hardware stop)."""
    lo, hi = tick_limits(j, margin, ticks_per_rev)
    bus.write_eeprom(j.id, {"MIN_POSITION_LIMIT": lo, "MAX_POSITION_LIMIT": hi})
    return lo, hi
