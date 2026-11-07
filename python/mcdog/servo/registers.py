"""STS3215 control table (memory map).

Addresses follow the Feetech STS3215 memory table (same layout as used by
Feetech's FD software and the SCServo SDK). EEPROM registers survive power
cycles and can only be written after unlocking (``LOCK = 0``).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Register:
    name: str
    address: int
    size: int
    eeprom: bool = False
    writable: bool = True
    sign_bit: int | None = None
    unit: str = ""


_REGS = [
    # ---- EEPROM ---------------------------------------------------------------
    Register("FIRMWARE_MAJOR", 0, 1, True, False),
    Register("FIRMWARE_MINOR", 1, 1, True, False),
    Register("MODEL_NUMBER", 3, 2, True, False),
    Register("ID", 5, 1, True),
    Register("BAUD_RATE", 6, 1, True),
    Register("RETURN_DELAY", 7, 1, True, unit="2 us"),
    Register("RESPONSE_STATUS_LEVEL", 8, 1, True),
    Register("MIN_POSITION_LIMIT", 9, 2, True, unit="tick"),
    Register("MAX_POSITION_LIMIT", 11, 2, True, unit="tick"),
    Register("MAX_TEMPERATURE_LIMIT", 13, 1, True, unit="degC"),
    Register("MAX_VOLTAGE_LIMIT", 14, 1, True, unit="0.1 V"),
    Register("MIN_VOLTAGE_LIMIT", 15, 1, True, unit="0.1 V"),
    Register("MAX_TORQUE_LIMIT", 16, 2, True, unit="0.1 %"),
    Register("PHASE", 18, 1, True),
    Register("UNLOADING_CONDITION", 19, 1, True),
    Register("LED_ALARM_CONDITION", 20, 1, True),
    Register("P_COEFFICIENT", 21, 1, True),
    Register("D_COEFFICIENT", 22, 1, True),
    Register("I_COEFFICIENT", 23, 1, True),
    Register("MIN_STARTUP_FORCE", 24, 2, True, unit="0.1 %"),
    Register("CW_DEAD_ZONE", 26, 1, True, unit="tick"),
    Register("CCW_DEAD_ZONE", 27, 1, True, unit="tick"),
    Register("PROTECTION_CURRENT", 28, 2, True, unit="6.5 mA"),
    Register("ANGULAR_RESOLUTION", 30, 1, True),
    Register("HOMING_OFFSET", 31, 2, True, sign_bit=11, unit="tick"),
    Register("OPERATING_MODE", 33, 1, True),
    Register("PROTECTIVE_TORQUE", 34, 1, True, unit="%"),
    Register("PROTECTION_TIME", 35, 1, True, unit="10 ms"),
    Register("OVERLOAD_TORQUE", 36, 1, True, unit="%"),
    Register("VELOCITY_P", 37, 1, True),
    Register("OVER_CURRENT_PROTECTION_TIME", 38, 1, True, unit="10 ms"),
    Register("VELOCITY_I", 39, 1, True),
    # ---- SRAM -----------------------------------------------------------------
    Register("TORQUE_ENABLE", 40, 1),
    Register("ACCELERATION", 41, 1, unit="100 tick/s^2"),
    Register("GOAL_POSITION", 42, 2, sign_bit=15, unit="tick"),
    Register("GOAL_TIME", 44, 2, unit="ms"),
    # same address in OPERATING_MODE 2 (PWM, open loop): motor duty 0..1000 (= 100 %), bit 10 = sign
    Register("GOAL_PWM", 44, 2, sign_bit=10, unit="0.1 %"),
    Register("GOAL_VELOCITY", 46, 2, sign_bit=15, unit="tick/s"),
    Register("TORQUE_LIMIT", 48, 2, unit="0.1 %"),
    Register("LOCK", 55, 1),
    Register("PRESENT_POSITION", 56, 2, writable=False, sign_bit=15, unit="tick"),
    Register("PRESENT_VELOCITY", 58, 2, writable=False, sign_bit=15, unit="tick/s"),
    Register("PRESENT_LOAD", 60, 2, writable=False, sign_bit=10, unit="0.1 %"),
    Register("PRESENT_VOLTAGE", 62, 1, writable=False, unit="0.1 V"),
    Register("PRESENT_TEMPERATURE", 63, 1, writable=False, unit="degC"),
    Register("STATUS", 65, 1, writable=False),
    Register("MOVING", 66, 1, writable=False),
    Register("PRESENT_CURRENT", 69, 2, writable=False, sign_bit=15, unit="6.5 mA"),
]

REGISTERS: dict[str, Register] = {r.name: r for r in _REGS}

# Block read by the servo bridge in one SYNC_READ: position .. temperature
STATE_BLOCK_ADDRESS = 56
STATE_BLOCK_SIZE = 8
# the same block up to Present_Current (69..70): position .. temperature, status, moving, current
CURRENT_BLOCK_SIZE = 15

BAUD_RATES = {
    1_000_000: 0,
    500_000: 1,
    250_000: 2,
    128_000: 3,
    115_200: 4,
    76_800: 5,
    57_600: 6,
    38_400: 7,
}

TORQUE_OFF = 0
TORQUE_ON = 1
TORQUE_SET_CENTER = 128  # writing 128 to TORQUE_ENABLE sets the current position to 2048


def get(name_or_reg: str | Register) -> Register:
    if isinstance(name_or_reg, Register):
        return name_or_reg
    try:
        return REGISTERS[name_or_reg.upper()]
    except KeyError:
        raise KeyError(f"unknown register {name_or_reg!r}") from None
