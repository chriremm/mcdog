"""In-memory STS3215 servos behind a fake serial port.

Lets every tool run without hardware (``mcdog-servo --virtual ...``) and backs
the unit tests. The model is deliberately simple: the shaft moves toward the
goal with a speed limit and a first-order lag; load is proportional to the
tracking error.
"""
from __future__ import annotations

import time

from . import registers as R
from .protocol import BROADCAST_ID, Instruction, ServoError, checksum, decode_sm, encode_sm

TICKS = 4096


def _factory_memory(servo_id: int) -> bytearray:
    mem = bytearray(128)

    def put(name: str, value: int) -> None:
        reg = R.get(name)
        mem[reg.address : reg.address + reg.size] = encode_sm(value, reg.sign_bit, reg.size)

    put("FIRMWARE_MAJOR", 3)
    put("FIRMWARE_MINOR", 10)
    put("MODEL_NUMBER", 777)
    put("ID", servo_id)
    put("BAUD_RATE", 0)
    put("RETURN_DELAY", 250)
    put("MIN_POSITION_LIMIT", 0)
    put("MAX_POSITION_LIMIT", 4095)
    put("MAX_TEMPERATURE_LIMIT", 70)
    put("MAX_VOLTAGE_LIMIT", 140)
    put("MIN_VOLTAGE_LIMIT", 40)
    put("MAX_TORQUE_LIMIT", 1000)
    put("P_COEFFICIENT", 32)
    put("D_COEFFICIENT", 32)
    put("TORQUE_LIMIT", 1000)
    put("LOCK", 1)
    return mem


class VirtualServo:
    max_speed = 3000.0  # tick/s
    tau = 0.03          # s, first-order lag

    def __init__(self, servo_id: int = 1, shaft_tick: float = 2048.0, voltage: float = 12.0):
        self.mem = _factory_memory(servo_id)
        self.shaft = float(shaft_tick)  # absolute encoder position (before homing offset)
        self.voltage = voltage
        self.temperature = 30
        self._t = time.monotonic()
        self._update_present()

    # -------------------------------------------------------------- registers
    def get(self, name: str) -> int:
        reg = R.get(name)
        return decode_sm(bytes(self.mem[reg.address : reg.address + reg.size]), reg.sign_bit)

    def set(self, name: str, value: int) -> None:
        reg = R.get(name)
        self.mem[reg.address : reg.address + reg.size] = encode_sm(int(value), reg.sign_bit, reg.size)

    @property
    def id(self) -> int:
        return self.mem[R.get("ID").address]

    def present(self) -> int:
        if self.get("OPERATING_MODE") == 2:  # PWM mode: raw encoder value, no homing offset
            return int(round(self.shaft)) % TICKS
        return int(round(self.shaft - self.get("HOMING_OFFSET"))) % TICKS

    # ------------------------------------------------------------- dynamics
    def step(self) -> None:
        now = time.monotonic()
        dt, self._t = now - self._t, now
        if self.get("TORQUE_ENABLE") == 1 and dt > 0 and self.get("OPERATING_MODE") == 2:
            # PWM mode: duty -> no-load speed, first-order lag; positive duty = smaller ticks
            v_goal = -self.get("GOAL_PWM") / 1000.0 * self.max_speed
            remaining, v = min(dt, 2.0), getattr(self, "velocity", 0.0)
            while remaining > 0:
                h = min(remaining, 0.001)
                v += (v_goal - v) * h / self.tau
                self.shaft += v * h
                remaining -= h
            self.velocity = v
            self.load = -self.get("GOAL_PWM")
        elif self.get("TORQUE_ENABLE") == 1 and dt > 0:
            goal = self.get("GOAL_POSITION")
            lo, hi = self.get("MIN_POSITION_LIMIT"), self.get("MAX_POSITION_LIMIT")
            if lo or hi:
                goal = min(max(goal, lo), hi)
            vmax = self.get("GOAL_VELOCITY") or self.max_speed
            remaining, v, err = min(dt, 2.0), 0.0, 0.0
            while remaining > 0:  # 1 ms sub-steps
                h = min(remaining, 0.001)
                err = goal - (self.shaft - self.get("HOMING_OFFSET"))
                v = max(-vmax, min(vmax, err / self.tau))
                self.shaft += v * h
                remaining -= h
            self.velocity = v
            torque_frac = min(1.0, abs(err) / 200.0) * self.get("TORQUE_LIMIT") / 1000.0
            self.load = int(1000 * torque_frac) * (1 if err >= 0 else -1)
        else:
            self.velocity = 0.0
            self.load = 0
        self._update_present()

    def _update_present(self) -> None:
        self.set("PRESENT_POSITION", self.present())
        self.set("PRESENT_VELOCITY", int(getattr(self, "velocity", 0.0)))
        self.set("PRESENT_LOAD", int(getattr(self, "load", 0)))
        self.set("PRESENT_VOLTAGE", int(round(self.voltage * 10)))
        self.set("PRESENT_TEMPERATURE", self.temperature)
        self.set("MOVING", 1 if abs(getattr(self, "velocity", 0.0)) > 1 else 0)
        self.set("PRESENT_CURRENT", abs(int(getattr(self, "load", 0))) // 4)

    def write(self, address: int, data: bytes) -> None:
        for i, b in enumerate(data):
            addr = address + i
            if addr == R.get("TORQUE_ENABLE").address and b == R.TORQUE_SET_CENTER:
                # Feetech "set current position as center"
                self.set("HOMING_OFFSET", int(round(self.shaft)) - 2048)
                continue
            if addr < R.get("TORQUE_ENABLE").address and addr != R.get("LOCK").address:
                if self.get("LOCK") and addr != R.get("ID").address:
                    continue  # EEPROM locked: silently ignored like the real servo
            self.mem[addr] = b
        # like the real STS3215 (measured 2026-11-07): writing a goal - GOAL_POSITION (42) or
        # GOAL_TIME / GOAL_PWM (44) - switches the torque on, in position and in PWM mode
        goals = (R.get("GOAL_POSITION").address, R.get("GOAL_PWM").address)
        if any(address <= g < address + len(data) for g in goals):
            self.mem[R.get("TORQUE_ENABLE").address] = 1


class VirtualSerial:
    """Serial-port stand-in connected to a set of :class:`VirtualServo`."""

    def __init__(self, servos: list[VirtualServo] | None = None):
        self.servos: list[VirtualServo] = servos if servos is not None else []
        self._rx = bytearray()
        self.is_open = True

    @classmethod
    def with_ids(cls, ids, **kw) -> VirtualSerial:
        return cls([VirtualServo(i, **kw) for i in ids])

    def by_id(self, servo_id: int) -> VirtualServo | None:
        for s in self.servos:
            if s.id == servo_id:
                return s
        return None

    # pyserial API subset
    def reset_input_buffer(self) -> None:
        self._rx.clear()

    def close(self) -> None:
        self.is_open = False

    def read(self, n: int = 1) -> bytes:
        out = bytes(self._rx[:n])
        del self._rx[:n]
        return out

    def write(self, data: bytes) -> int:
        """Like the real bus, several packets may come in one write (sync write + sync read)."""
        data = bytes(data)
        pos = 0
        while pos + 6 <= len(data) and data[pos:pos + 2] == b"\xff\xff":
            end = pos + 4 + data[pos + 3]
            self._write_one(data[pos:end])
            pos = end
        return len(data)

    def _write_one(self, data: bytes) -> int:
        if len(data) < 6 or data[:2] != b"\xff\xff":
            return len(data)
        sid, length, instr = data[2], data[3], data[4]
        params = data[5 : 4 + length - 1]
        if checksum(data[2 : 4 + length - 1]) != data[3 + length]:
            return len(data)
        for s in self.servos:
            s.step()
        if instr == Instruction.SYNC_WRITE:
            addr, size = params[0], params[1]
            for k in range(2, len(params), size + 1):
                s = self.by_id(params[k])
                if s:
                    s.write(addr, params[k + 1 : k + 1 + size])
            return len(data)
        if instr == Instruction.SYNC_READ:
            addr, size = params[0], params[1]
            for target in params[2:]:
                s = self.by_id(target)
                if s:
                    self._reply(s, bytes(s.mem[addr : addr + size]))
            return len(data)
        targets = self.servos if sid == BROADCAST_ID else [s for s in self.servos if s.id == sid]
        for s in targets:
            if instr == Instruction.PING:
                self._reply(s)
            elif instr == Instruction.READ:
                addr, size = params[0], params[1]
                self._reply(s, bytes(s.mem[addr : addr + size]))
            elif instr == Instruction.WRITE:
                s.write(params[0], params[1:])
                if sid != BROADCAST_ID:
                    self._reply(s)
        return len(data)

    def _reply(self, s: VirtualServo, params: bytes = b"") -> None:
        sid = s.id
        err = ServoError(0)
        if s.voltage * 10 < s.get("MIN_VOLTAGE_LIMIT"):
            err |= ServoError.VOLTAGE
        body = bytes([sid, len(params) + 2, int(err)]) + params
        self._rx += b"\xff\xff" + body + bytes([checksum(body)])
