"""Half-duplex servo bus over a USB-UART (Waveshare Bus Servo Driver HAT / Adapter, FE-URT-1)."""
from __future__ import annotations

import time
from collections.abc import Iterable, Mapping
from contextlib import contextmanager

from . import registers as R
from .protocol import (
    BROADCAST_ID,
    Instruction,
    ProtocolError,
    ServoError,
    StatusPacket,
    TimeoutError_,
    build_packet,
    decode_sm,
    encode_sm,
    parse_packet,
)


class ServoBus:
    """Feetech STS bus.

    ``port`` may be a device path or an already opened serial-like object
    (anything with ``write``, ``read``, ``reset_input_buffer`` and ``close``),
    e.g. :class:`mcdog.servo.virtual.VirtualSerial`.
    """

    def __init__(self, port, baudrate: int = 1_000_000, timeout: float = 0.02):
        if isinstance(port, str):
            import serial  # pyserial, imported lazily so tests run without it

            self.ser = serial.Serial(port, baudrate=baudrate, timeout=0)
        else:
            self.ser = port
        self.timeout = timeout
        self.raise_on_servo_error = False
        self.last_errors: dict[int, ServoError] = {}
        self._rx = b""

    # ------------------------------------------------------------------ basics
    def close(self) -> None:
        self.ser.close()

    def __enter__(self) -> ServoBus:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _send(self, servo_id: int, instruction: int, params: bytes = b"") -> None:
        self.ser.reset_input_buffer()
        self._rx = b""
        self.ser.write(build_packet(servo_id, instruction, params))

    def _receive(self, expected_id: int | None = None) -> StatusPacket:
        deadline = time.monotonic() + self.timeout
        while True:
            pkt, used = parse_packet(self._rx)
            self._rx = self._rx[used:]
            if pkt is not None:
                if expected_id is not None and pkt.id != expected_id:
                    raise ProtocolError(f"reply from id {pkt.id}, expected {expected_id}")
                if pkt.error:
                    self.last_errors[pkt.id] = pkt.error
                    if self.raise_on_servo_error:
                        raise ProtocolError(f"servo {pkt.id} reports {pkt.error!r}")
                return pkt
            chunk = self.ser.read(256)
            if chunk:
                self._rx += chunk
            elif time.monotonic() > deadline:
                raise TimeoutError_(f"no reply from servo {expected_id} within {self.timeout*1e3:.0f} ms")
            else:
                time.sleep(0.0002)

    def _transact(self, servo_id: int, instruction: int, params: bytes = b"") -> StatusPacket | None:
        self._send(servo_id, instruction, params)
        if servo_id == BROADCAST_ID:
            return None
        return self._receive(servo_id)

    # --------------------------------------------------------------- commands
    def ping(self, servo_id: int) -> bool:
        try:
            self._transact(servo_id, Instruction.PING)
            return True
        except (TimeoutError_, ProtocolError):
            return False

    def scan(self, ids: Iterable[int] = range(0, 254)) -> list[int]:
        return [i for i in ids if self.ping(i)]

    def read_raw(self, servo_id: int, address: int, size: int) -> bytes:
        pkt = self._transact(servo_id, Instruction.READ, bytes([address, size]))
        if pkt is None or len(pkt.params) != size:
            raise ProtocolError(f"bad READ reply from servo {servo_id}")
        return pkt.params

    def write_raw(self, servo_id: int, address: int, data: bytes) -> None:
        self._transact(servo_id, Instruction.WRITE, bytes([address]) + bytes(data))

    def read(self, servo_id: int, reg: str | R.Register) -> int:
        reg = R.get(reg)
        return decode_sm(self.read_raw(servo_id, reg.address, reg.size), reg.sign_bit)

    def write(self, servo_id: int, reg: str | R.Register, value: int) -> None:
        reg = R.get(reg)
        if not reg.writable:
            raise ValueError(f"{reg.name} is read-only")
        self.write_raw(servo_id, reg.address, encode_sm(int(value), reg.sign_bit, reg.size))

    def sync_write(self, reg: str | R.Register, values: Mapping[int, int]) -> None:
        """Write one register on many servos with a single (unanswered) packet."""
        reg = R.get(reg)
        self.ser.reset_input_buffer()
        self._rx = b""
        self.ser.write(self._sync_write_packet(reg, values))

    @staticmethod
    def _sync_write_packet(reg: R.Register, values: Mapping[int, int]) -> bytes:
        params = bytearray([reg.address, reg.size])
        for sid, v in values.items():
            params.append(sid)
            params += encode_sm(int(v), reg.sign_bit, reg.size)
        return build_packet(BROADCAST_ID, Instruction.SYNC_WRITE, bytes(params))

    def sync_read_raw(self, address: int, size: int, ids: Iterable[int],
                      write_first: tuple[str | R.Register, Mapping[int, int]] | None = None) -> dict[int, bytes]:
        """One SYNC_READ, every servo answers in turn. Missing servos raise.
        ``write_first=(reg, values)``: a SYNC_WRITE sent in the SAME USB transfer right before the
        read. The USB-UART works in 1 ms frames (a separate write costs a whole millisecond,
        measured on the Pi 5: read 4 ms, write 1 ms), so the PWM loop writes its duty and reads
        the state in one go: 4 instead of 5 ms per cycle."""
        ids = list(ids)
        read = build_packet(BROADCAST_ID, Instruction.SYNC_READ, bytes([address, size, *ids]))
        if write_first is None:
            self._send(BROADCAST_ID, Instruction.SYNC_READ, bytes([address, size, *ids]))
        else:
            self.ser.reset_input_buffer()
            self._rx = b""
            self.ser.write(self._sync_write_packet(R.get(write_first[0]), write_first[1]) + read)
        out: dict[int, bytes] = {}
        try:
            for sid in ids:
                pkt = self._receive(sid)
                if len(pkt.params) != size:
                    raise ProtocolError(f"bad SYNC_READ reply from servo {sid}")
                out[sid] = pkt.params
        except (ProtocolError, TimeoutError_):
            # the servos after the failed one are still answering: let them finish and drop their
            # replies, else the next request reads them ("reply from id 12, expected 1") and one
            # bad checksum costs two cycles (seen on the robot: id 11 -> id 12, 2026-11-07)
            self._drain(len(ids) - len(out))
            raise
        return out

    def _drain(self, n_replies: int) -> None:
        """Wait until late replies of ~``n_replies`` servos have arrived, then drop them."""
        time.sleep(min(0.005, 0.0004 + 0.00025 * max(n_replies, 1)))   # ~25 bytes each at 1 Mbit/s
        self.ser.reset_input_buffer()
        self._rx = b""

    def sync_read(self, reg: str | R.Register, ids: Iterable[int]) -> dict[int, int]:
        reg = R.get(reg)
        raw = self.sync_read_raw(reg.address, reg.size, ids)
        return {sid: decode_sm(d, reg.sign_bit) for sid, d in raw.items()}

    # ----------------------------------------------------------------- EEPROM
    @contextmanager
    def eeprom_unlocked(self, servo_id: int):
        """Unlock EEPROM writes for one servo, lock again afterwards."""
        self._write_slow(servo_id, "LOCK", 0)
        try:
            yield
        finally:
            self._write_slow(servo_id, "LOCK", 1)

    def write_eeprom(self, servo_id: int, values: Mapping[str, int]) -> None:
        with self.eeprom_unlocked(servo_id):
            for name, v in values.items():
                if not R.get(name).eeprom:
                    raise ValueError(f"{name} is not an EEPROM register")
                self._write_slow(servo_id, name, v)
                time.sleep(0.01)  # EEPROM write time

    def _write_slow(self, servo_id: int, name: str, value: int, attempts: int = 3) -> None:
        """Write with a longer timeout and retries: while a servo is still busy
        storing the previous EEPROM value it may answer late or not at all."""
        timeout, self.timeout = self.timeout, max(self.timeout, 0.1)
        try:
            for i in range(attempts):
                try:
                    self.write(servo_id, name, value)
                    return
                except TimeoutError_:
                    if i == attempts - 1:
                        raise
                    time.sleep(0.05)
        finally:
            self.timeout = timeout

    def change_id(self, old_id: int, new_id: int) -> None:
        if not 0 <= new_id < BROADCAST_ID:
            raise ValueError(f"invalid id {new_id}")
        self.write(old_id, "LOCK", 0)
        reg = R.get("ID")
        # depending on the firmware the reply comes from the old or the new id
        self._send(old_id, Instruction.WRITE, bytes([reg.address, new_id]))
        try:
            self._receive(None)
        except (TimeoutError_, ProtocolError):
            pass
        time.sleep(0.05)
        self._write_slow(new_id, "LOCK", 1)
        if not self.ping(new_id):
            raise ProtocolError(f"servo did not answer on new id {new_id}")
