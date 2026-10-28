"""Feetech STS/SMS serial protocol (STS3215 and the rest of the STS series).

Instruction packet::

    0xFF 0xFF  ID  LEN  INSTR  P1 .. Pn  CHK        LEN = n + 2

Status packet (reply)::

    0xFF 0xFF  ID  LEN  ERROR  P1 .. Pn  CHK

``CHK = ~(ID + LEN + INSTR/ERROR + P1 + .. + Pn) & 0xFF``. Multi-byte values are
little endian. Negative values use sign-magnitude with a register specific
sign bit (bit 15 for positions/velocities, bit 11 for the homing offset,
bit 10 for the load).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, IntFlag

HEADER = b"\xff\xff"
BROADCAST_ID = 0xFE
MAX_ID = 253


class Instruction(IntEnum):
    PING = 0x01
    READ = 0x02
    WRITE = 0x03
    REG_WRITE = 0x04
    ACTION = 0x05
    RESET = 0x06
    SYNC_READ = 0x82
    SYNC_WRITE = 0x83


class ServoError(IntFlag):
    """Error byte of a status packet."""

    VOLTAGE = 0x01
    ANGLE_SENSOR = 0x02
    OVERHEAT = 0x04
    OVERCURRENT = 0x08
    OVERLOAD = 0x20


class ProtocolError(RuntimeError):
    pass


class TimeoutError_(ProtocolError):  # noqa: N801 - avoid shadowing the builtin
    pass


def checksum(body: bytes) -> int:
    return (~sum(body)) & 0xFF


def build_packet(servo_id: int, instruction: int, params: bytes = b"") -> bytes:
    if not 0 <= servo_id <= BROADCAST_ID:
        raise ValueError(f"invalid servo id {servo_id}")
    body = bytes([servo_id, len(params) + 2, instruction]) + bytes(params)
    return HEADER + body + bytes([checksum(body)])


@dataclass(frozen=True)
class StatusPacket:
    id: int
    error: ServoError
    params: bytes


def parse_packet(buf: bytes) -> tuple[StatusPacket | None, int]:
    """Parse the first complete packet in ``buf``.

    Returns ``(packet, consumed_bytes)``. ``packet`` is None if ``buf`` does not
    hold a complete packet yet; leading garbage is counted in ``consumed`` so the
    caller can drop it. Raises ProtocolError on a checksum mismatch.
    """
    start = buf.find(HEADER)
    if start < 0:
        # keep a trailing 0xFF, it may be the first header byte
        return None, max(0, len(buf) - 1)
    # 0xFF 0xFF 0xFF ...: the id can never be 0xFF, skip one byte
    while start + 2 < len(buf) and buf[start + 2] == 0xFF:
        start += 1
    if len(buf) < start + 4:
        return None, start
    length = buf[start + 3]
    end = start + 4 + length
    if length < 2:
        return None, start + 2
    if len(buf) < end:
        return None, start
    body = buf[start + 2 : end - 1]
    if checksum(body) != buf[end - 1]:
        raise ProtocolError(f"checksum mismatch in {buf[start:end].hex(' ')}")
    pkt = StatusPacket(id=body[0], error=ServoError(body[2]), params=bytes(body[3:]))
    return pkt, end


def encode_sm(value: int, sign_bit: int | None, size: int) -> bytes:
    """Encode ``value`` as sign-magnitude (or plain unsigned) little endian."""
    if sign_bit is None:
        if value < 0:
            raise ValueError(f"negative value {value} for an unsigned register")
        raw = value
    else:
        mag = abs(value)
        if mag >= 1 << sign_bit:
            raise ValueError(f"|{value}| does not fit below sign bit {sign_bit}")
        raw = mag | ((1 << sign_bit) if value < 0 else 0)
    if raw >= 1 << (8 * size):
        raise ValueError(f"{value} does not fit in {size} byte(s)")
    return raw.to_bytes(size, "little")


def decode_sm(data: bytes, sign_bit: int | None) -> int:
    raw = int.from_bytes(data, "little")
    if sign_bit is None:
        return raw
    mag = raw & ((1 << sign_bit) - 1)
    return -mag if raw & (1 << sign_bit) else mag
