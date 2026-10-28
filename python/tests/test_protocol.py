import pytest

from mcdog.servo.protocol import ProtocolError, build_packet, checksum, decode_sm, encode_sm, parse_packet


def test_ping_packet_matches_datasheet_example():
    # PING id 1: FF FF 01 02 01 FB
    assert build_packet(1, 0x01) == bytes.fromhex("ff ff 01 02 01 fb")


def test_checksum():
    assert checksum(bytes([1, 2, 1])) == 0xFB


@pytest.mark.parametrize("value,bit,size", [(0, 15, 2), (2048, 15, 2), (-100, 15, 2), (-2047, 11, 2), (300, 10, 2)])
def test_sign_magnitude_roundtrip(value, bit, size):
    assert decode_sm(encode_sm(value, bit, size), bit) == value


def test_sign_magnitude_overflow():
    with pytest.raises(ValueError):
        encode_sm(2048, 11, 2)
    with pytest.raises(ValueError):
        encode_sm(-1, None, 1)


def test_parse_skips_garbage_and_waits_for_complete_packet():
    pkt = bytes.fromhex("ff ff 01 04 00 00 08 f2")
    p, used = parse_packet(b"\x00\x13" + pkt[:5])
    assert p is None and used == 2
    p, used = parse_packet(b"\x00\x13" + pkt)
    assert p.id == 1 and p.params == bytes([0x00, 0x08]) and used == 2 + len(pkt)


def test_parse_bad_checksum():
    with pytest.raises(ProtocolError):
        parse_packet(bytes.fromhex("ff ff 01 02 00 00"))
