import struct
import threading
import time

import pytest

from mcdog.bno055 import (
    BURST_START,
    CHIP_ID,
    MODES,
    REG_OPR_MODE,
    REG_UNIT_SEL,
    UNIT_SEL,
    Bno055Error,
    Bno055Uart,
    ImuReader,
    ImuSample,
    parse_burst,
)


class FakeBnoSerial:
    """BNO055 UART protocol on a register map. busy_every: every n-th request answers
    BUS_OVER_RUN; silent: no reply at all (sensor unplugged / hung)."""

    def __init__(self, busy_every=0, chip=CHIP_ID):
        self.regs = bytearray(0x80)
        self.regs[0] = chip
        struct.pack_into("<3h", self.regs, 0x08, 12, -34, 981)        # accel 0.12, -0.34, 9.81 m/s^2
        struct.pack_into("<3h", self.regs, 0x14, 900, 0, -450)        # gyro 1.0, 0, -0.5 rad/s
        struct.pack_into("<4h", self.regs, 0x20, 16384, 0, 0, 0)      # quaternion identity
        self.busy_every, self.silent = busy_every, False
        self.n, self.out, self.writes = 0, b"", []

    def reset_input_buffer(self):
        self.out = b""

    def write(self, b):
        self.n += 1
        if self.silent:
            return
        if self.busy_every and self.n % self.busy_every == 0:
            self.out = bytes([0xEE, 0x07])
            return
        if b[0] != 0xAA:
            self.out = bytes([0xEE, 0x06])
        elif b[1] == 0x00:
            self.regs[b[2]:b[2] + b[3]] = b[4:4 + b[3]]
            self.writes.append((b[2], b[4]))
            self.out = bytes([0xEE, 0x01])
        else:
            self.out = bytes([0xBB, b[3]]) + bytes(self.regs[b[2]:b[2] + b[3]])

    def read(self, n):
        d, self.out = self.out[:n], self.out[n:]
        return d

    def close(self):
        pass


def test_burst_parsing_and_units():
    dev = Bno055Uart(serial_obj=FakeBnoSerial())
    s = dev.sample()
    assert s.accel == pytest.approx((0.12, -0.34, 9.81))
    assert s.gyro == pytest.approx((1.0, 0.0, -0.5))
    assert s.quat_wxyz == pytest.approx((1.0, 0.0, 0.0, 0.0)) and s.valid()
    assert parse_burst(bytes(32))[0] == (0, 0, 0, 0) and not ImuSample((0, 0, 0, 0), (0,) * 3, (0,) * 3, 0).valid()


def test_setup_order_config_units_then_fusion():
    ser = FakeBnoSerial()
    Bno055Uart(serial_obj=ser).setup()
    regs = [r for r, _ in ser.writes]
    assert ser.writes[0] == (REG_OPR_MODE, MODES["CONFIG"]) and ser.writes[-1] == (REG_OPR_MODE, MODES["IMUPLUS"])
    assert (REG_UNIT_SEL, UNIT_SEL) in ser.writes and regs.index(REG_UNIT_SEL) < len(regs) - 1


def test_busy_replies_are_retried():
    dev = Bno055Uart(serial_obj=FakeBnoSerial(busy_every=2))
    for _ in range(10):
        assert dev.sample().valid()


def test_wrong_chip_and_silence_raise():
    with pytest.raises(Bno055Error, match="chip id"):
        Bno055Uart(serial_obj=FakeBnoSerial(chip=0x00)).setup()
    ser = FakeBnoSerial()
    ser.silent = True
    with pytest.raises(Bno055Error, match="no reply"):
        Bno055Uart(serial_obj=ser, retries=1).read(BURST_START, 32)


class SlowDevice:
    """Works, then one read blocks for `block_s` (the I2C clock-stretching stall), then works."""

    def __init__(self, block_at=5, block_s=0.4):
        self.n, self.block_at, self.block_s, self.setups = 0, block_at, block_s, 0

    def setup(self):
        self.setups += 1

    def sample(self):
        self.n += 1
        if self.n == self.block_at:
            time.sleep(self.block_s)
        return ImuSample((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 9.81), time.monotonic())

    def close(self):
        pass


def test_reader_never_blocks_the_consumer():
    dev = SlowDevice(block_at=5, block_s=0.4)
    r = ImuReader(lambda: dev, rate=100, reopen_after=1.0).start()
    try:
        time.sleep(0.2)
        t0 = time.monotonic()
        worst = 0.0
        while time.monotonic() - t0 < 0.6:     # the consumer polls through the stall
            t1 = time.monotonic()
            assert r.latest() is not None
            worst = max(worst, time.monotonic() - t1)
            time.sleep(0.005)
        assert worst < 0.05                    # latest() returned at once, also during the stall
        assert time.monotonic() - r.latest().t < 0.1   # and samples flow again afterwards
    finally:
        r.stop()


def test_reader_reopens_a_dead_sensor():
    ser = FakeBnoSerial()
    devs = []

    def open_dev():
        devs.append(Bno055Uart(serial_obj=ser, retries=0))
        return devs[-1]

    msgs = []
    r = ImuReader(open_dev, rate=200, reopen_after=0.1, startup_grace=0.05,
                  log=lambda lvl, m: msgs.append(m)).start()
    try:
        time.sleep(0.15)
        assert r.latest() is not None
        ser.silent = True                      # sensor stops answering
        time.sleep(0.4)
        assert any("IMU LOST" in m for m in msgs)
        ser.silent = False                     # back: the reader sets it up again by itself
        deadline = time.monotonic() + 1.0
        while time.monotonic() - r.latest().t > 0.05 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert time.monotonic() - r.latest().t < 0.05 and len(devs) >= 2
    finally:
        r.stop()


def test_reader_thread_is_daemon_and_stops():
    r = ImuReader(lambda: SlowDevice(block_at=10**9), rate=100).start()
    r.stop()
    assert not r._thread.is_alive() and threading.active_count() >= 1


def test_no_reopen_while_the_fusion_starts():
    ser = FakeBnoSerial()
    struct.pack_into("<4h", ser.regs, 0x20, 0, 0, 0, 0)        # fusion not running yet: zero quaternion
    devs = []

    def open_dev():
        devs.append(Bno055Uart(serial_obj=ser))
        return devs[-1]

    r = ImuReader(open_dev, rate=200, reopen_after=0.1, startup_grace=0.5).start()
    try:
        time.sleep(0.3)
        assert len(devs) == 1 and r.latest() is None              # within the grace: no re-setup
        struct.pack_into("<4h", ser.regs, 0x20, 16384, 0, 0, 0)  # fusion running
        time.sleep(0.1)
        assert r.latest() is not None and len(devs) == 1
    finally:
        r.stop()
