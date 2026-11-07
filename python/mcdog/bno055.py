"""BNO055 over UART: register protocol, one burst read per sample, a background reader.

Why not the Adafruit driver: over UART it reads every value (and the mode) in its own
transaction, ~16 samples/s on the Pi 5. One burst of registers 0x08..0x27 (acceleration,
magnetometer, gyro, Euler, quaternion) takes ~5 ms: ~200 samples/s.
Why UART at all: on I2C the BNO055 stretches the clock and the Pi's controller stalls for
~0.3 s now and then (docs/imu-issue.md).

UART protocol (BNO055 datasheet 4.7), 115200 8N1, the sensor answers every request:
    write  AA 00 reg len data...  ->  EE 01 (ok) | EE <error>
    read   AA 01 reg len          ->  BB len data... | EE <error>
Error 0x07 (BUS_OVER_RUN) is common when the sensor is busy: retry.
"""
from __future__ import annotations

import math
import struct
import threading
import time
from dataclasses import dataclass

CHIP_ID = 0xA0
REG_CHIP_ID, REG_PAGE_ID, REG_UNIT_SEL, REG_OPR_MODE, REG_PWR_MODE, REG_SYS_TRIGGER = 0x00, 0x07, 0x3B, 0x3D, 0x3E, 0x3F
REG_CALIB_STAT = 0x35
BURST_START, BURST_LEN = 0x08, 32          # accel 0x08, mag 0x0E, gyro 0x14, euler 0x1A, quat 0x20..0x27
MODES = {"CONFIG": 0x00, "IMUPLUS": 0x08, "NDOF": 0x0C}
UNIT_SEL = 0x02                             # accel m/s^2, gyro rad/s, Euler deg, Windows orientation
ACC_LSB, GYRO_LSB, QUAT_LSB = 100.0, 900.0, 16384.0
ERRORS = {0x02: "READ_FAIL", 0x03: "WRITE_FAIL", 0x04: "REGMAP_INVALID_ADDRESS", 0x05: "REGMAP_WRITE_DISABLED",
          0x06: "WRONG_START_BYTE", 0x07: "BUS_OVER_RUN", 0x08: "MAX_LENGTH", 0x09: "MIN_LENGTH",
          0x0A: "RECEIVE_CHARACTER_TIMEOUT"}


class Bno055Error(IOError):
    pass


@dataclass
class ImuSample:
    quat_wxyz: tuple[float, float, float, float]
    gyro: tuple[float, float, float]      # rad/s, sensor frame
    accel: tuple[float, float, float]     # m/s^2, includes gravity
    t: float                              # time.monotonic() when the read started
    stamp_ns: int | None = None           # optional clock stamp (e.g. ROS time) set by the caller

    def valid(self) -> bool:
        n = math.sqrt(sum(v * v for v in self.quat_wxyz))
        return 0.9 < n < 1.1   # all-zero quaternion: fusion not running yet


def parse_burst(d: bytes) -> tuple[tuple, tuple, tuple]:
    accel = tuple(v / ACC_LSB for v in struct.unpack_from("<3h", d, 0x08 - BURST_START))
    gyro = tuple(v / GYRO_LSB for v in struct.unpack_from("<3h", d, 0x14 - BURST_START))
    quat = tuple(v / QUAT_LSB for v in struct.unpack_from("<4h", d, 0x20 - BURST_START))
    return quat, gyro, accel


class Bno055Uart:
    def __init__(self, port: str = "/dev/ttyAMA2", baudrate: int = 115200, timeout: float = 0.03,
                 mode: str = "IMUPLUS", serial_obj=None, retries: int = 3):
        if serial_obj is None:
            import serial  # pyserial

            serial_obj = serial.Serial(port, baudrate, timeout=timeout)
        self.ser = serial_obj
        self.mode = mode
        self.retries = retries

    # ----------------------------------------------------------------- protocol
    def _transact(self, request: bytes, expect_read: int | None) -> bytes:
        last = None
        for _ in range(self.retries + 1):
            self.ser.reset_input_buffer()
            self.ser.write(request)
            head = self.ser.read(2)
            if len(head) < 2:
                last = Bno055Error("no reply")
                continue
            if head[0] == 0xEE:
                if head[1] == 0x01 and expect_read is None:
                    return b""
                last = Bno055Error(ERRORS.get(head[1], f"status 0x{head[1]:02x}"))
                time.sleep(0.002)   # busy (BUS_OVER_RUN): give it a moment
                continue
            if expect_read is not None and head[0] == 0xBB and head[1] == expect_read:
                data = self.ser.read(expect_read)
                if len(data) == expect_read:
                    return data
                last = Bno055Error(f"short reply ({len(data)}/{expect_read} bytes)")
                continue
            last = Bno055Error(f"bad reply header {head.hex()}")
        raise last

    def read(self, reg: int, n: int) -> bytes:
        return self._transact(bytes([0xAA, 0x01, reg, n]), n)

    def write(self, reg: int, value: int) -> None:
        self._transact(bytes([0xAA, 0x00, reg, 1, value]), None)

    # ------------------------------------------------------------------- device
    def setup(self) -> None:
        """Config mode, units, then the fusion mode. Safe to call again on a running sensor."""
        chip = self.read(REG_CHIP_ID, 1)[0]
        if chip != CHIP_ID:
            raise Bno055Error(f"chip id 0x{chip:02x}, expected 0x{CHIP_ID:02x} (PS1 high for UART?)")
        self.write(REG_OPR_MODE, MODES["CONFIG"])
        time.sleep(0.025)
        self.write(REG_PAGE_ID, 0)
        self.write(REG_PWR_MODE, 0x00)       # normal
        self.write(REG_UNIT_SEL, UNIT_SEL)
        self.write(REG_SYS_TRIGGER, 0x00)    # internal oscillator
        self.write(REG_OPR_MODE, MODES[self.mode])
        time.sleep(0.02)

    def calibration(self) -> tuple[int, int, int, int]:
        c = self.read(REG_CALIB_STAT, 1)[0]
        return (c >> 6) & 3, (c >> 4) & 3, (c >> 2) & 3, c & 3   # sys, gyro, accel, mag

    def sample(self) -> ImuSample:
        t = time.monotonic()
        quat, gyro, accel = parse_burst(self.read(BURST_START, BURST_LEN))
        return ImuSample(quat, gyro, accel, t)

    def close(self) -> None:
        try:
            self.ser.close()
        except Exception:  # noqa: BLE001
            pass


class Bno055I2c:
    """The same interface over I2C (Adafruit driver). Kept as a fallback: on the Pi 5 the
    BNO055's clock stretching stalls the I2C controller now and then (docs/imu-issue.md)."""

    def __init__(self, address: int = 0x28, mode: str = "IMUPLUS"):
        import adafruit_bno055
        import board
        import busio

        self._mod = adafruit_bno055
        self.bno = adafruit_bno055.BNO055_I2C(busio.I2C(board.SCL, board.SDA), address=address)
        self.mode = mode

    def setup(self) -> None:
        self.bno.mode = {"IMUPLUS": self._mod.IMUPLUS_MODE, "NDOF": self._mod.NDOF_MODE}[self.mode]

    def calibration(self) -> tuple[int, int, int, int]:
        return tuple(self.bno.calibration_status)

    def sample(self) -> ImuSample:
        t = time.monotonic()
        q, g, a = self.bno.quaternion, self.bno.gyro, self.bno.acceleration
        if None in (*q, *g, *a):
            raise Bno055Error("no data (None)")
        return ImuSample(tuple(q), tuple(g), tuple(a), t)

    def close(self) -> None:
        pass


def open_from_config(imu: dict):
    """config/robot.yaml -> imu: a device with setup(), sample(), calibration(), close()."""
    mode = imu.get("mode", "IMUPLUS")
    if imu.get("interface", "uart") == "uart":
        return Bno055Uart(imu.get("uart_port", "/dev/ttyAMA2"), int(imu.get("uart_baudrate", 115200)), mode=mode)
    return Bno055I2c(int(imu.get("i2c_address", 0x28)), mode=mode)


class ImuReader:
    """Reads samples in a background thread as fast as ``rate`` allows and keeps the latest.
    A read that blocks or fails never stops the consumer: it just sees an older sample (by
    ``latest().t``). With no valid sample for ``reopen_after`` s the device is opened again,
    except during ``startup_grace`` s after a setup (the fusion needs a moment to start)."""

    def __init__(self, open_device, rate: float = 100.0, reopen_after: float = 0.1, log=None, stamp=None,
                 startup_grace: float = 1.0):
        self.open_device = open_device       # () -> object with sample(), setup(), close()
        self.period = 1.0 / rate
        self.reopen_after = reopen_after
        self.startup_grace = startup_grace
        self._setup_t = 0.0
        self.log = log or (lambda level, msg: None)
        self.stamp = stamp                    # () -> int ns, e.g. ROS clock now
        self._latest: ImuSample | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.errors = 0
        self.reopens = 0
        self.dev = None
        self._thread = threading.Thread(target=self._run, name="bno055-reader", daemon=True)

    def start(self) -> ImuReader:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        if self.dev is not None:
            self.dev.close()

    def latest(self) -> ImuSample | None:
        with self._lock:
            return self._latest

    def _open(self) -> bool:
        if self.dev is not None:
            self.dev.close()
            self.dev = None
        try:
            self.dev = self.open_device()
            self.dev.setup()
            self._setup_t = time.monotonic()
            return True
        except Exception as e:  # noqa: BLE001
            self.log("error", f"BNO055 setup failed: {e}")
            if self.dev is not None:
                self.dev.close()
            self.dev = None
            return False

    def _run(self) -> None:
        last_ok = time.monotonic()
        opened = self._open()
        next_t = time.monotonic()
        while not self._stop.is_set():
            if not opened:
                if self._stop.wait(0.2):
                    break
                opened = self._open()
                if opened:
                    self.reopens += 1
                    self.log("warn", "BNO055 set up again")
                continue
            try:
                stamp = self.stamp() if self.stamp is not None else None   # when the read starts
                s = self.dev.sample()
                s.stamp_ns = stamp
                if s.valid():
                    with self._lock:
                        self._latest = s
                    last_ok = time.monotonic()
                else:
                    self.errors += 1
            except Exception as e:  # noqa: BLE001
                self.errors += 1
                self.log("warn", f"BNO055 read failed: {e}")
            now = time.monotonic()
            if now - max(last_ok, self._setup_t + self.startup_grace - self.reopen_after) > self.reopen_after:
                self.log("error", f"IMU LOST: no valid sample for {time.monotonic() - last_ok:.2f} s - opening the "
                                  "sensor again (check the IMU wiring)")
                opened = self._open()
                if opened:
                    self.reopens += 1
                last_ok = time.monotonic()  # give the new setup a full window
            next_t += self.period
            delay = next_t - time.monotonic()
            if delay > 0:
                self._stop.wait(delay)
            else:
                next_t = time.monotonic()
