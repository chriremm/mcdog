import math
import time

from mcdog.config import load_config
from mcdog.servo import calibration as C
from mcdog.servo.bus import ServoBus
from mcdog.servo.robot import Robot, rad_to_ticks, ticks_to_rad
from mcdog.servo.virtual import VirtualSerial, VirtualServo


def make_bus(ids=(1, 2, 3)):
    return ServoBus(VirtualSerial.with_ids(ids), timeout=0.01)


def test_scan_read_write():
    bus = make_bus()
    assert bus.scan(range(0, 10)) == [1, 2, 3]
    bus.write(2, "GOAL_POSITION", 1000)
    assert bus.read(2, "GOAL_POSITION") == 1000
    assert bus.read(1, "PRESENT_VOLTAGE") == 120


def test_sync_read_write():
    bus = make_bus()
    bus.sync_write("TORQUE_LIMIT", {1: 100, 2: 200, 3: 300})
    assert bus.sync_read("TORQUE_LIMIT", [1, 2, 3]) == {1: 100, 2: 200, 3: 300}


def test_eeprom_locked_by_default_and_unlock():
    bus = make_bus([1])
    bus.write(1, "RETURN_DELAY", 0)
    assert bus.read(1, "RETURN_DELAY") == 250  # locked, ignored
    bus.write_eeprom(1, {"RETURN_DELAY": 0})
    assert bus.read(1, "RETURN_DELAY") == 0


def test_change_id():
    bus = make_bus([1])
    bus.change_id(1, 7)
    assert bus.scan(range(0, 10)) == [7]


def test_calibrate_zero_and_limits(tmp_path):
    cfg = load_config(calibration=tmp_path / "cal.yaml")
    j = cfg.joint("LF_KFE")
    bus = ServoBus(VirtualSerial([VirtualServo(j.id, shaft_tick=1900)]), timeout=0.01)
    off = C.calibrate_zero(bus, j)
    assert off == 1900 - 2048
    assert bus.read(j.id, "PRESENT_POSITION") == 2048
    lo, hi = C.write_position_limits(bus, j)
    assert 0 <= lo < 2048 < hi <= 4095


def test_ticks_rad_roundtrip():
    cfg = load_config()
    for j in cfg.joints:
        for q in (-1.0, 0.0, 0.7):
            assert abs(ticks_to_rad(rad_to_ticks(q, j), j) - q) < 2 * math.pi / 4096


def test_robot_moves_and_reads(tmp_path):
    cfg = load_config(calibration=tmp_path / "none.yaml")
    bus = ServoBus(VirtualSerial.with_ids(cfg.ids), timeout=0.01)
    robot = Robot(cfg, bus)
    robot.torque(True)
    stand = cfg.pose("stand")
    deadline = time.monotonic() + 3.0  # wall-clock driven sim: poll instead of a fixed sleep
    while True:
        robot.command(stand)
        s = robot.read_state()
        err = max(abs(q - stand[n]) for n, q in zip(s.names, s.position))
        if err < 0.02 or time.monotonic() > deadline:
            break
        time.sleep(0.02)
    assert err < 0.02


def test_one_leg_only_and_calibration_merge(tmp_path):
    """A partly built robot: commands work on the servos that answer, and calibrating
    a second leg later keeps the first leg's calibration."""
    from mcdog.config import save_calibration
    from mcdog.servo import calibration as C

    cal = tmp_path / "cal.yaml"
    for leg, ids in (("LF", (1, 2, 3)), ("RF", (4, 5, 6))):
        cfg = load_config(calibration=cal)
        bus = ServoBus(VirtualSerial.with_ids(ids), timeout=0.01)
        present = [j.id for j in cfg.joints if bus.ping(j.id)]
        cfg.restrict(present)
        assert [j.leg for j in cfg.joints] == [leg] * 3
        assert set(cfg.pose("stand")) == set(cfg.joint_names)
        for j in cfg.joints:
            C.calibrate_zero(bus, j)
        save_calibration(cfg, cal)
    full = load_config(calibration=cal)
    assert [j.calibrated for j in full.joints] == [True] * 6 + [False] * 6


def test_motor_current_reading(tmp_path):
    cfg = load_config(calibration=tmp_path / "none.yaml")
    bus = ServoBus(VirtualSerial.with_ids(cfg.ids), timeout=0.01)
    robot = Robot(cfg, bus)
    amps = robot.currents()
    assert amps.shape == (12,) and (amps >= 0).all()
