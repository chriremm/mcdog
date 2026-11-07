import math
import time

import pytest

from mcdog.config import load_config
from mcdog.servo import calibration as C
from mcdog.servo.bus import ServoBus
from mcdog.servo.robot import Robot, TorqueJumpError, rad_to_ticks, ticks_to_rad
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


class StaleOffsetServo(VirtualServo):
    """Firmware that still uses homing offset 0 for the goal (until a power cycle)."""

    def step(self) -> None:
        offset = self.get("HOMING_OFFSET")
        self.set("HOMING_OFFSET", 0)
        super().step()
        self.set("HOMING_OFFSET", offset)
        self._update_present()


def test_torque_on_detects_jump(tmp_path):
    cfg = load_config(calibration=tmp_path / "none.yaml")
    cfg.restrict([1])
    servo = StaleOffsetServo(1, shaft_tick=2048 + 600)
    servo.set("HOMING_OFFSET", 600)  # present reads 2048, the goal frame is off by 600 ticks
    robot = Robot(cfg, ServoBus(VirtualSerial([servo]), timeout=0.01))
    robot.set_torque_limit(0.35)
    with pytest.raises(TorqueJumpError, match="LF_HAA"):
        robot.torque(True)
    assert robot.bus.read(1, "TORQUE_ENABLE") == 0


def test_torque_on_no_jump_restores_limit(tmp_path):
    cfg = load_config(calibration=tmp_path / "none.yaml")
    cfg.restrict([1])
    robot = Robot(cfg, ServoBus(VirtualSerial([VirtualServo(1)]), timeout=0.01))
    robot.set_torque_limit(0.35)
    robot.torque(True)
    assert robot.bus.read(1, "TORQUE_ENABLE") == 1
    assert robot.bus.read(1, "TORQUE_LIMIT") == 350


def test_torque_on_refuses_joint_outside_limits(tmp_path):
    cfg = load_config(calibration=tmp_path / "none.yaml")
    cfg.restrict([3])
    servo = VirtualServo(3, shaft_tick=3900)
    servo.set("MIN_POSITION_LIMIT", 512)
    servo.set("MAX_POSITION_LIMIT", 3584)
    robot = Robot(cfg, ServoBus(VirtualSerial([servo]), timeout=0.01))
    with pytest.raises(TorqueJumpError, match="outside their angle limits"):
        robot.torque(True)
    assert robot.bus.read(3, "TORQUE_ENABLE") == 0


def test_supply_percent_and_warnings():
    import io

    from mcdog.servo.supply import SupplyMonitor, lipo_percent

    assert lipo_percent(12.6) == 100 and lipo_percent(9.0) == 0 and 25 < lipo_percent(11.4) < 35
    out = io.StringIO()
    mon = SupplyMonitor(warn=11.1, stop=10.0, every=0.0, out=out)
    for _ in range(5):
        mon.update([12.0, 11.9])
    assert out.getvalue() == ""
    mon.update([9.6, 12.0])  # one sagging reading is not enough (median)
    assert out.getvalue() == ""
    for _ in range(9):
        mon.update([10.8, 11.0])
    assert "battery low" in out.getvalue()
    for _ in range(9):
        mon.update([9.8, 9.9])
    assert "STOP" in out.getvalue()


def test_read_state_retries_a_corrupted_reply(tmp_path):
    from mcdog.servo.protocol import ProtocolError

    cfg = load_config(calibration=tmp_path / "none.yaml")
    cfg.restrict([1, 2])
    robot = Robot(cfg, ServoBus(VirtualSerial.with_ids([1, 2]), timeout=0.01))
    real, calls = robot.bus.sync_read_raw, []

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise ProtocolError("checksum mismatch")
        return real(*a, **k)

    robot.bus.sync_read_raw = flaky
    assert len(robot.read_state().position) == 2 and robot.read_errors == 1


def test_calibrate_joint_by_joint_skip_and_quit(tmp_path):
    """calibrate walks joint by joint: Enter calibrates, s skips, q stops; every
    calibrated joint is saved right away."""
    import subprocess
    import sys

    import yaml

    cal = tmp_path / "cal.yaml"
    r = subprocess.run([sys.executable, "-m", "mcdog.servo.cli", "--virtual", "--calibration", str(cal),
                        "calibrate", "LF"], input="\ns\nq\n", capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    saved = yaml.safe_load(cal.read_text())["joints"]
    assert list(saved) == ["LF_HAA"]          # HFE skipped, KFE not reached (quit)
    assert "skipped: LF_HFE" in r.stdout


def test_failed_sync_read_does_not_poison_the_next_one():
    from mcdog.servo.protocol import ProtocolError

    bus = make_bus([1, 2, 3])
    real_receive, calls = bus._receive, []

    def receive_failing_once(expected_id=None):
        calls.append(expected_id)
        if len(calls) == 2:                      # the 2nd servo's reply is corrupted
            raise ProtocolError("checksum mismatch")
        return real_receive(expected_id)

    bus._receive = receive_failing_once
    with pytest.raises(ProtocolError):
        bus.sync_read("PRESENT_POSITION", [1, 2, 3])
    bus._receive = real_receive
    assert set(bus.sync_read("PRESENT_POSITION", [1, 2, 3])) == {1, 2, 3}   # no stale reply from id 3
