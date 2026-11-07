"""Writing a goal switches the torque of an STS3215 on (measured on the robot 2026-11-07, servo 12):
GOAL_POSITION in position mode, GOAL_PWM (= GOAL_TIME, address 44) in PWM mode. Everything that
switches the torque off or changes the operating mode must take that into account."""
import pytest

from mcdog.config import load_config
from mcdog.servo import Robot, ServoBus
from mcdog.servo import calibration as C
from mcdog.servo.robot import MODE_POSITION, MODE_PWM, ModeError, safe_off, set_mode
from mcdog.servo.virtual import VirtualSerial, VirtualServo


def bus_with(servos):
    return ServoBus(VirtualSerial(servos), timeout=0.01)


@pytest.mark.parametrize("mode,reg", [(MODE_POSITION, "GOAL_POSITION"), (MODE_PWM, "GOAL_PWM")])
def test_virtual_servo_arms_on_goal_write(mode, reg):
    s = VirtualServo(1)
    s.set("OPERATING_MODE", mode)
    bus = bus_with([s])
    bus.write(1, "TORQUE_ENABLE", 0)
    bus.write(1, reg, 0 if reg == "GOAL_PWM" else bus.read(1, "PRESENT_POSITION"))
    assert bus.read(1, "TORQUE_ENABLE") == 1


def test_safe_off_disarms_and_zeroes_the_duty():
    servos = [VirtualServo(i) for i in (1, 2)]
    servos[0].set("OPERATING_MODE", MODE_PWM)
    for s in servos:
        s.set("TORQUE_ENABLE", 1)
    servos[0].set("GOAL_PWM", 400)
    stale = servos[1].get("PRESENT_POSITION") + 300
    servos[1].set("GOAL_POSITION", stale)          # position mode with an old goal far away
    bus = bus_with(servos)
    before = servos[1].get("PRESENT_POSITION")
    assert safe_off(bus, [1, 2]) == {}
    assert all(s.get("TORQUE_ENABLE") == 0 for s in servos)
    assert servos[0].get("GOAL_PWM") == 0           # PWM servo: no old duty left for the next torque on
    assert servos[1].get("GOAL_TIME") == 0 and abs(servos[1].get("PRESENT_POSITION") - before) <= 1


def test_set_mode_verifies_and_reports():
    servos = [VirtualServo(i) for i in (1, 2, 3)]
    servos[1].set("OPERATING_MODE", MODE_PWM)
    servos[1].set("TORQUE_ENABLE", 1)
    bus = bus_with(servos)
    assert set_mode(bus, [1, 2, 3], MODE_PWM) == [1, 3]
    assert all(s.get("OPERATING_MODE") == MODE_PWM and s.get("TORQUE_ENABLE") == 0 for s in servos)
    assert set_mode(bus, [1, 2, 3], MODE_POSITION) == [1, 2, 3]
    with pytest.raises(ModeError, match="id 9"):
        set_mode(bus, [1, 9], MODE_POSITION)        # a servo that does not answer is an error


def test_calibrate_leaves_the_torque_off(tmp_path):
    cfg = load_config(calibration=tmp_path / "none.yaml")
    s = VirtualServo(1, shaft_tick=2300)
    bus = bus_with([s])
    C.calibrate_zero(bus, cfg.joint(1))
    assert bus.read(1, "TORQUE_ENABLE") == 0 and bus.read(1, "PRESENT_POSITION") == 2048


def test_torque_on_check_uses_low_torque_from_the_first_write(tmp_path):
    cfg = load_config(calibration=tmp_path / "none.yaml")
    cfg.restrict([1])
    s = VirtualServo(1)
    bus = bus_with([s])
    seen = []
    real_write = s.write

    def spy(address, data):
        if address == 42:                           # GOAL_POSITION: arms the torque
            seen.append(s.get("TORQUE_LIMIT"))
        real_write(address, data)

    s.write = spy
    robot = Robot(cfg, bus)
    robot.set_torque_limit(1.0)
    robot.torque(True)
    assert seen and seen[0] <= 150                  # the goal write happened at the check torque
    assert bus.read(1, "TORQUE_LIMIT") == 1000      # and the limit is restored afterwards
