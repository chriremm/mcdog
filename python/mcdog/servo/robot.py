"""Joint-level access to the 12 servos: radians in, radians out."""
from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ..config import JointConfig, RobotConfig
from . import registers as R
from .bus import ServoBus
from .protocol import ProtocolError, TimeoutError_, decode_sm
from .supply import SupplyMonitor

TWO_PI = 2.0 * math.pi
CURRENT_UNIT = 0.0065  # A per Present_Current unit
# OPERATING_MODE 2 (PWM): a positive duty turns the shaft towards SMALLER ticks (all 12 servos,
# measured 2026-11-07). In that mode Present_Position is the raw encoder value: raw = (position
# in mode 0 + homing offset) mod 4096, so the offset is subtracted here.
PWM_SIGN = -1
MODE_POSITION, MODE_PWM = 0, 2


MODE_NAMES = {MODE_POSITION: "position", MODE_PWM: "pwm"}


class ModeError(RuntimeError):
    """A servo could not be put into the requested operating mode / torque state."""


def _read_retry(bus: ServoBus, sid: int, reg: str, attempts: int = 3) -> int:
    for k in range(attempts):
        try:
            return bus.read(sid, reg)
        except (ProtocolError, TimeoutError_):
            if k == attempts - 1:
                raise
            time.sleep(0.005)
    raise AssertionError("unreachable")


def safe_off(bus: ServoBus, ids, attempts: int = 3) -> dict[int, str]:
    """Torque off and duty 0, verified by reading the torque back.

    Writing a goal switches the torque of an STS3215 on (measured 2026-11-07): GOAL_POSITION in
    position mode, GOAL_PWM in PWM mode. GOAL_PWM shares its address with GOAL_TIME, so writing
    "duty 0" to a servo in POSITION mode arms it towards its old goal. Hence the order:
      1. torque off for all (sync write, sent twice: no reply)
      2. only servos in PWM mode: duty 0 (a servo keeps its last duty and would apply it the
         next time the torque comes on), then torque off again
      3. read the torque back, retry
    Returns {id: problem} for servos that still report torque on or do not answer."""
    ids = list(ids)
    for _ in range(2):
        bus.sync_write("TORQUE_ENABLE", {i: 0 for i in ids})
    bad = {}
    for i in ids:
        for _ in range(attempts):
            try:
                if _read_retry(bus, i, "OPERATING_MODE") == MODE_PWM:
                    bus.write(i, "GOAL_PWM", 0)
                    bus.write(i, "TORQUE_ENABLE", 0)
                if _read_retry(bus, i, "TORQUE_ENABLE") == 0:
                    bad.pop(i, None)
                    break
                bad[i] = "torque still on"
                bus.write(i, "TORQUE_ENABLE", 0)
            except (ProtocolError, TimeoutError_) as e:
                bad[i] = f"no answer ({e})"
    return bad


def set_mode(bus: ServoBus, ids, mode: int, attempts: int = 3) -> list[int]:
    """Put every servo into ``mode`` with the torque OFF, and verify it by reading back.
    OPERATING_MODE is EEPROM, so it survives power cuts: whoever drives the servos must set it,
    never assume it. Only servos in another mode get an EEPROM write. Returns the ids that were
    switched; raises ModeError if a servo is not in ``mode`` or keeps its torque on."""
    ids = list(ids)
    bad = safe_off(bus, ids)
    if bad:
        raise ModeError("torque off failed: " + "; ".join(f"id {i}: {m}" for i, m in bad.items()))
    switched, wrong = [], {}
    for i in ids:
        for _ in range(attempts):
            try:
                now = _read_retry(bus, i, "OPERATING_MODE")
                if now == mode:
                    wrong.pop(i, None)
                    break
                bus.write_eeprom(i, {"OPERATING_MODE": mode})
                if i not in switched:
                    switched.append(i)
                wrong[i] = f"mode {now}"
            except (ProtocolError, TimeoutError_) as e:
                wrong[i] = f"no answer ({e})"
    if wrong:
        raise ModeError(f"not in {MODE_NAMES.get(mode, mode)} mode: " +
                        "; ".join(f"id {i}: {m}" for i, m in wrong.items()))
    still_on = safe_off(bus, switched) if switched else {}   # an EEPROM write must not leave it armed
    if still_on:
        raise ModeError("torque on after the mode change: " + "; ".join(f"id {i}: {m}" for i, m in still_on.items()))
    return switched


def reset_to_position_mode(bus: ServoBus, ids) -> list[int]:
    """For the servo tools: servos left in PWM mode (the servo bridge stopped without clean-up,
    e.g. a power cut while it ran) report raw encoder ticks without the homing offset, so every
    angle would be off by the calibration offset, and they ignore position goals."""
    return set_mode(bus, ids, MODE_POSITION)


class TorqueJumpError(RuntimeError):
    """A joint moved when the torque was switched on although goal = present was written."""


def ticks_to_rad(tick: float, j: JointConfig, ticks_per_rev: int = 4096) -> float:
    return j.sign * (tick - j.zero_tick) * TWO_PI / ticks_per_rev


def rad_to_ticks(q: float, j: JointConfig, ticks_per_rev: int = 4096) -> int:
    return int(round(j.zero_tick + j.sign * q * ticks_per_rev / TWO_PI))


def tick_limits(j: JointConfig, margin: float = 0.0, ticks_per_rev: int = 4096) -> tuple[int, int]:
    """URDF limits [lower, upper] (+ margin) as (min_tick, max_tick) for the servo EEPROM."""
    a = rad_to_ticks(j.lower + margin, j, ticks_per_rev)
    b = rad_to_ticks(j.upper - margin, j, ticks_per_rev)
    lo, hi = min(a, b), max(a, b)
    return max(0, lo), min(ticks_per_rev - 1, hi)


@dataclass
class JointState:
    names: list[str]
    position: np.ndarray       # rad
    velocity: np.ndarray       # rad/s
    effort: np.ndarray         # N*m (estimated from Present_Load)
    voltage: np.ndarray        # V
    temperature: np.ndarray    # degC
    stamp: float
    current: np.ndarray | None = None  # A, MAGNITUDE (Present_Current has no sign; only with Robot.read_current)

    def as_dict(self) -> dict[str, float]:
        return dict(zip(self.names, self.position.tolist()))


class Robot:
    """High-level wrapper: config + calibration + bus."""

    def __init__(self, cfg: RobotConfig, bus: ServoBus):
        self.cfg = cfg
        self.bus = bus
        self.tpr = int(cfg.servo["ticks_per_rev"])
        self.stall = float(cfg.servo["stall_torque"])
        self.load_fs = float(cfg.servo.get("load_full_scale", 1000))
        self.margin = float(cfg.safety.get("soft_limit_margin", 0.0))
        self.read_errors = 0  # corrupted / missing state replies (retried), for diagnostics
        self.pwm_offsets: dict[int, int] | None = None  # set by set_operating_mode(MODE_PWM)
        self.read_current = False  # read_state also reads Present_Current (one longer SYNC_READ)
        # low-voltage warnings on stderr from every read_state (the ROS bridge sets this to None
        # and reports the voltage in /diagnostics instead)
        self.supply: SupplyMonitor | None = SupplyMonitor(
            warn=float(cfg.safety.get("low_voltage", 11.1)), stop=float(cfg.safety["min_voltage"]))

    # ---------------------------------------------------------------- state
    def read_state(self, joints: list[JointConfig] | None = None, retries: int = 1,
                   duty: Mapping[str, float] | None = None) -> JointState:
        """``retries``: read again right away after a corrupted / missing reply. Seen on one
        servo whose replies lose the last bits of the checksum now and then (2026-11-02).
        ``duty`` (PWM mode): written in the same USB transfer right before the read (see
        ServoBus.sync_read_raw), only once - a retry only reads again."""
        joints = joints or self.cfg.joints
        write_first = ("GOAL_PWM", self.duty_values(duty)) if duty is not None else None
        for attempt in range(retries + 1):
            try:
                size = R.CURRENT_BLOCK_SIZE if self.read_current else R.STATE_BLOCK_SIZE
                raw = self.bus.sync_read_raw(R.STATE_BLOCK_ADDRESS, size, [j.id for j in joints],
                                             write_first=write_first if attempt == 0 else None)
                break
            except (ProtocolError, TimeoutError_):
                self.read_errors += 1
                if attempt == retries:
                    raise
        n = len(joints)
        pos, vel, eff, volt, temp = (np.zeros(n) for _ in range(5))
        cur = np.zeros(n) if self.read_current else None
        for i, j in enumerate(joints):
            d = raw[j.id]
            tick = decode_sm(d[0:2], 15)
            if self.pwm_offsets is not None:  # PWM mode reports the raw encoder value
                tick = (tick - self.pwm_offsets[j.id]) % self.tpr
            pos[i] = ticks_to_rad(tick, j, self.tpr)
            vel[i] = j.sign * decode_sm(d[2:4], 15) * TWO_PI / self.tpr
            eff[i] = j.sign * decode_sm(d[4:6], 10) / self.load_fs * self.stall
            volt[i] = d[6] / 10.0
            temp[i] = d[7]
            if cur is not None:
                cur[i] = abs(decode_sm(d[13:15], 15)) * CURRENT_UNIT  # unsigned on the STS3215 (2026-11-07)
        if self.supply is not None:
            self.supply.update(volt)
        return JointState([j.name for j in joints], pos, vel, eff, volt, temp, time.monotonic(), cur)

    def currents(self, joints: list[JointConfig] | None = None) -> np.ndarray:
        """Motor current per joint in A (Present_Current, 6.5 mA per unit)."""
        joints = joints or self.cfg.joints
        raw = self.bus.sync_read("PRESENT_CURRENT", [j.id for j in joints])
        return np.array([abs(raw[j.id]) * CURRENT_UNIT for j in joints])

    # -------------------------------------------------------------- command
    def clamp(self, name: str, q: float) -> float:
        j = self.cfg.joint(name)
        return min(max(q, j.lower + self.margin), j.upper - self.margin)

    def command(self, targets: Mapping[str, float]) -> None:
        """Send position targets (rad) for any subset of joints in ONE sync write."""
        values = {}
        for name, q in targets.items():
            j = self.cfg.joint(name)
            values[j.id] = rad_to_ticks(self.clamp(name, q), j, self.tpr)
        self.bus.sync_write("GOAL_POSITION", values)

    def torque(self, enable: bool, names: list[str] | None = None,
               max_jump: int = 45, check_time: float = 0.3, check_torque: int = 150) -> None:
        """Switch the torque on/off. On: goal = present first, then a check at low torque
        (``check_torque``, 0.1 %) that no joint moves more than ``max_jump`` ticks (~4 deg).
        A jump means the servo uses another frame for the goal than for the present position,
        seen right after writing a new homing offset (gone after a power cycle)."""
        ids = [self.cfg.joint(n).id for n in names] if names else self.cfg.ids
        if not enable:
            self.bus.sync_write("TORQUE_ENABLE", {i: 0 for i in ids})
            return
        present = self.bus.sync_read("PRESENT_POSITION", ids)
        # outside its EEPROM angle limits the servo drives straight to the limit when the torque
        # comes on (e.g. a knee folded further than the URDF range while the robot sat on it)
        outside = []
        for i in ids:
            lo, hi = self.bus.read(i, "MIN_POSITION_LIMIT"), self.bus.read(i, "MAX_POSITION_LIMIT")
            if (lo or hi != self.tpr - 1) and not lo <= present[i] <= hi:
                j = self.cfg.joint(i)
                q = math.degrees(ticks_to_rad(present[i], j, self.tpr))
                outside.append(f"  {j.name} (id {i}): {q:+.0f} deg, allowed {math.degrees(j.lower):+.0f}.."
                               f"{math.degrees(j.upper):+.0f} deg (tick {present[i]}, limits [{lo}, {hi}])")
        if outside:
            raise TorqueJumpError("joints outside their angle limits - torque stays OFF. Move them into "
                                  "their range by hand first:\n" + "\n".join(outside))
        # the low check torque FIRST: writing the goal already switches the torque on
        limits = self.bus.sync_read("TORQUE_LIMIT", ids)
        self.bus.sync_write("TORQUE_LIMIT", {i: min(v, check_torque) for i, v in limits.items()})
        self.bus.sync_write("GOAL_POSITION", present)
        self.bus.sync_write("TORQUE_ENABLE", {i: 1 for i in ids})
        time.sleep(check_time)
        now = self.bus.sync_read("PRESENT_POSITION", ids)
        moved = [i for i in ids if abs(now[i] - present[i]) > max_jump]
        if moved:
            self.bus.sync_write("TORQUE_ENABLE", {i: 0 for i in ids})
            lines = [f"  {self.cfg.joint(i).name} (id {i}): present {present[i]} -> {now[i]}, "
                     f"goal {self.bus.read(i, 'GOAL_POSITION')}, homing offset {self.bus.read(i, 'HOMING_OFFSET')}"
                     for i in moved]
            raise TorqueJumpError(
                "joints moved when the torque was switched on - torque OFF again:\n" + "\n".join(lines)
                + "\nRight after `calibrate`: power-cycle the servos once (new homing offset).")
        self.bus.sync_write("TORQUE_LIMIT", limits)

    def set_torque_limit(self, fraction: float, names: list[str] | None = None) -> None:
        ids = [self.cfg.joint(n).id for n in names] if names else self.cfg.ids
        v = int(round(1000 * min(max(fraction, 0.0), 1.0)))
        self.bus.sync_write("TORQUE_LIMIT", {i: v for i in ids})

    # ------------------------------------------------------------ PWM mode
    def set_operating_mode(self, mode: int) -> None:
        """MODE_POSITION (the servo firmware closes the loop) or MODE_PWM (open loop duty, the
        host runs the controller, see mcdog.servo.pwm). Torque off, EEPROM mode where needed,
        verified by reading back (``set_mode``, raises ModeError). PWM mode reports raw encoder
        ticks: the homing offsets are read here and subtracted in read_state."""
        set_mode(self.bus, self.cfg.ids, mode)
        self.pwm_offsets = ({i: _read_retry(self.bus, i, "HOMING_OFFSET") for i in self.cfg.ids}
                            if mode == MODE_PWM else None)

    def duty_values(self, duty: Mapping[str, float]) -> dict[int, int]:
        """Joint duty (-1..1, positive = towards positive joint angles) -> GOAL_PWM per servo id."""
        values = {}
        for name, d in duty.items():
            j = self.cfg.joint(name)
            values[j.id] = int(round(PWM_SIGN * j.sign * 1000.0 * min(max(float(d), -1.0), 1.0)))
        return values

    def write_duty(self, duty: Mapping[str, float]) -> None:
        """PWM mode: motor duty per joint as a fraction -1..1 of the supply voltage, positive =
        towards positive joint angles. One sync write. (The PWM loop uses read_state(duty=...).)"""
        self.bus.sync_write("GOAL_PWM", self.duty_values(duty))

    def torque_pwm(self, enable: bool) -> None:
        """PWM mode: duty 0 first, then the torque on / off (no goal position to check)."""
        ids = self.cfg.ids
        self.bus.sync_write("GOAL_PWM", {i: 0 for i in ids})
        self.bus.sync_write("TORQUE_ENABLE", {i: int(enable) for i in ids})

    def set_profile(self, velocity: int = 0, acceleration: int = 0, names: list[str] | None = None) -> None:
        """Servo-internal motion profile. 0/0 = as fast as possible (use for RL)."""
        ids = [self.cfg.joint(n).id for n in names] if names else self.cfg.ids
        self.bus.sync_write("GOAL_VELOCITY", {i: velocity for i in ids})
        self.bus.sync_write("ACCELERATION", {i: acceleration for i in ids})

    def move_to(self, targets: Mapping[str, float], duration: float = 2.0, rate: float = 50.0,
                on_step=None) -> JointState:
        """Interpolate linearly (cosine-smoothed) from the current pose to ``targets``."""
        names = list(targets)
        start = self.read_state([self.cfg.joint(n) for n in names]).position
        goal = np.array([self.clamp(n, targets[n]) for n in names])
        steps = max(1, int(duration * rate))
        t0 = time.monotonic()
        for k in range(1, steps + 1):
            s = 0.5 - 0.5 * math.cos(math.pi * k / steps)
            self.command(dict(zip(names, (start + s * (goal - start)).tolist())))
            if on_step:
                on_step(k / steps)
            sleep = t0 + k / rate - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
        return self.read_state()
