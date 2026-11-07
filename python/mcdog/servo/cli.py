"""``mcdog-servo``: set up, calibrate and test the 12 STS3215 servos.

Typical order (details in docs/servo-setup.md)::

    mcdog-servo scan                      # what is on the bus?
    mcdog-servo assign                    # new servos one by one: ID + EEPROM defaults
    # mount the horns, assemble the legs
    mcdog-servo calibrate                 # joint by joint: zero position -> homing offsets + limits
    mcdog-servo verify-signs              # does +q move the way the URDF says?
    mcdog-servo range-test                # slow low-torque sweep of every joint
    mcdog-servo monitor                   # live voltage / temperature / load
    mcdog-servo mirror                    # move the legs by hand, watch the MuJoCo model follow
    mcdog-sysid suite LF_KFE              # actuator identification (separate tool)

Every command accepts ``--virtual`` to run against simulated servos.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import signal
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

from ..config import RobotConfig, load_config, repo_root, save_calibration
from . import calibration as C
from . import registers as R
from .bus import ServoBus
from .protocol import ProtocolError, TimeoutError_
from .robot import ModeError, Robot, TorqueJumpError, reset_to_position_mode, tick_limits
from .supply import describe
from .temperature import TemperatureFilter
from .virtual import VirtualSerial, VirtualServo

MOTION_HINT = {
    "HAA": "the FOOT moves to the robot's LEFT (left legs: outward, right legs: inward)",
    "HFE": "the whole leg swings BACKWARD (foot toward the tail)",
    "KFE": "the lower leg swings BACKWARD (foot toward the tail)",
}


# --------------------------------------------------------------------------- helpers
def _ask(prompt: str, args, default: str = "y") -> str:
    if getattr(args, "yes", False):
        print(f"{prompt} [{default}] (--yes)")
        return default
    ans = input(f"{prompt} ").strip().lower()
    return ans or default


_OPEN_BUSES: list[tuple[ServoBus, list[int]]] = []  # for the Ctrl-C torque-off in main()


def _open(args, detect: bool = True) -> tuple[RobotConfig, ServoBus]:
    """Load the config and open the bus. With ``detect`` the joint list is reduced to the
    servos that answer, so single legs can be set up and tested before the robot is complete."""
    if args.virtual and not args.calibration:
        # never touch the real robot's calibration from a simulated session
        args.calibration = str(Path(tempfile.gettempdir()) / "mcdog_virtual_calibration.yaml")
    cfg = load_config(args.config, args.calibration)
    if cfg.urdf_path is None:
        print(f"warning: URDF {cfg.raw['description']['urdf']} not found - joint limits default to +-180 deg",
              file=sys.stderr)
    if args.virtual:
        rng = random.Random(0)  # same "assembly errors" in every run
        servos = []
        legs = {leg.strip().upper() for leg in (getattr(args, "virtual_legs", None) or "").split(",") if leg.strip()}
        for j in cfg.joints:
            s = VirtualServo(j.id, shaft_tick=2048 + rng.randint(-150, 150))
            if legs and j.leg not in legs:
                continue
            if j.calibrated:  # restore what a previous virtual run wrote to the EEPROM
                lo, hi = tick_limits(j)
                s.set("HOMING_OFFSET", j.homing_offset)
                s.set("MIN_POSITION_LIMIT", lo)
                s.set("MAX_POSITION_LIMIT", hi)
            servos.append(s)
        bus = ServoBus(VirtualSerial(servos), timeout=0.01)
    else:
        bus = ServoBus(args.port or cfg.bus["port"], args.baud or int(cfg.bus["baudrate"]),
                       float(cfg.bus.get("timeout", 0.02)))
    if detect:
        timeout, bus.timeout = bus.timeout, 0.005
        present = [j.id for j in cfg.joints if bus.ping(j.id)]
        bus.timeout = timeout
        if not present:
            sys.exit("no configured servo answers - power on? right port? IDs assigned? (mcdog-servo scan)")
        if len(present) < len(cfg.joints):
            missing = [j.name for j in cfg.joints if j.id not in present]
            cfg.restrict(present)
            print(f"note: {len(present)}/{len(present) + len(missing)} servos answer, working with "
                  f"{', '.join(cfg.joint_names)}", file=sys.stderr)
    if detect and not args.virtual:
        try:  # servos left in PWM mode would read raw ticks: every angle off by its homing offset
            switched = reset_to_position_mode(bus, cfg.ids)
            if switched:
                print(f"note: servo(s) {switched} were in PWM mode (servo bridge stopped without clean-up?): "
                      "duty 0, torque off, back to position mode", file=sys.stderr)
        except (ProtocolError, TimeoutError_, ModeError) as e:
            sys.exit(f"servos not safely in position mode ({e}) - is the servo bridge (mcdog service) still "
                     "running? Stop it first: sudo systemctl stop mcdog")
    if detect:
        try:  # every command says what the supply is at
            volts = min(bus.sync_read("PRESENT_VOLTAGE", cfg.ids).values()) / 10.0
            low = volts < float(cfg.safety.get("low_voltage", 11.1))
            print(f"{'WARNING ' if low else ''}supply {describe(volts)}"
                  + (" - charge the battery" if low else ""), file=sys.stderr)
        except (ProtocolError, TimeoutError_):
            pass
    _OPEN_BUSES.append((bus, cfg.ids))
    return cfg, bus


def _select(cfg: RobotConfig, names: list[str] | None):
    if not names:
        return list(cfg.joints)
    out = []
    for n in names:
        if n.upper() in ("LF", "RF", "LH", "RH"):
            out += [j for j in cfg.joints if j.leg == n.upper()]
        elif n.upper() in ("HAA", "HFE", "KFE"):
            out += [j for j in cfg.joints if j.kind == n.upper()]
        elif n.isdigit():
            out.append(cfg.joint(int(n)))
        else:
            out.append(cfg.joint(n))
    return out


def _require_calibration(cfg: RobotConfig, force: bool) -> None:
    if not cfg.is_calibrated and not force:
        sys.exit(f"no calibration for all joints in {cfg.calibration_path}. Run `mcdog-servo calibrate` "
                 "first (or pass --force if you know what you are doing).")


def _fmt_row(cols, widths):
    return "  ".join(str(c).rjust(w) for c, w in zip(cols, widths))


# --------------------------------------------------------------------------- commands
def cmd_scan(args) -> None:
    cfg, bus = _open(args, detect=False)
    bauds = list(R.BAUD_RATES) if args.all_bauds else [args.baud or int(cfg.bus["baudrate"])]
    for baud in bauds:
        if not args.virtual and hasattr(bus.ser, "baudrate"):
            bus.ser.baudrate = baud
        bus.timeout = 0.005
        found = bus.scan(range(0, args.max_id + 1))
        names = {j.id: j.name for j in cfg.joints}
        print(f"{baud:>8} baud: {len(found)} servo(s)")
        for sid in found:
            model = bus.read(sid, "MODEL_NUMBER")
            pos = bus.read(sid, "PRESENT_POSITION")
            volt = bus.read(sid, "PRESENT_VOLTAGE") / 10
            print(f"   id {sid:3d}  {names.get(sid, '-'):7s} model {model}  pos {pos:4d}  {volt:.1f} V")


def cmd_ping(args) -> None:
    _, bus = _open(args, detect=False)
    sys.exit(0 if bus.ping(args.id) else f"servo {args.id} does not answer")


def cmd_dump(args) -> None:
    _, bus = _open(args, detect=False)
    for reg in R.REGISTERS.values():
        try:
            v = bus.read(args.id, reg)
        except Exception as e:  # noqa: BLE001 - show and continue
            v = f"<{e}>"
        print(f"{reg.address:3d}  {reg.name:30s} {v!s:>8} {reg.unit}{'  (EEPROM)' if reg.eeprom else ''}")


def cmd_set_id(args) -> None:
    _, bus = _open(args, detect=False)
    if not bus.ping(args.old):
        sys.exit(f"servo {args.old} does not answer")
    if bus.ping(args.new):
        sys.exit(f"id {args.new} is already in use on this bus")
    bus.change_id(args.old, args.new)
    print(f"id {args.old} -> {args.new}")


def cmd_set_baud(args) -> None:
    _, bus = _open(args, detect=False)
    code = R.BAUD_RATES[args.rate]
    bus.write_eeprom(args.id, {"BAUD_RATE": code})
    print(f"servo {args.id}: baud rate {args.rate} (code {code}). Reconnect at the new rate.")


def cmd_configure(args) -> None:
    cfg, bus = _open(args)
    for j in _select(cfg, args.joints):
        vals = C.apply_eeprom_defaults(bus, j.id, cfg)
        print(f"{j.name} (id {j.id}): {vals}")


def cmd_center(args) -> None:
    """Drive servos to the middle of their range so the horn can be mounted at q = 0."""
    cfg, bus = _open(args, detect=False)
    ids = args.ids or cfg.ids
    if not args.virtual:
        reset_to_position_mode(bus, ids)   # a position goal means nothing to a servo in PWM mode
    for sid in ids:
        C.reset_limits(bus, sid)
        bus.write(sid, "TORQUE_LIMIT", int(1000 * cfg.safety["test_torque_limit"]))
        bus.write(sid, "GOAL_VELOCITY", 600)
        bus.write(sid, "GOAL_POSITION", int(cfg.servo["center_tick"]))
        bus.write(sid, "TORQUE_ENABLE", 1)
    print(f"servo(s) {ids} holding tick {cfg.servo['center_tick']}.")
    print("Mount the horn/idler so that the joint is at its ZERO pose (leg straight down).")
    _ask("Press Enter to release the torque.", args, "")
    bus.sync_write("TORQUE_ENABLE", {sid: 0 for sid in ids})


def cmd_assign(args) -> None:
    """Interactive: give every new servo its joint id and EEPROM defaults. Nothing moves,
    so it is safe on an assembled leg (``center`` is a separate command)."""
    cfg, bus = _open(args, detect=False)
    for j in _select(cfg, args.joints):
        if args.virtual:  # simulate "plug in the next brand-new servo"
            bus.ser.servos = [VirtualServo(1)]
        _ask(f"\nConnect ONLY the servo for {j.name} (target id {j.id}) and press Enter.", args, "")
        bus.timeout = 0.005
        found = bus.scan(range(0, args.max_id + 1))
        bus.timeout = float(cfg.bus.get("timeout", 0.02))
        if len(found) != 1:
            print(f"  expected exactly one servo, found {found or 'none'} - skipped")
            continue
        if found[0] != j.id:
            bus.change_id(found[0], j.id)
        vals = C.apply_eeprom_defaults(bus, j.id, cfg)
        C.reset_limits(bus, j.id)
        print(f"  id {found[0]} -> {j.id}, EEPROM {vals}")
        print(f"  -> put a label '{j.id} {j.name}' on the servo case")


ZERO_POSE_HINT = {
    "HAA": "hip ab/adduction 0: the leg is not splayed, its plane is vertical seen from the front",
    "HFE": "the THIGH points straight down (vertical, seen from the side)",
    "KFE": "the LOWER LEG is in line with the thigh (knee fully straight)",
}


def _wait_with_live_angle(bus: ServoBus, j, prompt: str, args, tpr: int) -> str:
    """Prompt and, while waiting for the answer, show the joint's current angle on one line."""
    if getattr(args, "yes", False) or not sys.stdin.isatty():
        return _ask(prompt, args, "")
    import threading

    answer: dict[str, str] = {}

    def read_line():
        try:
            answer["a"] = input()
        except EOFError:
            answer["a"] = "q"

    print(prompt)
    t = threading.Thread(target=read_line, daemon=True)
    t.start()
    ref = "current calibration" if j.calibrated else "uncalibrated"
    while t.is_alive():
        try:
            tick = bus.read(j.id, "PRESENT_POSITION")
            deg = math.degrees(j.sign * (tick - j.zero_tick) * 2 * math.pi / tpr)
            sys.stdout.write(f"\r    now {deg:+7.1f} deg ({ref}), tick {tick:4d}   ")
        except Exception:  # noqa: BLE001 - a missed read only skips one display update
            pass
        sys.stdout.flush()
        time.sleep(0.15)
    sys.stdout.write("\n")
    return answer.get("a", "").strip().lower()


def _calibrate_one(bus: ServoBus, cfg: RobotConfig, j, tpr: int) -> None:
    off = C.calibrate_zero(bus, j, int(cfg.servo["center_tick"]))
    lo, hi = C.write_position_limits(bus, j, margin=0.0, ticks_per_rev=tpr)
    print(f"  {j.name:7s} id {j.id:2d}: homing offset {off:+5d}  limits [{lo}, {hi}] "
          f"({math.degrees(j.lower):.0f}..{math.degrees(j.upper):.0f} deg)")


def cmd_calibrate(args) -> None:
    cfg, bus = _open(args)
    joints = _select(cfg, args.joints)
    tpr = int(cfg.servo["ticks_per_rev"])
    bus.sync_write("TORQUE_ENABLE", {j.id: 0 for j in joints})
    print("Torque is OFF. Robot (or leg) on its stand, legs hanging free.")
    done, skipped = [], []
    if args.all_at_once:
        print("Hold every selected leg in the ZERO pose: all legs straight down, hip ab/adduction 0.")
        _ask("Press Enter when all legs are in place.", args, "")
        for j in joints:
            _calibrate_one(bus, cfg, j, tpr)
            done.append(j.name)
        save_calibration(cfg, args.calibration)
    else:
        print("Joint by joint: bring the joint to its zero position, hold it, press Enter.")
        print("  Enter = calibrate this joint   s = skip   q = quit (calibrated joints are kept)")
        for k, j in enumerate(joints, 1):
            prompt = f"\n[{k}/{len(joints)}] {j.name} (id {j.id}): {ZERO_POSE_HINT[j.kind]}"
            ans = _wait_with_live_angle(bus, j, prompt, args, tpr)
            if ans.startswith("q"):
                break
            if ans.startswith("s"):
                skipped.append(j.name)
                continue
            _calibrate_one(bus, cfg, j, tpr)
            done.append(j.name)
            save_calibration(cfg, args.calibration)   # after every joint: an abort loses nothing
    missing = [j.name for j in cfg.joints if not j.calibrated]
    print(f"\ncalibrated: {', '.join(done) or 'none'}" + (f"   skipped: {', '.join(skipped)}" if skipped else ""))
    if missing:
        print(f"still uncalibrated: {', '.join(missing)}")
    if not done:
        return
    print(f"wrote {cfg.calibration_path}.")
    print("Switch the servo power OFF and ON once: some firmware applies a new homing offset to the")
    print("goal position only after a restart, and the joint would jump when the torque comes on.")
    print("Next: mcdog-servo verify-signs " + " ".join(args.joints or []))


def cmd_verify_signs(args) -> None:
    cfg, bus = _open(args)
    _require_calibration(cfg, args.force)
    robot = Robot(cfg, bus)
    robot.set_torque_limit(cfg.safety["test_torque_limit"])
    robot.set_profile(velocity=800, acceleration=20)
    changed = False
    for j in _select(cfg, args.joints):
        robot.torque(True, [j.name])
        q0 = robot.read_state([j]).position[0]
        while True:
            robot.move_to({j.name: q0 + args.delta}, duration=1.0)
            ans = _ask(f"{j.name}: moved +{math.degrees(args.delta):.0f} deg. Expected: {MOTION_HINT[j.kind]}. "
                       "Correct? [Y]es / [n]o / [r]epeat", args, "y")
            robot.move_to({j.name: q0}, duration=1.0)
            if ans.startswith("r"):
                continue
            if ans.startswith("n"):
                j.sign = -j.sign
                C.write_position_limits(bus, j, ticks_per_rev=robot.tpr)
                changed = True
                # saved right away, so an abort (Ctrl-C, power off) does not lose the answers so far
                save_calibration(cfg, args.calibration)
                print(f"  sign of {j.name} flipped to {j.sign:+d} (saved)")
            break
        robot.torque(False, [j.name])
    if changed:
        print(f"wrote {cfg.calibration_path}. Update config/robot.yaml signs too "
              "if this robot is the reference build.")
    else:
        print("all signs confirmed")


def cmd_range_test(args) -> None:
    cfg, bus = _open(args)
    _require_calibration(cfg, args.force)
    robot = Robot(cfg, bus)
    limit = cfg.safety["test_torque_limit"]
    robot.set_torque_limit(limit)
    robot.set_profile(0, 0)
    print("Robot must hang on its stand with all feet free. Ctrl-C aborts (torque off).")
    _ask("Press Enter to start.", args, "")
    base = cfg.pose(args.base_pose)
    robot.torque(True)
    robot.move_to(base, duration=2.0)
    results = []
    try:
        for j in _select(cfg, args.joints):
            lo = j.lower + (base[j.name] - j.lower) * (1 - args.fraction)
            hi = j.upper - (j.upper - base[j.name]) * (1 - args.fraction)
            worst_err = worst_tau = 0.0
            blocked = False
            for target in (lo, hi, base[j.name]):
                q_start = robot.read_state([j]).position[0]
                n = max(2, int(abs(target - q_start) / args.speed * 50))
                for k in range(1, n + 1):
                    q_cmd = q_start + (target - q_start) * k / n
                    robot.command({j.name: q_cmd})
                    time.sleep(0.02)
                    s = robot.read_state([j])
                    err = abs(s.position[0] - q_cmd)
                    worst_err, worst_tau = max(worst_err, err), max(worst_tau, abs(s.effort[0]))
                    if err > args.max_error:
                        blocked = True
                        break
                if blocked:
                    robot.move_to({j.name: base[j.name]}, duration=1.0)
                    break
            status = "BLOCKED" if blocked else "ok"
            results.append((j.name, math.degrees(lo), math.degrees(hi), math.degrees(worst_err), worst_tau, status))
            print(f"  {j.name:7s} {math.degrees(lo):7.1f} .. {math.degrees(hi):6.1f} deg  "
                  f"max err {math.degrees(worst_err):5.1f} deg  max |tau| {worst_tau:.2f} Nm  {status}")
    finally:
        robot.torque(False)
    if any(r[-1] != "ok" for r in results):
        sys.exit("some joints did not reach their range - check for collisions, cables, calibration")


def cmd_monitor(args) -> None:
    cfg, bus = _open(args)
    robot = Robot(cfg, bus)
    temp_filter = TemperatureFilter()
    widths = (7, 4, 8, 8, 7, 6, 6, 6)
    try:
        while True:
            s = robot.read_state()
            temp = temp_filter.update(s.temperature)  # median: the servo reports single glitches
            amps = robot.currents()
            lines = [_fmt_row(("joint", "id", "q[deg]", "dq[d/s]", "tau[Nm]", "I[A]", "V", "degC"), widths)]
            for i, j in enumerate(cfg.joints):
                warn = " !" if temp[i] >= cfg.safety["max_temperature"] or \
                    s.voltage[i] <= cfg.safety["min_voltage"] else ""
                lines.append(_fmt_row((j.name, j.id, f"{math.degrees(s.position[i]):.1f}",
                                       f"{math.degrees(s.velocity[i]):.0f}", f"{s.effort[i]:.2f}",
                                       f"{amps[i]:.2f}", f"{s.voltage[i]:.1f}", f"{temp[i]:.0f}"),
                                      widths) + warn)
            lines.append(f"total current {amps.sum():.2f} A")
            sys.stdout.write("\x1b[H\x1b[2J" + "\n".join(lines) + "\n")
            sys.stdout.flush()
            if args.once:
                break
            time.sleep(1.0 / args.rate)
    except KeyboardInterrupt:
        pass


def cmd_mirror(args) -> None:
    """The MuJoCo model shows the measured joint angles.

    Default: torque off, move the legs by hand and watch the model follow. If a joint
    turns the other way than in the model, its sign is wrong (``verify-signs``).
    ``--control``: the actuator sliders (right panel, "Control") drive the real joints at
    ``--torque-limit``. The goal goes straight to the servos, which ramp to it with their own
    speed / acceleration profile (``--speed``, ``--accel``): smooth, unlike stepping the goal
    from here at the loop rate. Torque goes off when the window closes."""
    import mujoco
    from mujoco import viewer as mj_viewer

    cfg, bus = _open(args)
    _require_calibration(cfg, args.force)
    robot = Robot(cfg, bus)
    m = mujoco.MjModel.from_xml_path(str(args.scene))
    d = mujoco.MjData(m)
    d.qpos[2] = 0.3  # body floats above the floor, legs hang free (kinematics only, no physics)
    qadr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j.name)] for j in cfg.joints]
    act = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j.name) for j in cfg.joints]
    for j, a in zip(cfg.joints, act):  # sliders span the joint range (soft limits)
        m.actuator_ctrllimited[a] = 1
        m.actuator_ctrlrange[a] = (robot.clamp(j.name, j.lower), robot.clamp(j.name, j.upper))
    q = robot.read_state().position
    d.ctrl[act] = q  # sliders start where the joints are, nothing jumps
    if args.control:
        robot.set_torque_limit(args.torque_limit)
        tick = robot.tpr / (2 * math.pi)
        robot.set_profile(velocity=max(1, min(32767, round(args.speed * tick))),  # tick/s
                          acceleration=max(1, min(254, round(args.accel * tick / 100))))  # 100 tick/s^2
        robot.torque(True)
        print(f"CONTROL {', '.join(cfg.joint_names)}: drag the sliders in the right panel (Control). "
              f"Torque {args.torque_limit:.0%}, max {math.degrees(args.speed):.0f} deg/s, "
              f"{math.degrees(args.accel):.0f} deg/s^2. Close the window to stop (torque OFF).")
    else:
        robot.torque(False)
        print(f"MIRROR {', '.join(cfg.joint_names)}: torque OFF, move the legs by hand. Close the window to stop.")
    dt = 1.0 / args.rate
    stop = []  # Ctrl+C ends the loop like closing the window; an exception would hang the viewer thread
    signal.signal(signal.SIGINT, lambda *_: stop.append(True))
    code = 1
    bad = bus_errors = 0
    try:
        with mj_viewer.launch_passive(m, d) as v:
            while v.is_running() and not stop:
                t0 = time.monotonic()
                if args.control:
                    with v.lock():
                        goal = d.ctrl[act].copy()
                    robot.command(dict(zip(cfg.joint_names, goal.tolist())))
                try:
                    s = robot.read_state()
                    bad = 0
                except (ProtocolError, TimeoutError_) as e:
                    # single corrupted replies happen (noise on the bus): skip, stop only if it persists
                    bad, bus_errors = bad + 1, bus_errors + 1
                    print(f"bus error ({bad} in a row, {bus_errors} total): {e}", file=sys.stderr)
                    if bad >= 5:
                        raise
                    continue
                with v.lock():
                    d.qpos[qadr] = s.position
                    if not args.control:
                        d.ctrl[act] = s.position
                    mujoco.mj_kinematics(m, d)
                lines = [f"{math.degrees(qi):+6.1f} deg" for qi in s.position]
                if args.control:
                    lines = [f"{a}  (goal {math.degrees(g):+6.1f})" for a, g in zip(lines, d.ctrl[act])]
                v.set_texts((None, None, "\n".join(cfg.joint_names), "\n".join(lines)))
                v.sync()
                time.sleep(max(0.0, dt - (time.monotonic() - t0)))
    except Exception:  # noqa: BLE001 - os._exit below would swallow it
        traceback.print_exc()
        code = 1
    else:
        code = 0
    finally:
        if args.control:
            try:
                robot.torque(False)
                print("torque OFF")
            except Exception as e:  # noqa: BLE001
                print(f"could not switch the torque off: {e} - cut the servo power", file=sys.stderr)
        # the MuJoCo viewer can hang or segfault at interpreter shutdown (seen on Wayland)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)


class _Keyboard:
    """Single key presses from the terminal without Enter (cbreak mode), restored on exit."""

    def __enter__(self):
        import termios
        import tty

        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        return self

    def __exit__(self, *exc):
        import termios

        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def key(self) -> str | None:
        import select

        if select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.read(1)
        return None


WALK_HELP = """keys:  1 stand up   2 walk   3 sit down   0 / x torque OFF   Ctrl-C quit (torque OFF)
       w/s forward/back   a/d left/right   q/e turn   space zero velocity"""


def cmd_walk(args) -> None:
    """Run an exported policy on the robot from this computer, without ROS and without IMU.

    The same mode machine as the ROS policy node (mcdog.controller): stand up through the
    crouch pose, walk with the policy, sit down. Keyboard for the velocity command. Only
    policies without IMU inputs (Mcdog-Velocity-Flat-NoImu-v0): there is no IMU here, so there
    is also no fall detection. First runs: robot on its stand, legs in the air."""
    from ..controller import Controller, Mode
    from ..policy import DeploySpec, OnnxPolicy, RobotObservation

    deploy = Path(args.deploy)
    spec = DeploySpec.load(deploy)
    if spec.uses_imu:
        sys.exit(f"{deploy} uses IMU observations; this tool has no IMU. Train/export "
                 "Mcdog-Velocity-Flat-NoImu-v0, or run the policy on the Pi with ROS.")
    import yaml

    ranges = yaml.safe_load(deploy.read_text()).get("command_ranges") or {}
    lim = [ranges.get(k, [-0.3, 0.3]) for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")]
    policy = OnnxPolicy(args.policy or deploy.with_name("policy.onnx"))

    cfg, bus = _open(args)
    missing = [n for n in spec.joint_names if n not in cfg.joint_names]
    if missing:
        sys.exit(f"the policy needs all 12 joints, not answering: {', '.join(missing)}")
    _require_calibration(cfg, args.force)
    robot = Robot(cfg, bus)
    robot.torque(False)
    robot.set_torque_limit(args.torque_limit)
    robot.set_profile(0, 0)  # like the ROS bridge: no servo-internal ramp under the policy
    ctrl = Controller(cfg, spec, policy)
    cmd = [0.0, 0.0, 0.0]
    steps = {"w": (0, args.step), "s": (0, -args.step), "a": (1, args.step), "d": (1, -args.step),
             "q": (2, 2 * args.step), "e": (2, -2 * args.step)}
    dt = spec.control_dt
    print(f"policy {deploy.parent.parent.name}: {spec.obs_dim} obs, {dt*1e3:.0f} ms, torque limit "
          f"{args.torque_limit:.0%}, commands vx {lim[0]}, vy {lim[1]}, wz {lim[2]}")
    print("NO IMU: no fall detection. Robot on its stand for the first runs, hand on the power.")
    print(WALK_HELP)
    torque = False
    last_print = 0.0
    msg = ""
    s, bad = None, 0
    try:
        with _Keyboard() as kb:
            t_next = time.monotonic()
            while True:
                k = kb.key()
                try:
                    s = robot.read_state()
                    bad = 0
                except (ProtocolError, TimeoutError_):
                    bad += 1  # keep the last state (and targets) for a few cycles
                    if bad >= 5 or s is None:
                        raise
                q = dict(zip(s.names, s.position.tolist()))
                if k in steps:
                    i, d = steps[k]
                    cmd[i] = float(min(max(cmd[i] + d, lim[i][0]), lim[i][1]))
                elif k == " ":
                    cmd = [0.0, 0.0, 0.0]
                elif k in ("1", "2", "3", "0", "x"):
                    what = {"1": "stand", "2": "walk", "3": "sit", "0": "stop", "x": "stop"}[k]
                    if what == "stand" and ctrl.mode == Mode.IDLE:
                        # the stand-up ramp goes straight to the crouch pose: from far away (e.g. the
                        # hind knees folded to +170 deg while sitting) the legs would swing through the floor
                        crouch = cfg.pose("crouch")
                        far = [f"{n} {math.degrees(q[n]):+.0f} deg (crouch {math.degrees(crouch[n]):+.0f})"
                               for n in crouch if abs(q[n] - crouch[n]) > args.max_start_error]
                        if far:
                            msg = "stand refused, move by hand toward the crouch pose first: " + ", ".join(far)
                            what = None
                    if what:
                        ok, msg = ctrl.request(what)
                obs = RobotObservation(np.zeros(3), np.eye(3), q, dict(zip(s.names, s.velocity.tolist())),
                                       np.array(cmd, dtype=np.float32))
                out = ctrl.step(time.monotonic(), obs)
                if out.torque is True and not torque:
                    robot.torque(True)
                    torque = True
                elif out.torque is False and torque:
                    robot.torque(False)
                    torque = False
                if out.targets is not None and torque:
                    robot.command(out.targets)
                now = time.monotonic()
                if now - last_print > 0.25 or k:
                    last_print = now
                    sys.stdout.write(f"\r\x1b[K{ctrl.mode.value:12s} cmd vx {cmd[0]:+.2f} vy {cmd[1]:+.2f} "
                                     f"wz {cmd[2]:+.2f}  {s.voltage.min():.1f} V  {s.temperature.max():.0f} C  "
                                     f"bus err {robot.read_errors}  {msg}")
                    sys.stdout.flush()
                t_next += dt
                sleep = t_next - time.monotonic()
                if sleep > 0:
                    time.sleep(sleep)
                else:
                    t_next = time.monotonic()  # overrun: do not try to catch up
    finally:
        robot.torque(False)
        print("\ntorque OFF")


def cmd_torque(args) -> None:
    cfg, bus = _open(args)
    robot = Robot(cfg, bus)
    names = [j.name for j in _select(cfg, args.joints)]
    robot.torque(args.state == "on", names)
    print(f"torque {args.state}: {', '.join(names)}")


def cmd_move(args) -> None:
    cfg, bus = _open(args)
    _require_calibration(cfg, args.force)
    robot = Robot(cfg, bus)
    robot.set_torque_limit(args.torque_limit)
    robot.torque(True, [args.joint])
    robot.move_to({args.joint: math.radians(args.degrees)}, duration=args.duration)
    print(f"{args.joint}: {math.degrees(robot.read_state([cfg.joint(args.joint)]).position[0]):.1f} deg")


def cmd_pose(args) -> None:
    cfg, bus = _open(args)
    _require_calibration(cfg, args.force)
    robot = Robot(cfg, bus)
    robot.set_torque_limit(args.torque_limit)
    robot.set_profile(0, 0)
    robot.torque(True)
    robot.move_to(cfg.pose(args.name), duration=args.duration)
    print(f"holding pose '{args.name}'.")
    _ask("Press Enter to release the torque (the robot will drop!).", args, "")
    robot.torque(False)


# --------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mcdog-servo", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="robot.yaml (default: config/robot.yaml or $MCDOG_CONFIG)")
    p.add_argument("--calibration", help="calibration.yaml (default: config/calibration.yaml)")
    p.add_argument("--port", help="serial port (default: bus.port from robot.yaml)")
    p.add_argument("--baud", type=int, help="baud rate (default: bus.baudrate from robot.yaml)")
    p.add_argument("--virtual", action="store_true", help="use simulated servos, no hardware")
    p.add_argument("--virtual-legs", metavar="LEGS",
                   help="with --virtual: simulate only these legs, e.g. LF or LF,RF (a partly built robot)")
    p.add_argument("--yes", action="store_true", help="answer prompts with the default (scripts/tests)")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        sp = sub.add_parser(name, help=help_, description=help_)
        sp.set_defaults(fn=fn)
        return sp

    sp = add("scan", cmd_scan, "list servos on the bus")
    sp.add_argument("--all-bauds", action="store_true")
    sp.add_argument("--max-id", type=int, default=20)
    add("ping", cmd_ping, "check one servo").add_argument("id", type=int)
    add("dump", cmd_dump, "print the whole control table of one servo").add_argument("id", type=int)
    sp = add("set-id", cmd_set_id, "change a servo id (only that servo on the bus!)")
    sp.add_argument("old", type=int)
    sp.add_argument("new", type=int)
    sp = add("set-baud", cmd_set_baud, "change the baud rate of a servo")
    sp.add_argument("id", type=int)
    sp.add_argument("rate", type=int, choices=sorted(R.BAUD_RATES))
    sp = add("configure", cmd_configure, "write the EEPROM defaults from robot.yaml")
    sp.add_argument("joints", nargs="*", help="joint names, legs (LF), types (KFE) or ids; default all")
    add("center", cmd_center, "hold servos at the center tick to mount the horns").add_argument(
        "ids", nargs="*", type=int)
    sp = add("assign", cmd_assign, "wizard: new servos one by one -> id, EEPROM defaults")
    sp.add_argument("joints", nargs="*")
    sp.add_argument("--max-id", type=int, default=20)
    sp = add("calibrate", cmd_calibrate,
             "joint by joint: zero position -> homing offset + angle limits -> calibration.yaml")
    sp.add_argument("joints", nargs="*", help="joint names, legs (LF), types (KFE) or ids; default all")
    sp.add_argument("--all-at-once", action="store_true",
                    help="old behaviour: hold all selected legs straight, one Enter for all")
    for name, fn, help_ in (("verify-signs", cmd_verify_signs, "check the direction of every joint"),
                            ("range-test", cmd_range_test, "slow low-torque sweep through the joint ranges")):
        sp = add(name, fn, help_)
        sp.add_argument("joints", nargs="*")
        sp.add_argument("--force", action="store_true", help="run without calibration")
    sub.choices["verify-signs"].add_argument("--delta", type=float, default=math.radians(15))
    rt = sub.choices["range-test"]
    rt.add_argument("--fraction", type=float, default=0.8, help="share of the URDF range to sweep")
    rt.add_argument("--speed", type=float, default=0.6, help="rad/s")
    rt.add_argument("--max-error", type=float, default=0.35, help="rad, tracking error counted as blocked")
    rt.add_argument("--base-pose", default="stand")
    sp = add("monitor", cmd_monitor, "live table of all joints")
    sp.add_argument("--rate", type=float, default=5.0)
    sp.add_argument("--once", action="store_true")
    sp = add("mirror", cmd_mirror, "MuJoCo model follows the real joints, or with --control drives them (needs mujoco)")
    sp.add_argument("--scene", type=Path, default=repo_root() / "sim" / "mujoco" / "scene.xml")
    sp.add_argument("--rate", type=float, default=30.0)
    sp.add_argument("--control", action="store_true", help="the sliders in MuJoCo drive the real joints")
    sp.add_argument("--speed", type=float, default=1.0,
                    help="--control: max joint speed in rad/s (the STS3215 does ~5 at 12 V)")
    sp.add_argument("--accel", type=float, default=10.0,
                    help="--control: joint acceleration in rad/s^2 (servo profile, max ~39)")
    sp.add_argument("--torque-limit", type=float, default=0.35, help="--control: fraction of max torque")
    sp.add_argument("--force", action="store_true", help="run without calibration")
    sp = add("walk", cmd_walk, "run an exported no-IMU policy from this computer (keyboard, no ROS)")
    sp.add_argument("deploy", help="exported deploy.yaml (policy.onnx next to it)")
    sp.add_argument("--policy", help="policy.onnx (default: next to deploy.yaml)")
    sp.add_argument("--torque-limit", type=float, default=0.6, help="fraction of max torque")
    sp.add_argument("--step", type=float, default=0.05, help="m/s per key press (turn: 2x in rad/s)")
    sp.add_argument("--max-start-error", type=float, default=math.radians(150),
                    help="rad; stand up only if every joint is this close to the crouch pose")
    sp.add_argument("--force", action="store_true", help="run without calibration")
    sp = add("torque", cmd_torque, "torque on/off")
    sp.add_argument("state", choices=["on", "off"])
    sp.add_argument("joints", nargs="*")
    sp = add("move", cmd_move, "move one joint to an angle (deg)")
    sp.add_argument("joint")
    sp.add_argument("degrees", type=float)
    sp.add_argument("--duration", type=float, default=1.5)
    sp.add_argument("--torque-limit", type=float, default=0.35)
    sp.add_argument("--force", action="store_true")
    sp = add("pose", cmd_pose, "move all joints to a named pose from robot.yaml")
    sp.add_argument("name")
    sp.add_argument("--duration", type=float, default=3.0)
    sp.add_argument("--torque-limit", type=float, default=0.6)
    sp.add_argument("--force", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        args.fn(args)
    except TorqueJumpError as e:
        sys.exit(str(e))
    except KeyboardInterrupt:
        torque_off_all()
        sys.exit("\ninterrupted - torque OFF")


def torque_off_all() -> None:
    """Best effort: switch off every servo of every bus opened in this process."""
    for bus, ids in _OPEN_BUSES:
        try:
            bus.sync_write("TORQUE_ENABLE", {i: 0 for i in ids})
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()

