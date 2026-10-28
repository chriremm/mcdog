"""``mcdog-servo``: set up, calibrate and test the 12 STS3215 servos.

Typical order (details in docs/servo-setup.md)::

    mcdog-servo scan                      # what is on the bus?
    mcdog-servo assign                    # new servos one by one: ID + EEPROM defaults + center
    # mount the horns, assemble the legs
    mcdog-servo calibrate                 # legs straight down -> homing offsets + angle limits
    mcdog-servo verify-signs              # does +q move the way the URDF says?
    mcdog-servo range-test                # slow low-torque sweep of every joint
    mcdog-servo monitor                   # live voltage / temperature / load
    mcdog-servo sysid LF_KFE --mode step  # actuator data for the simulation

Every command accepts ``--virtual`` to run against simulated servos.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from ..config import RobotConfig, load_config, save_calibration
from . import calibration as C
from . import registers as R
from .bus import ServoBus
from .robot import Robot, tick_limits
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


def _open(args) -> tuple[RobotConfig, ServoBus]:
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
        for j in cfg.joints:
            s = VirtualServo(j.id, shaft_tick=2048 + rng.randint(-150, 150))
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
    cfg, bus = _open(args)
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
    _, bus = _open(args)
    sys.exit(0 if bus.ping(args.id) else f"servo {args.id} does not answer")


def cmd_dump(args) -> None:
    _, bus = _open(args)
    for reg in R.REGISTERS.values():
        try:
            v = bus.read(args.id, reg)
        except Exception as e:  # noqa: BLE001 - show and continue
            v = f"<{e}>"
        print(f"{reg.address:3d}  {reg.name:30s} {v!s:>8} {reg.unit}{'  (EEPROM)' if reg.eeprom else ''}")


def cmd_set_id(args) -> None:
    _, bus = _open(args)
    if not bus.ping(args.old):
        sys.exit(f"servo {args.old} does not answer")
    if bus.ping(args.new):
        sys.exit(f"id {args.new} is already in use on this bus")
    bus.change_id(args.old, args.new)
    print(f"id {args.old} -> {args.new}")


def cmd_set_baud(args) -> None:
    _, bus = _open(args)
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
    cfg, bus = _open(args)
    ids = args.ids or cfg.ids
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
    """Interactive: give every new servo its joint id, EEPROM defaults and center it."""
    cfg, bus = _open(args)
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
        if args.center:
            bus.write(j.id, "TORQUE_LIMIT", int(1000 * cfg.safety["test_torque_limit"]))
            bus.write(j.id, "GOAL_POSITION", int(cfg.servo["center_tick"]))
            bus.write(j.id, "TORQUE_ENABLE", 1)
            time.sleep(0.5)
            bus.write(j.id, "TORQUE_ENABLE", 0)
            print(f"  centered at tick {cfg.servo['center_tick']}")
        print(f"  -> put a label '{j.id} {j.name}' on the servo case")


def cmd_calibrate(args) -> None:
    cfg, bus = _open(args)
    joints = _select(cfg, args.joints)
    bus.sync_write("TORQUE_ENABLE", {j.id: 0 for j in joints})
    print("Torque is OFF. Put the robot on its stand and hold every selected leg in the ZERO pose:")
    print("  all legs straight down, hip ab/adduction 0 (use the printed calibration jig).")
    _ask("Press Enter when all legs are in place.", args, "")
    for j in joints:
        off = C.calibrate_zero(bus, j, int(cfg.servo["center_tick"]))
        lo, hi = C.write_position_limits(bus, j, margin=0.0, ticks_per_rev=int(cfg.servo["ticks_per_rev"]))
        print(f"  {j.name:7s} id {j.id:2d}: homing offset {off:+5d}  limits [{lo}, {hi}] "
              f"({math.degrees(j.lower):.0f}..{math.degrees(j.upper):.0f} deg)")
    for j in cfg.joints:
        if j not in joints and not j.calibrated:
            print(f"  warning: {j.name} still uncalibrated")
    path = save_calibration(cfg, args.calibration)
    print(f"wrote {path}. Next: mcdog-servo verify-signs")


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
                print(f"  sign of {j.name} flipped to {j.sign:+d}")
            break
        robot.torque(False, [j.name])
    if changed:
        print(f"wrote {save_calibration(cfg, args.calibration)}. Update config/robot.yaml signs too "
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
    widths = (7, 4, 8, 8, 7, 6, 6)
    try:
        while True:
            s = robot.read_state()
            lines = [_fmt_row(("joint", "id", "q[deg]", "dq[d/s]", "tau[Nm]", "V", "degC"), widths)]
            for i, j in enumerate(cfg.joints):
                warn = " !" if s.temperature[i] >= cfg.safety["max_temperature"] or \
                    s.voltage[i] <= cfg.safety["min_voltage"] else ""
                lines.append(_fmt_row((j.name, j.id, f"{math.degrees(s.position[i]):.1f}",
                                       f"{math.degrees(s.velocity[i]):.0f}", f"{s.effort[i]:.2f}",
                                       f"{s.voltage[i]:.1f}", f"{s.temperature[i]:.0f}"), widths) + warn)
            sys.stdout.write("\x1b[H\x1b[2J" + "\n".join(lines) + "\n")
            sys.stdout.flush()
            if args.once:
                break
            time.sleep(1.0 / args.rate)
    except KeyboardInterrupt:
        pass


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


def cmd_sysid(args) -> None:
    """Record a step / chirp / stiffness test on one joint for actuator modelling."""
    cfg, bus = _open(args)
    _require_calibration(cfg, args.force)
    robot = Robot(cfg, bus)
    j = cfg.joint(args.joint)
    robot.set_torque_limit(args.torque_limit, [j.name])
    robot.set_profile(0, 0, [j.name])
    robot.torque(True, [j.name])
    q0 = robot.read_state([j]).position[0] if args.q0 is None else math.radians(args.q0)
    robot.move_to({j.name: q0}, duration=1.0)
    if args.mode == "stiffness":
        print("Push the leg by hand in both directions for the next seconds ...")
    rows = []
    t0 = time.monotonic()
    while (t := time.monotonic() - t0) < args.duration:
        if args.mode == "step":
            q_cmd = q0 + (math.radians(args.amplitude) if t > 0.5 else 0.0)
        elif args.mode == "chirp":
            f = args.f0 + (args.f1 - args.f0) * t / args.duration
            q_cmd = q0 + math.radians(args.amplitude) * math.sin(2 * math.pi * f * t)
        else:
            q_cmd = q0
        robot.command({j.name: q_cmd})
        s = robot.read_state([j])
        rows.append((t, q_cmd, s.position[0], s.velocity[0], s.effort[0], s.voltage[0]))
        time.sleep(max(0.0, 1.0 / args.rate - (time.monotonic() - t0 - t)))
    robot.move_to({j.name: q0}, duration=0.5)
    robot.torque(False, [j.name])
    out = Path(args.out or f"sysid_{j.name}_{args.mode}_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "q_cmd", "q", "dq", "tau", "voltage"])
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} samples, {len(rows)/args.duration:.0f} Hz)")
    data = np.array(rows)
    if args.mode == "step":
        print_step_fit(data, math.radians(args.amplitude), 0.5)
    elif args.mode == "stiffness":
        err = data[:, 1] - data[:, 2]
        if np.ptp(err) > 1e-3:
            k = np.polyfit(err, data[:, 4], 1)[0]
            print(f"effective stiffness ~ {k:.2f} Nm/rad (Present_Load based, rough) "
                  "-> compare with actuator.stiffness in config/robot.yaml")


def print_step_fit(data: np.ndarray, amp: float, t_step: float) -> None:
    t, q = data[:, 0], data[:, 2]
    pre = q[t < t_step]
    if len(pre) == 0:
        return
    base = pre.mean()
    resp = (q - base) / amp
    after = t >= t_step
    try:
        t_dead = t[after][np.argmax(resp[after] > 0.05)] - t_step
        t63 = t[after][np.argmax(resp[after] > 0.632)] - t_step
        t90 = t[after][np.argmax(resp[after] > 0.9)] - t_step
    except ValueError:
        return
    final = resp[t > t[-1] - 0.3].mean()
    print(f"step: dead time {t_dead*1e3:.0f} ms, T63 {t63*1e3:.0f} ms, T90 {t90*1e3:.0f} ms, "
          f"overshoot {max(0.0, resp.max() - 1)*100:.0f} %, final {final*100:.0f} %")
    print("-> actuator.latency ~ dead time; a first-order lag tau ~ T63 - dead time")


# --------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mcdog-servo", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="robot.yaml (default: config/robot.yaml or $MCDOG_CONFIG)")
    p.add_argument("--calibration", help="calibration.yaml (default: config/calibration.yaml)")
    p.add_argument("--port", help="serial port (default: bus.port from robot.yaml)")
    p.add_argument("--baud", type=int, help="baud rate (default: bus.baudrate from robot.yaml)")
    p.add_argument("--virtual", action="store_true", help="use simulated servos, no hardware")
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
    sp = add("assign", cmd_assign, "wizard: new servos one by one -> id, EEPROM defaults, center")
    sp.add_argument("joints", nargs="*")
    sp.add_argument("--max-id", type=int, default=20)
    sp.add_argument("--no-center", dest="center", action="store_false")
    sp = add("calibrate", cmd_calibrate, "zero pose -> homing offsets + angle limits -> calibration.yaml")
    sp.add_argument("joints", nargs="*")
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
    sp = add("sysid", cmd_sysid, "record step/chirp/stiffness data of one joint -> CSV")
    sp.add_argument("joint")
    sp.add_argument("--mode", choices=["step", "chirp", "stiffness"], default="step")
    sp.add_argument("--amplitude", type=float, default=10.0, help="deg")
    sp.add_argument("--q0", type=float, help="deg, default: current position")
    sp.add_argument("--duration", type=float, default=3.0)
    sp.add_argument("--f0", type=float, default=0.5)
    sp.add_argument("--f1", type=float, default=8.0)
    sp.add_argument("--rate", type=float, default=200.0)
    sp.add_argument("--torque-limit", type=float, default=1.0)
    sp.add_argument("--out")
    sp.add_argument("--force", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()

