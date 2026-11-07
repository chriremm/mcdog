#!/usr/bin/env python3
"""Servo gain tests on the real robot (STS3215), run on the Pi with the mcdog service STOPPED.

    sudo systemctl stop mcdog
    python3 tools/gain_test.py regs                         # P/D/I, mode, acceleration, reg 85 of all servos
    python3 tools/gain_test.py step RH_KFE                  # position mode, P:D grid, leg in the air
    python3 tools/gain_test.py step RH_KFE --grid 32:32,32:0 --maxacc 254
    python3 tools/gain_test.py pwm RH_KFE                   # PWM mode (mode 2), PD on the Pi
    python3 tools/gain_test.py set-gains 32 0               # write P/D to ALL servos (EEPROM)

step / pwm: the leg hangs free (robot held up or on a stand). Per setting the joint does
steps of +-amp around its current angle, sampled as fast as the bus allows (one servo), and
prints t90 (time to 90 % of the step), overshoot, steady error, ripple (velocity std once
settled) and the sample rate. Everything is restored at the end (try/finally): original P/D,
register 85, mode 0, torque off. Results are appended to gain_test.csv.

PWM: duty (0..1000, register 44, bit 10 = sign) from a PD on the Pi, kp in duty/rad and kd in
duty/(rad/s) like jounw/OpenRoboticDog-RL (8000 / 150, |duty| <= 800). Positions are raw ticks
(PWM mode does not apply the homing offset), so only relative motion is used. A short duty
pulse first finds which duty sign turns the tick count up. Watchdog: any error, Ctrl-C or a
joint more than --max-dev from the start angle -> duty 0, torque off, mode 0.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from mcdog.config import load_config  # noqa: E402
from mcdog.servo.bus import ServoBus  # noqa: E402
from mcdog.servo.protocol import decode_sm  # noqa: E402

TICK = 2 * math.pi / 4096
REG85 = 85  # "Maximum_Acceleration", not in the official table (LeRobot / OpenRoboticDog write 254)
OUT = Path(__file__).resolve().parent / "gain_test.csv"
TRACE_DIR = Path(__file__).resolve().parent / "gain_test_traces"


def save_trace(label: str, joint: str, k: int, t, x, prev: int, tgt: int, extra=None):
    """Raw step trace (s, deg relative to the step start) for tools/plot_gain_test.py."""
    import json
    TRACE_DIR.mkdir(exist_ok=True)
    name = f"{time.strftime('%Y%m%d-%H%M%S')}_{joint}_{label.replace(' ', '_').replace('=', '')}_{k}.json"
    d = dict(label=label, joint=joint, step=k, step_deg=(tgt - prev) * TICK * 180 / math.pi,
             t=[round(v, 5) for v in t], q_deg=[round((v - prev) * TICK * 180 / math.pi, 3) for v in x])
    if extra:
        d.update(extra)
    (TRACE_DIR / name).write_text(json.dumps(d))


def open_bus(args):
    cfg = load_config(args.config)
    bus = ServoBus(args.port or cfg.bus["port"], int(cfg.bus["baudrate"]), 0.02)
    return cfg, bus


def read_pos(bus, sid) -> int:
    return decode_sm(bus.read_raw(sid, 56, 2), 15)


def read_pos_vel_load(bus, sid):
    d = bus.read_raw(sid, 56, 6)
    return decode_sm(d[0:2], 15), decode_sm(d[2:4], 15), decode_sm(d[4:6], 10)


def log_row(row: dict):
    new = not OUT.exists()
    with OUT.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def metrics(t, x, t_step, x0, x1):
    """t90, overshoot % and steady error / ripple over the last 40 % of the window."""
    t, x = np.asarray(t), np.asarray(x, float)
    span = x1 - x0
    rel = (x - x0) / span
    after = t >= t_step
    i90 = np.argmax(after & (rel >= 0.9))
    t90 = (t[i90] - t_step) if rel[i90] >= 0.9 else float("nan")
    over = max(0.0, (rel[after].max() - 1.0) * 100)
    tail = t >= t_step + 0.6 * (t[-1] - t_step)
    err = abs(np.mean(x[tail]) - x1) * TICK
    v = np.diff(x[tail]) / np.diff(t[tail]) * TICK if tail.sum() > 3 else np.zeros(1)
    return t90, over, err, float(np.std(v))


# --------------------------------------------------------------------------- regs
def cmd_regs(args):
    cfg, bus = open_bus(args)
    print(f"{'joint':8} id   P   D   I mode acc reg85 offset maxtorq  V    T")
    for j in cfg.joints:
        try:
            r = {n: bus.read(j.id, n) for n in ("P_COEFFICIENT", "D_COEFFICIENT", "I_COEFFICIENT",
                                                 "OPERATING_MODE", "ACCELERATION", "HOMING_OFFSET",
                                                 "MAX_TORQUE_LIMIT", "PRESENT_VOLTAGE", "PRESENT_TEMPERATURE")}
            r85 = bus.read_raw(j.id, REG85, 1)[0]
            print(f"{j.name:8} {j.id:2} {r['P_COEFFICIENT']:3} {r['D_COEFFICIENT']:3} {r['I_COEFFICIENT']:3} "
                  f"{r['OPERATING_MODE']:4} {r['ACCELERATION']:3} {r85:5} {r['HOMING_OFFSET']:6} "
                  f"{r['MAX_TORQUE_LIMIT']:7} {r['PRESENT_VOLTAGE'] / 10:4.1f} {r['PRESENT_TEMPERATURE']:3}")
        except Exception as e:  # noqa: BLE001
            print(f"{j.name:8} {j.id:2} read failed: {e}")


def cmd_set_gains(args):
    cfg, bus = open_bus(args)
    bus.sync_write("TORQUE_ENABLE", {j.id: 0 for j in cfg.joints})
    for j in cfg.joints:
        bus.write_eeprom(j.id, {"P_COEFFICIENT": args.p, "D_COEFFICIENT": args.d})
        print(f"{j.name}: P {bus.read(j.id, 'P_COEFFICIENT')} D {bus.read(j.id, 'D_COEFFICIENT')}")
    print("done - update eeprom.p_coefficient / d_coefficient in config/robot.yaml to match")


# --------------------------------------------------------------------------- step
def run_steps(bus, sid, q0, amp_t, args, label, extra):
    """Position mode: hold q0, then steps q0 -> q0+amp -> q0-amp -> q0, each held args.hold s."""
    rows = []
    targets = [q0 + amp_t, q0 - amp_t, q0]
    bus.write(sid, "GOAL_POSITION", q0)
    time.sleep(0.5)
    prev = q0
    for k, tgt in enumerate(targets):
        t, x, ld = [], [], []
        t0 = time.monotonic()
        bus.write(sid, "GOAL_POSITION", tgt)
        while (now := time.monotonic()) - t0 < args.hold:
            p, _, load = read_pos_vel_load(bus, sid)
            t.append(now - t0), x.append(p), ld.append(load)
        t90, over, err, rip = metrics(t, x, 0.0, prev, tgt)
        save_trace(label, args.joint, k, t, x, prev, tgt)
        hz = len(t) / args.hold
        row = dict(time=time.strftime("%H:%M:%S"), mode=label, joint=args.joint, step_deg=round(
            (tgt - prev) * TICK * 180 / math.pi, 1), t90_ms=round(t90 * 1000, 1), overshoot_pct=round(over, 1),
            steady_err_deg=round(math.degrees(err), 2), ripple_rad_s=round(rip, 3),
            load_std=round(float(np.std(ld[len(ld) // 2:])), 1), sample_hz=round(hz), **extra)
        print("   ", {k: row[k] for k in ("step_deg", "t90_ms", "overshoot_pct", "steady_err_deg",
                                          "ripple_rad_s", "load_std", "sample_hz")})
        log_row(row)
        rows.append(row)
        prev = tgt
    return rows


def cmd_step(args):
    cfg, bus = open_bus(args)
    j = cfg.joint(args.joint)
    sid = j.id
    orig = {n: bus.read(sid, n) for n in ("P_COEFFICIENT", "D_COEFFICIENT")}
    orig85 = bus.read_raw(sid, REG85, 1)[0]
    print(f"{j.name} (id {sid}): P {orig['P_COEFFICIENT']} D {orig['D_COEFFICIENT']} reg85 {orig85}, "
          f"{bus.read(sid, 'PRESENT_VOLTAGE') / 10:.1f} V")
    amp_t = int(round(math.radians(args.amp) / TICK))
    grid = [tuple(int(v) for v in s.split(":")) for s in args.grid.split(",")]
    try:
        bus.write(sid, "TORQUE_ENABLE", 0)
        q0 = read_pos(bus, sid)
        bus.write(sid, "ACCELERATION", 0)
        bus.write(sid, "GOAL_VELOCITY", 0)
        bus.write(sid, "GOAL_POSITION", q0)
        for p, d in grid:
            for acc85 in ([None] if args.maxacc is None else [orig85, args.maxacc]):
                bus.write(sid, "TORQUE_ENABLE", 0)
                bus.write_eeprom(sid, {"P_COEFFICIENT": p, "D_COEFFICIENT": d})
                if acc85 is not None:
                    with bus.eeprom_unlocked(sid):
                        bus.write_raw(sid, REG85, bytes([acc85]))
                bus.write(sid, "GOAL_POSITION", q0)
                bus.write(sid, "TORQUE_ENABLE", 1)
                label = f"pos P{p} D{d}" + (f" r85={acc85}" if acc85 is not None else "")
                print(label)
                r85 = acc85 if acc85 is not None else orig85
                run_steps(bus, sid, q0, amp_t, args, label, dict(p=p, d=d, reg85=r85))
                temp = bus.read(sid, "PRESENT_TEMPERATURE")
                if temp > 60:
                    print(f"servo at {temp} degC - stopping")
                    break
    finally:
        try:
            bus.write(sid, "TORQUE_ENABLE", 0)
            bus.write_eeprom(sid, orig)
            with bus.eeprom_unlocked(sid):
                bus.write_raw(sid, REG85, bytes([orig85]))
            print(f"restored P {orig['P_COEFFICIENT']} D {orig['D_COEFFICIENT']} reg85 {orig85}, torque off")
        except Exception as e:  # noqa: BLE001
            print(f"!!! restore failed: {e} - check with `gain_test.py regs`")


# --------------------------------------------------------------------------- pwm
class Unwrap:
    """Raw ticks 0..4095 -> continuous (PWM mode does not apply the homing offset, a joint can
    sit right at the 0/4095 seam)."""

    def __init__(self, bus, sid):
        self.bus, self.sid = bus, sid
        self.last = read_pos(bus, sid) % 4096
        self.turns = 0

    def __call__(self) -> int:
        raw = read_pos(self.bus, self.sid) % 4096
        if raw - self.last > 2048:
            self.turns -= 1
        elif self.last - raw > 2048:
            self.turns += 1
        self.last = raw
        return raw + 4096 * self.turns


def write_duty(bus, sid, duty: float):
    d = int(max(-1000, min(1000, round(duty))))
    bus.write_raw(sid, 44, (abs(d) | (0x400 if d < 0 else 0)).to_bytes(2, "little"))


def cmd_pwm(args):
    cfg, bus = open_bus(args)
    j = cfg.joint(args.joint)
    sid = j.id
    mode0 = bus.read(sid, "OPERATING_MODE")
    print(f"{j.name} (id {sid}): mode {mode0}, kp {args.kp} duty/rad, kd {args.kd} duty/(rad/s), "
          f"|duty| <= {args.duty_max}, {bus.read(sid, 'PRESENT_VOLTAGE') / 10:.1f} V")
    max_dev = int(round(math.radians(args.max_dev) / TICK))
    try:
        bus.write(sid, "TORQUE_ENABLE", 0)
        bus.write_eeprom(sid, {"OPERATING_MODE": 2})
        write_duty(bus, sid, 0)
        bus.write(sid, "TORQUE_ENABLE", 1)
        pos = Unwrap(bus, sid)
        start = pos()

        # direction: short pulse, which way do the ticks go?
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.12:
            write_duty(bus, sid, args.probe)
        write_duty(bus, sid, 0)
        time.sleep(0.3)
        moved = pos() - start
        if abs(moved) < 3:
            raise RuntimeError(f"probe duty {args.probe} moved only {moved} ticks - raise --probe")
        sgn = 1 if moved > 0 else -1
        print(f"probe: +{args.probe} duty -> {moved:+d} ticks, duty sign {sgn:+d}")
        q0 = pos()
        amp_t = int(round(math.radians(args.amp) / TICK))

        def hold_and_log(tgt, prev, label_extra, k=0):
            t, x, duties = [], [], []
            tl = time.monotonic()
            last_p, last_t = pos(), tl
            v_f = 0.0
            while (now := time.monotonic()) - tl < args.hold:
                p = pos()
                if abs(p - start) > max_dev:
                    raise RuntimeError(f"joint {abs(p - start) * TICK * 57.3:.0f} deg from start - abort")
                dt = max(now - last_t, 1e-4)
                v = (p - last_p) * TICK / dt
                v_f = 0.7 * v_f + 0.3 * v  # light filter on the differentiated encoder
                duty = args.kp * (tgt - p) * TICK - args.kd * v_f
                duty = max(-args.duty_max, min(args.duty_max, duty))
                write_duty(bus, sid, sgn * duty)
                if args.rate:
                    while time.monotonic() - now < 1.0 / args.rate:
                        pass
                last_p, last_t = p, now
                t.append(now - tl), x.append(p), duties.append(duty)
            t90, over, err, rip = metrics(t, x, 0.0, prev, tgt)
            save_trace(f"pwm kp{args.kp:g} kd{args.kd:g}", args.joint, k, t, x, prev, tgt,
                       {"duty": [round(v, 1) for v in duties]})
            row = dict(time=time.strftime("%H:%M:%S"), mode=f"pwm kp{args.kp} kd{args.kd}", joint=args.joint,
                       step_deg=round((tgt - prev) * TICK * 180 / math.pi, 1), t90_ms=round(t90 * 1000, 1),
                       overshoot_pct=round(over, 1), steady_err_deg=round(math.degrees(err), 2),
                       ripple_rad_s=round(rip, 3), load_std=round(float(np.std(duties[len(duties) // 2:])), 1),
                       sample_hz=round(len(t) / args.hold), p="", d="", reg85="", **label_extra)
            print("   ", {k: row[k] for k in ("step_deg", "t90_ms", "overshoot_pct", "steady_err_deg",
                                              "ripple_rad_s", "load_std", "sample_hz")})
            log_row(row)

        prev = q0
        for k, tgt in enumerate((q0 + amp_t, q0 - amp_t, q0)):
            hold_and_log(tgt, prev, {}, k)
            prev = tgt
    finally:
        try:
            write_duty(bus, sid, 0)
            bus.write(sid, "TORQUE_ENABLE", 0)
            bus.write_eeprom(sid, {"OPERATING_MODE": mode0})
            print(f"duty 0, torque off, mode back to {bus.read(sid, 'OPERATING_MODE')}")
        except Exception as e:  # noqa: BLE001
            print(f"!!! restore failed: {e} - power-cycle and check with `gain_test.py regs`")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--port")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("regs")
    sg = sub.add_parser("set-gains")
    sg.add_argument("p", type=int)
    sg.add_argument("d", type=int)
    for name in ("step", "pwm"):
        s = sub.add_parser(name)
        s.add_argument("joint")
        s.add_argument("--amp", type=float, default=20.0, help="step size in deg")
        s.add_argument("--hold", type=float, default=1.0, help="s per step")
        if name == "step":
            s.add_argument("--grid", default="32:32,32:16,32:0,24:32,24:16,24:0,16:32,16:0")
            s.add_argument("--maxacc", type=int, help="also test register 85 at this value (vs. its current one)")
        else:
            s.add_argument("--kp", type=float, default=8000.0)
            s.add_argument("--kd", type=float, default=150.0)
            s.add_argument("--duty-max", type=float, default=800.0)
            s.add_argument("--probe", type=float, default=200.0, help="duty of the direction probe")
            s.add_argument("--max-dev", type=float, default=45.0, help="deg from start -> abort")
            s.add_argument("--rate", type=float, default=0.0, help="Hz cap of the PD loop (0 = as fast as possible)")
    args = ap.parse_args()
    {"regs": cmd_regs, "set-gains": cmd_set_gains, "step": cmd_step, "pwm": cmd_pwm}[args.cmd](args)


if __name__ == "__main__":
    main()
