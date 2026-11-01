"""``mcdog-sysid``: identify the STS3215 actuator model for the simulation.

Robot on its stand, the tested leg hanging free. Typical session::

    mcdog-sysid suite LF_KFE --q0 -60            # step, staircase, chirps, multisine, PRBS -> sysid/LF_KFE/
    mcdog-sysid frf  sysid/LF_KFE/cv_chirp.csv   # Bode table, bandwidth, delay
    mcdog-sysid fit  sysid/LF_KFE/*.csv -o sysid/LF_KFE/model.yaml
    mcdog-sysid compare sysid/LF_KFE/prbs.csv --model sysid/LF_KFE/model.yaml --plot prbs.png

Single recordings::

    mcdog-sysid record LF_KFE --signal chirp --amplitude 10 --f0 0.2 --f1 12 --duration 20

All commands accept ``--virtual`` (simulated servos). Angles on the command line
are in degrees, files are in SI units. Details: docs/sim2real.md
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import yaml

from ..config import load_config
from .analysis import fit_model, frequency_response, step_metrics
from .model import ServoModel
from .recording import Recording, record
from .signals import SIGNALS

# signal -> default parameters of the standard suite (amplitudes in deg, velocities in deg/s)
SUITE = {
    "step": dict(amplitude=15.0, duration=2.0),
    "staircase": dict(amplitude=20.0, duration=8.0),
    "cv_chirp": dict(velocity=120.0, amplitude=20.0, f0=0.3, f1=15.0, duration=20.0),
    "multisine": dict(amplitude=12.0, f0=0.3, f1=12.0, duration=15.0),
    "prbs": dict(amplitude=8.0, duration=10.0),
}
ANGLE_KEYS = ("amplitude", "velocity")


def _robot(args):
    from ..servo.cli import _open  # same config / port / virtual handling as mcdog-servo
    from ..servo.robot import Robot

    cfg, bus = _open(args)
    if not cfg.is_calibrated and not args.virtual and not args.force:
        sys.exit("robot is not calibrated - run `mcdog-servo calibrate` first (or --force)")
    return Robot(cfg, bus)


def _signal_params(d: dict) -> dict:
    return {k: (math.radians(v) if k in ANGLE_KEYS and v is not None else v) for k, v in d.items() if v is not None}


def _summary(rec: Recording) -> str:
    err = np.degrees(rec.q - rec.q_cmd)
    return (f"{len(rec.t)} samples at {rec.rate:.0f} Hz, |err| max {np.abs(err).max():.1f} deg, "
            f"rms {np.sqrt(np.mean(err**2)):.2f} deg, |tau| max {np.abs(rec.tau).max():.2f} Nm, "
            f"T max {rec.temperature_filtered.max():.0f} C"
            + (f"  STOPPED: {rec.meta['stopped']}" if rec.meta.get("stopped") else ""))


# ----------------------------------------------------------------------------- commands
def cmd_record(args):
    robot = _robot(args)
    params = _signal_params({"amplitude": args.amplitude, "velocity": args.velocity, "f0": args.f0,
                             "f1": args.f1, "n": args.n, "dt_switch": args.dt_switch, "seed": args.seed})
    if args.signal != "cv_chirp":
        params.pop("velocity", None)
    rec = record(robot, args.joint, args.signal, args.duration, args.rate,
                 q0=None if args.q0 is None else math.radians(args.q0), torque_limit=args.torque_limit, **params)
    out = Path(args.out or f"sysid/{args.joint}/{args.signal}.csv")
    rec.save(out)
    print(f"{out}: {_summary(rec)}")


def cmd_suite(args):
    robot = _robot(args)
    out_dir = Path(args.out or f"sysid/{args.joint}")
    q0 = None if args.q0 is None else math.radians(args.q0)
    for name in args.signals or SUITE:
        p = dict(SUITE[name])
        duration = p.pop("duration") * args.time_scale
        rec = record(robot, args.joint, name, duration, args.rate, q0=q0, torque_limit=args.torque_limit,
                     **_signal_params(p))
        path = rec.save(out_dir / f"{name}.csv")
        print(f"{path}: {_summary(rec)}")
        if name == "step":
            try:
                metrics = step_metrics(rec)
            except ValueError as e:  # e.g. --time-scale so small that the step never happened
                print(f"   no step metrics: {e}")
                continue
            print("   " + ", ".join(f"{k} {v*1e3:.0f} ms" if k.startswith(("dead", "t")) else f"{k} {v:.2f}"
                                    for k, v in metrics.items()))


def cmd_frf(args):
    rec = Recording.load(args.csv)
    f_max = args.f_max or (rec.meta.get("params") or {}).get("f1")  # default: top of the sweep
    fr = frequency_response(rec, f_min=args.f_min, f_max=f_max, n_points=args.points)
    print(f"{'f [Hz]':>8} {'gain [dB]':>10} {'phase [deg]':>12} {'coherence':>10}")
    for f, g, p, c in zip(fr.freq, fr.gain_db, fr.phase, fr.coherence):
        print(f"{f:8.2f} {g:10.2f} {p:12.1f} {c:10.2f}")
    bw = fr.bandwidth()
    print(f"-3 dB bandwidth: {bw:.2f} Hz" if bw else "-3 dB bandwidth: above the measured range")
    print(f"delay from phase slope: {fr.delay_estimate(f_max=bw)*1e3:.1f} ms")
    if args.plot:
        _plot_bode(fr, args.plot)


def cmd_step(args):
    m = step_metrics(Recording.load(args.csv))
    for k, v in m.items():
        print(f"{k:10s} {v*1e3:8.1f} ms" if k in ("dead_time", "t63", "t90") else f"{k:10s} {v:8.3f}")


def _base_model(cfg_path, calibration) -> ServoModel:
    cfg = load_config(cfg_path, calibration)
    a, s = cfg.raw["actuator"], cfg.servo
    return ServoModel(kp=a["stiffness"], kd=a["damping"], inertia=max(a["armature"], 1e-4) + 0.001,
                      friction=max(a["friction"], 1e-3), delay=max(a.get("latency", 0.01), 1e-3),
                      stall=s["stall_torque"], v_max=s["max_velocity"])


def cmd_fit(args):
    recs = [Recording.load(p) for p in args.csv]
    init = ServoModel.from_dict(yaml.safe_load(Path(args.init).read_text())["model"]) if args.init \
        else _base_model(args.config, args.calibration)
    free = tuple(args.free.split(",")) if args.free else ("kp", "kd", "inertia", "friction", "delay")
    model, rep = fit_model(recs, init, free=free, iters=args.iters, max_rate=args.fit_rate)
    print(f"fit on {len(recs)} recording(s): rms {rep['rms_before_deg']:.2f} -> {rep['rms_after_deg']:.2f} deg")
    for k, v in model.as_dict().items():
        print(f"  {k:9s} {v:.5g}{'   (fitted)' if k in free else ''}")
    joint = recs[0].meta.get("joint", "?")
    result = {"joint": joint, "recordings": [str(p) for p in args.csv], "model": model.as_dict(), "fit": rep}
    out = Path(args.out or f"sysid/{joint}/model.yaml")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(result, sort_keys=False))
    print(f"wrote {out}")
    print("\nconfig/robot.yaml -> actuator (armature = inertia minus the link inertia about the axis):")
    print(yaml.safe_dump({"actuator": {"stiffness": round(model.kp, 3), "damping": round(model.kd, 4),
                                       "armature": round(model.inertia, 5), "friction": round(model.friction, 4),
                                       "latency": round(model.delay, 4)}}, sort_keys=False))


def cmd_compare(args):
    rec = Recording.load(args.csv)
    model = ServoModel.from_dict(yaml.safe_load(Path(args.model).read_text())["model"]) if args.model \
        else _base_model(args.config, args.calibration)
    qs, _, taus = model.simulate(rec.t, rec.q_cmd, q0=rec.q[0])
    err = np.degrees(qs - rec.q)
    print(f"model vs measurement: rms {np.sqrt(np.mean(err**2)):.2f} deg, max {np.abs(err).max():.2f} deg")
    if args.plot:
        _plot_compare(rec, qs, taus, args.plot)


# ----------------------------------------------------------------------------- plots (optional)
def _plt():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        sys.exit("plots need matplotlib: pip install matplotlib")


def _plot_bode(fr, path):
    plt = _plt()
    fig, ax = plt.subplots(2, 1, sharex=True, figsize=(7, 6))
    ax[0].semilogx(fr.freq, fr.gain_db, "o-")
    ax[0].axhline(-3, ls="--", c="gray")
    ax[0].set_ylabel("gain [dB]")
    ax[1].semilogx(fr.freq, fr.phase, "o-")
    ax[1].set_ylabel("phase [deg]")
    ax[1].set_xlabel("frequency [Hz]")
    for a in ax:
        a.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"wrote {path}")


def _plot_compare(rec, qs, taus, path):
    plt = _plt()
    fig, ax = plt.subplots(2, 1, sharex=True, figsize=(9, 6))
    ax[0].plot(rec.t, np.degrees(rec.q_cmd), label="command", lw=1)
    ax[0].plot(rec.t, np.degrees(rec.q), label="measured", lw=1)
    ax[0].plot(rec.t, np.degrees(qs), label="model", lw=1, ls="--")
    ax[0].set_ylabel("q [deg]")
    ax[0].legend()
    ax[1].plot(rec.t, rec.tau, label="measured (Present_Load)", lw=1)
    ax[1].plot(rec.t, taus, label="model", lw=1, ls="--")
    ax[1].set_ylabel("tau [Nm]")
    ax[1].set_xlabel("t [s]")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"wrote {path}")


# ----------------------------------------------------------------------------- parser
def build_parser():
    p = argparse.ArgumentParser(prog="mcdog-sysid", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config")
    p.add_argument("--calibration")
    p.add_argument("--port")
    p.add_argument("--baud", type=int)
    p.add_argument("--virtual", action="store_true")
    p.add_argument("--virtual-legs", metavar="LEGS", help="with --virtual: only these legs, e.g. LF")
    p.add_argument("--force", action="store_true", help="allow uncalibrated robot")
    sub = p.add_subparsers(dest="cmd", required=True)

    def hw(sp):
        sp.add_argument("joint")
        sp.add_argument("--q0", type=float, help="operating point in deg (default: current position)")
        sp.add_argument("--rate", type=float, default=200.0, help="Hz")
        sp.add_argument("--torque-limit", type=float, default=1.0)
        sp.add_argument("-o", "--out")

    sp = sub.add_parser("record", help="play one excitation signal and record")
    hw(sp)
    sp.add_argument("--signal", choices=sorted(SIGNALS), default="chirp")
    sp.add_argument("--amplitude", type=float, default=10.0, help="deg")
    sp.add_argument("--velocity", type=float, default=120.0, help="deg/s peak (cv_chirp)")
    sp.add_argument("--f0", type=float, default=0.2, help="Hz")
    sp.add_argument("--f1", type=float, default=10.0, help="Hz")
    sp.add_argument("--n", type=int, default=20, help="number of sines (multisine)")
    sp.add_argument("--dt-switch", type=float, default=0.05, help="s (prbs)")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--duration", type=float, default=15.0, help="s")
    sp.set_defaults(fn=cmd_record)

    sp = sub.add_parser("suite", help="record the standard set: " + ", ".join(SUITE))
    hw(sp)
    sp.add_argument("--signals", nargs="*", choices=list(SUITE))
    sp.add_argument("--time-scale", type=float, default=1.0, help="scale all durations")
    sp.set_defaults(fn=cmd_suite)

    sp = sub.add_parser("frf", help="frequency response (Bode) from a chirp / multisine / prbs recording")
    sp.add_argument("csv")
    sp.add_argument("--f-min", type=float, default=0.2)
    sp.add_argument("--f-max", type=float)
    sp.add_argument("--points", type=int, default=25)
    sp.add_argument("--plot", help="write a Bode plot (png, needs matplotlib)")
    sp.set_defaults(fn=cmd_frf)

    sp = sub.add_parser("step", help="dead time, rise time, overshoot of a step recording")
    sp.add_argument("csv")
    sp.set_defaults(fn=cmd_step)

    sp = sub.add_parser("fit", help="fit the servo model (Isaac DCMotor + PD + delay) to recordings")
    sp.add_argument("csv", nargs="+")
    sp.add_argument("--free", help="comma list of fitted parameters (default kp,kd,inertia,friction,delay)")
    sp.add_argument("--init", help="model.yaml to start from")
    sp.add_argument("--iters", type=int, default=400)
    sp.add_argument("--fit-rate", type=float, default=250.0, help="Hz, faster recordings are resampled to this")
    sp.add_argument("-o", "--out")
    sp.set_defaults(fn=cmd_fit)

    sp = sub.add_parser("compare", help="simulate a model on a recording and report the error")
    sp.add_argument("csv")
    sp.add_argument("--model", help="model.yaml from `fit` (default: config/robot.yaml actuator)")
    sp.add_argument("--plot")
    sp.set_defaults(fn=cmd_compare)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        args.fn(args)
    except KeyboardInterrupt:
        from ..servo.cli import torque_off_all

        torque_off_all()
        sys.exit("\ninterrupted - torque OFF")


if __name__ == "__main__":
    main()
