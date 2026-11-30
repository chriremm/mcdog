#!/usr/bin/env python3
"""Analyse straight walking: gait (policy) or calibration? (docs/gait-symmetry.md)

    python3 tools/gait_symmetry.py robot logs/gait_symmetry/<label>.npz          # a robot recording
    python3 tools/gait_symmetry.py sim logs/gait_symmetry/sim_v7.8.npz           # clean sim robot
    python3 tools/gait_symmetry.py sens logs/gait_symmetry/sim_v7.8.npz          # which error drifts how
    python3 tools/gait_symmetry.py compare <robot.npz> [...] <sim.npz>           # robot vs sim scatter
    python3 tools/gait_symmetry.py stand <robot.npz> [--sim <sim.npz>]           # static calibration check

``--json out.json`` also writes everything as JSON. Numbers: deg, mm, N*m; yaw > 0 = to the left.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

from mcdog import gait_symmetry as gs  # noqa: E402

LEG_KEYS = [("steps", "{:5d}"), ("period_s", "{:5.2f}"), ("duty", "{:5.2f}"), ("phase", "{:5.2f}"),
            ("stroke_mm", "{:6.1f}"), ("td_x_mm", "{:6.1f}"), ("lo_x_mm", "{:6.1f}"), ("y_mm", "{:6.1f}"),
            ("swing_h_mm", "{:5.1f}"), ("stance_z_rel_mm", "{:5.1f}")]


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def robot_data(path, cfg=None) -> gs.GaitData:
    rec = load(path)
    stall, vmax = 2.94, 4.4
    try:
        from mcdog.config import load_config

        raw = load_config(cfg).raw
        stall, vmax = float(raw["servo"]["stall_torque"]), float(raw["servo"]["max_velocity"])
    except Exception:  # noqa: BLE001  (analysis on a machine without the config: datasheet values)
        pass
    return gs.from_robot(rec, stall_torque=stall, max_velocity=vmax, label=Path(path).stem)


def fmt(v, f="{:6.2f}"):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "   -  "
    return f.format(v)


def print_metrics(m: dict, title: str = ""):
    b = m["body"]
    print(f"\n== {title} {m['segment']}  t {m['t'][0]:.1f}-{m['t'][1]:.1f} s  (contact: {b['contact']})")
    src = "truth" if b["pos_is_truth"] else "leg odometry / cmd"
    print(f"   distance {b['distance_m']:.2f} m ({src}; by command {b['distance_cmd_m']:.2f} m), "
          f"speed {b['speed_mps']:.3f} m/s, stride {fmt(m['period_s'], '{:.2f}')} s")
    print(f"   YAW {b['yaw_deg']:+.1f} deg = {b['yaw_rate_dps']:+.2f} deg/s = {fmt(b['yaw_per_m'], '{:+.1f}')} deg/m"
          f"   lateral {fmt(b['lateral_m'], '{:+.3f}')} m = {fmt(b['lateral_per_m'], '{:+.3f}')} m/m"
          f"   roll {b['roll_deg']:+.2f} pitch {b['pitch_deg']:+.2f} deg")
    heads = " ".join(f"{k.replace('_mm', '').replace('_s', ''):>6}" for k, _ in LEG_KEYS)
    print(f"   leg  {heads}   load HFE/KFE")
    for leg in gs.LEGS:
        L = m["legs"][leg]
        ld = L.get("load_stance_Nm") or {}
        lds = f"{ld['HFE']:+.2f}/{ld['KFE']:+.2f}" if ld else ""
        vals = " ".join(f"{fmt(L[k], f):>6}" if k != "steps" else f"{L[k]:6d}" for k, f in LEG_KEYS)
        print(f"   {leg}   {vals}   {lds}")
    has_load = "load_mean_Nm" in m["joints"]["LF_HAA"]
    print("   joint     mean   target  range  err_mean err_rms" + ("   load" if has_load else ""))
    for name in gs.JOINTS:
        j = m["joints"][name]
        extra = f" {j['load_mean_Nm']:+6.2f}" if "load_mean_Nm" in j else ""
        print(f"   {name:7} {j['mean_deg']:+7.2f} {j['target_deg']:+7.2f} {j['range_deg']:6.1f} "
              f"{j['err_mean_deg']:+7.2f} {j['err_rms_deg']:7.2f}{extra}")


def print_asym(a: dict, other: dict | None = None, title=("", "")):
    cols = f"{title[0]:>9} {title[1]:>9}" if other else ""
    print(f"   asymmetry (left - mirrored right, front - hind){'':10}{cols}")
    for k, v in a.items():
        if other is not None:
            w = other.get(k, float("nan"))
            print(f"     {k:28} {fmt(v, '{:+9.2f}')} {fmt(w, '{:+9.2f}')}   diff {fmt(v - w, '{:+8.2f}')}")
        else:
            print(f"     {k:28} {fmt(v, '{:+8.2f}')}")


def cmd_segments(d: gs.GaitData, args) -> list:
    segs = gs.segments(d, settle=args.settle, min_len=args.min_len)
    if not segs:
        print("no stretch of constant walking command found "
              f"(>= {args.min_len} s after {args.settle} s settling)", file=sys.stderr)
    return segs


def run_single(d: gs.GaitData, args, title):
    out = []
    for s in cmd_segments(d, args):
        m = gs.gait_metrics(d, s, args.contact)
        print_metrics(m, title)
        a = gs.asymmetry(m)
        print_asym(a)
        out.append({"metrics": m, "asymmetry": a})
    return out


def match(seg_cmd, sim_metrics: list[dict]):
    """Sim segment with the nearest command (same direction)."""
    best, err = None, 1e9
    for m in sim_metrics:
        c = np.asarray(m["cmd"])
        e = float(np.linalg.norm(c - seg_cmd))
        if np.sign(c[0]) == np.sign(seg_cmd[0]) and e < err:
            best, err = m, e
    return best, err


Z_KEYS = ["stroke_mm LF-RF", "stroke_mm LH-RH", "duty LF-RF", "duty LH-RH", "swing_h_mm LF-RF", "swing_h_mm LH-RH",
          "width_mm LF+RF", "width_mm LH+RH", "phase LF-RF", "phase LH-RH"] + \
    [f"q_deg {a}_{k}-{b}_{k}m" for a, b in gs.PAIRS for k in gs.KINDS]


def compare_dist(m: dict, a: dict, ref: list[dict]) -> dict:
    """Robot segment vs the scatter of the sim robots: mean, std, z = (robot - mean) / std."""
    print(f"   vs sim ({len(ref)} robots, kinematic contact):      robot    sim mean +- std      z")
    out = {}
    rows = [("yaw deg/m (per cmd m)", m["body"]["yaw_per_m_cmd"], [x["body"]["yaw_per_m_cmd"] for x in ref]),
            ("roll deg", m["body"]["roll_deg"], [x["body"]["roll_deg"] for x in ref]),
            ("pitch deg", m["body"]["pitch_deg"], [x["body"]["pitch_deg"] for x in ref]),
            ("stride s", m["period_s"], [x["period_s"] for x in ref])]
    rows += [(k, a[k], [gs.asymmetry(x)[k] for x in ref]) for k in Z_KEYS]
    for name, v, sv in rows:
        sv = np.array(sv, float)
        mu, sd = float(np.nanmean(sv)), float(np.nanstd(sv))
        z = (v - mu) / sd if sd > 1e-9 and math.isfinite(v) else float("nan")
        flag = "  <==" if math.isfinite(z) and abs(z) > 3 else ""
        print(f"     {name:30} {fmt(v, '{:+8.2f}')}   {mu:+8.2f} +- {sd:6.2f}   {fmt(z, '{:+6.1f}')}{flag}")
        out[name] = {"robot": v, "sim_mean": mu, "sim_std": sd, "z": z}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["robot", "sim", "sens", "compare", "stand"])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--robot-index", type=int, default=0, help="sim: which robot of the npz (0 = clean)")
    ap.add_argument("--sim", help="stand: sim npz for the reference (its first standing phase)")
    ap.add_argument("--settle", type=float, default=1.5, help="s cut off after every command change")
    ap.add_argument("--min-len", type=float, default=3.0, help="s, shortest stretch analysed")
    ap.add_argument("--contact", default="auto", choices=["auto", "kinematic", "force"])
    ap.add_argument("--config", default=None, help="config/robot.yaml (stall torque for the load)")
    ap.add_argument("--json", help="also write the results here")
    ap.add_argument("-v", "--verbose", action="store_true", help="compare: also print the clean sim robot")
    args = ap.parse_args()
    result = {}

    if args.what == "robot":
        d = robot_data(args.files[0], args.config)
        result = run_single(d, args, f"ROBOT {d.label}")
    elif args.what == "sim":
        rec = load(args.files[0])
        d = gs.from_sim(rec, args.robot_index)
        result = run_single(d, args, f"SIM {d.label}")
    elif args.what == "sens":
        rec = load(args.files[0])
        sens = gs.sensitivity(rec)
        result = sens
        print("\nper unit of error (cal: per deg of joint calibration error, gyro: per deg/s, roll/pitch: per deg)")
        print("clean robot: " + ", ".join(f"{s}: yaw {c['yaw_per_m']:+.2f} deg/m, lateral {c['lateral_per_m']:+.3f} m/m"
                                          for s, c in zip(sens["segments"], sens["clean"])))
        hdr = "".join(f"  {s:>22}" for s in sens["segments"])
        print(f"{'error':16}{hdr}\n{'':16}" + "".join(f"  {'yaw deg/m':>11}{'lat mm/m':>11}" for _ in sens["segments"]))
        for lab, rows in sens["per_unit"].items():
            cells = "".join(f"  {fmt(r['yaw_per_m'], '{:+11.2f}')}{fmt(1e3 * r['lateral_per_m'], '{:+11.1f}')}"
                            for r in rows)
            print(f"{lab:16}{cells}")
    elif args.what == "compare":
        if len(args.files) < 2:
            raise SystemExit("compare: <robot.npz> [<robot.npz> ...] <sim.npz>")
        rec = load(args.files[-1])
        sim = gs.from_sim(rec, args.robot_index)
        sim_segs = gs.segments(sim, settle=args.settle, min_len=args.min_len)
        sim_m = [gs.gait_metrics(sim, s, "kinematic") for s in sim_segs]
        # every robot of the sim run: the scatter of the gait (noise:N run) as the reference
        dist = []
        for r in range(len(rec["labels"])):
            dr = gs.from_sim(rec, r)
            dist.append([gs.gait_metrics(dr, s, "kinematic") if s.i1 <= len(dr.t) else None for s in sim_segs])
        result, pooled = [], {}
        for path in args.files[:-1]:
            d = robot_data(path, args.config)
            for s in cmd_segments(d, args):
                m = gs.gait_metrics(d, s, "kinematic")
                sm, err = match(s.cmd, sim_m)
                print_metrics(m, f"ROBOT {d.label}")
                if sm is None:
                    print("   (no sim segment with a command in the same direction)")
                    continue
                k = sim_m.index(sm)
                if args.verbose:
                    print_metrics(sm, f"SIM {sim.label} (kinematic contact, command off by {err:.3f})")
                a, sa = gs.asymmetry(m), gs.asymmetry(sm)
                ref = [x for x in (row[k] for row in dist) if x is not None]
                z = compare_dist(m, a, ref)
                pooled.setdefault(sm["segment"], []).append((d.label, m, a, ref))
                result.append({"robot": m, "sim": sm, "asym_robot": a, "asym_sim": sa, "z": z})
        if len(args.files) > 2 and pooled:
            print("\n== all robot runs together (mean of the runs vs the sim scatter)")
            for seg, runs in pooled.items():
                ref = runs[0][3]
                for key in ("yaw_per_m_cmd",):
                    v = np.array([r[1]["body"][key] for r in runs])
                    sv = np.array([x["body"][key] for x in ref])
                    sem = sv.std() / math.sqrt(len(v))
                    print(f"   {seg}: yaw robot {v.mean():+.1f} deg/m ({len(v)} runs: "
                          + ", ".join(f"{x:+.1f}" for x in v) + f")  sim {sv.mean():+.1f} +- {sv.std():.1f}"
                          f"  -> {(v.mean() - sv.mean()) / max(sem, 1e-6):+.1f} standard errors")
    elif args.what == "stand":
        d = robot_data(args.files[0], args.config)
        w = gs.stand_window(d)
        if w is None:
            raise SystemExit("no standing stretch (>= 3 s without command) in the recording")
        st = gs.stand_check(d, *w)
        ref = None
        if args.sim:
            sd = gs.from_sim(load(args.sim), args.robot_index)
            sw = gs.stand_window(sd, min_len=0.5, settle=1.0)
            ref = gs.stand_check(sd, *sw) if sw else None
        result = {"robot": st, "sim": ref}
        print_stand(st, ref)
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1, default=float))
        print(f"\nwrote {args.json}")


def print_stand(st: dict, ref: dict | None):
    r = (lambda k: f"   (sim {ref[k]:+.2f})") if ref else (lambda k: "")
    print(f"\n== standing {st['duration_s']:.0f} s")
    if "gyro_bias_dps" in st:
        print(f"   gyro bias {np.round(st['gyro_bias_dps'], 3).tolist()} deg/s (x, y, z)")
    print(f"   body tilt IMU:        roll {st['imu_roll_deg']:+.2f}  pitch {st['imu_pitch_deg']:+.2f} deg"
          + (f"   (sim {ref['imu_roll_deg']:+.2f} / {ref['imu_pitch_deg']:+.2f})" if ref else ""))
    print(f"   body tilt kinematics: roll {st['kin_roll_deg']:+.2f}  pitch {st['kin_pitch_deg']:+.2f} deg"
          + (f"   (sim {ref['kin_roll_deg']:+.2f} / {ref['kin_pitch_deg']:+.2f})" if ref else ""))
    print(f"   IMU - kinematics:     roll {st['imu_minus_kin_roll_deg']:+.2f}  "
          f"pitch {st['imu_minus_kin_pitch_deg']:+.2f} deg"
          "   (IMU mounting or calibration; 0 = consistent)")
    print(f"   twist (LF+RH vs RF+LH diagonal) {st['twist_mm']:+.1f} mm{r('twist_mm')}"
          "   (only leg calibration / length)")
    print("   foot height in the gravity frame (mm, vs mean): "
          + "  ".join(f"{k} {v:+.1f}" for k, v in st["foot_z_gravity_mm"].items()))
    print(f"   base height {st['base_height_mm']:.0f} mm" + (f" (sim {ref['base_height_mm']:.0f})" if ref else ""))
    if "load_KFE_Nm" in st:
        print("   load KFE N*m: " + "  ".join(f"{k} {v:+.2f}" for k, v in st["load_KFE_Nm"].items())
              + f"   diagonal LF+RH - RF+LH {st['load_diag_LF+RH_minus_RF+LH_pct']:+.0f} %,"
              f" left - right {st['load_left_minus_right_pct']:+.0f} %")
        print("   load HFE N*m: " + "  ".join(f"{k} {v:+.2f}" for k, v in st["load_HFE_Nm"].items()))
    print("   joint     q       target   err" + ("    load" if "load_Nm" in st["joints"]["LF_HAA"] else ""))
    for name, j in st["joints"].items():
        extra = f" {j['load_Nm']:+6.2f}" if "load_Nm" in j else ""
        print(f"   {name:7} {j['q_deg']:+7.2f} {j['target_deg']:+7.2f} {j['err_deg']:+6.2f}{extra}")


if __name__ == "__main__":
    main()
