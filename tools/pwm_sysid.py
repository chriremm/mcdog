#!/usr/bin/env python3
"""Actuator identification in PWM mode (controller v3) from tools/gain_sweep.py recordings.

    python3 tools/pwm_sysid.py fit logs/tuning/hw_2026-11-07/pwm_v3/sweep3.npz \
        logs/tuning/hw_2026-11-07/pwm_v3/sweep4.npz -o sysid/pwm_v3_2026-11-07.yaml

For every joint and gain set the sweep (chirp) and the steps become one mcdog.sysid Recording
(command = the target the servo bridge used, i.e. the 50 Hz policy-rate command held); the
simulation's actuator model (mcdog.sysid.ServoModel = Isaac Lab delayed_dc_motor) is fitted with
kp and kd fixed to the gains that were set - in v3 the joint torque IS that PD (back-EMF cancelled) -
and inertia, Coulomb friction, viscous damping and delay free. A second fit also frees kp and kd:
how well does "the set gains" describe the joint. Each fit is checked on the other gain sets.

The robot was held in the air: gravity on the leg gives every joint a constant torque, removed as
the mean target-position offset of each recording (the model has no gravity).
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from actuator_test import JOINTS, load  # noqa: E402

from mcdog.sysid.analysis import fit_model  # noqa: E402
from mcdog.sysid.model import ServoModel  # noqa: E402
from mcdog.sysid.recording import Recording  # noqa: E402

FREE_FIXED_GAINS = ("inertia", "friction", "viscous", "delay")
FREE_ALL = ("kp", "kd", "inertia", "friction", "viscous", "delay")
INIT = dict(inertia=0.03, friction=0.1, viscous=0.05, delay=0.012, stall=2.94 * 0.9, v_max=4.4)


def recordings(paths: list[str]) -> dict[tuple[str, float, float], Recording]:
    """{(joint, kp, kd): Recording of sweep + steps} from gain_sweep.py files."""
    out = {}
    for path in paths:
        d = np.load(path, allow_pickle=True)
        t, qt, q, qd, duty, _ = load(path)
        t = t + np.median(d["act"][:, 0] - d["act"][:, 1])
        ev = [(float(e[0]), str(e[1])) for e in d["events"]]
        for i, (te, what) in enumerate(ev):
            if not what.startswith("sweep"):
                continue
            kp, kd = float(what.split()[2]), float(what.split()[4])
            # sweep and the steps right after it (until the next event after "steps")
            j_end = next((k for k in range(i + 1, len(ev)) if not ev[k][1].startswith(("sweep", "steps"))), None)
            if j_end is None or not any(ev[k][1].startswith("steps") for k in range(i + 1, j_end)):
                continue
            if any(ev[k][1].startswith("aborted") for k in range(i, min(j_end + 1, len(ev)))):
                continue   # an oscillating set says nothing about the model
            m = (t > te + 0.2) & (t < ev[j_end][0] - 0.05)
            for j, name in enumerate(JOINTS):
                qc = qt[m, j] - np.mean(qt[m, j] - q[m, j])     # gravity offset removed
                rec = Recording(t[m] - t[m][0], qc, q[m, j], qd[m, j], duty[m, j] * 2.94,
                                np.full(m.sum(), 12.0), np.zeros(m.sum()),
                                meta={"joint": name, "signal": "pwm_v3 sweep+steps", "kp": kp, "kd": kd})
                out[(name, kp, kd)] = rec
    return out


def _fit(args):
    key, rec, free = args
    _, kp, kd = key
    init = ServoModel(kp=kp, kd=kd, **INIT)
    model, rep = fit_model([rec], init=init, free=free, iters=300, max_rate=200.0)
    return key, free, model.as_dict(), rep["rms_after_deg"]


def rms_deg(model: ServoModel, rec: Recording, kp: float | None = None, kd: float | None = None) -> float:
    m = ServoModel(**model.as_dict())
    if kp is not None:
        m.kp, m.kd = kp, kd
    t = np.arange(rec.t[0], rec.t[-1], 1 / 200.0)
    qc, q = np.interp(t, rec.t, rec.q_cmd), np.interp(t, rec.t, rec.q)
    qs, _, _ = m.simulate(t, qc, q0=q[0])
    return float(np.degrees(np.sqrt(np.mean((qs - q) ** 2))))


def fit(paths: list[str], out: str) -> dict:
    recs = recordings(paths)
    jobs = [(k, r, free) for k, r in recs.items() for free in (FREE_FIXED_GAINS, FREE_ALL)]
    print(f"{len(recs)} recordings, {len(jobs)} fits", flush=True)
    res = {}
    with ProcessPoolExecutor() as ex:
        for key, free, md, rms in ex.map(_fit, jobs):
            res[(key, free)] = (md, rms)
    sets = sorted({(k[1], k[2]) for k in recs})
    report = {"sets": [list(s) for s in sets], "joints": {}, "types": {}}
    for name in JOINTS:
        jr = {}
        for kp, kd in sets:
            if (name, kp, kd) not in recs:
                continue
            md, rms = res[((name, kp, kd), FREE_FIXED_GAINS)]
            mda, rmsa = res[((name, kp, kd), FREE_ALL)]
            m = ServoModel.from_dict(md)
            # cross-check: this joint's model, with the gains of the OTHER sets, on their data
            cross = {f"{k2}/{d2}": round(rms_deg(m, recs[(name, k2, d2)], k2, d2), 2)
                     for k2, d2 in sets if (k2, d2) != (kp, kd) and (name, k2, d2) in recs}
            jr[f"{kp}/{kd}"] = {"fixed_gains": {k: round(md[k], 4) for k in FREE_FIXED_GAINS},
                                "rms_deg": round(rms, 2), "cross_rms_deg": cross,
                                "free_gains": {k: round(mda[k], 4) for k in FREE_ALL}, "free_rms_deg": round(rmsa, 2)}
        report["joints"][name] = jr
    for typ in ("HAA", "HFE", "KFE"):
        vals = {k: [] for k in FREE_FIXED_GAINS}
        rms = []
        for name in JOINTS:
            if name.endswith(typ):
                for v in report["joints"][name].values():
                    for k in FREE_FIXED_GAINS:
                        vals[k].append(v["fixed_gains"][k])
                    rms.append(v["rms_deg"])
        report["types"][typ] = {**{k: round(float(np.median(v)), 4) for k, v in vals.items()},
                                **{f"{k}_range": [round(float(np.min(v)), 4), round(float(np.max(v)), 4)]
                                   for k, v in vals.items()},
                                "rms_deg_median": round(float(np.median(rms)), 2)}
    allv = {k: [v["fixed_gains"][k] for jr in report["joints"].values() for v in jr.values()]
            for k in FREE_FIXED_GAINS}
    report["all"] = {k: round(float(np.median(v)), 4) for k, v in allv.items()}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    import yaml
    Path(out).write_text(yaml.safe_dump(report, sort_keys=False, width=110))
    print(json.dumps({"types": report["types"], "all": report["all"]}, indent=1))
    return report


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("npz", nargs="+")
    f.add_argument("-o", "--out", required=True)
    args = ap.parse_args(argv)
    fit(args.npz, args.out)


if __name__ == "__main__":
    main()
