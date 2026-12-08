#!/usr/bin/env python3
"""How well the joints follow the policy, from a recording of normal walking (REC in the web app's
header, or tests -> record; tools/actuator_test.py record writes the .npz).

    python3 tools/walk_analysis.py ~/act_tests/web_2026-11-28_10-12-00.npz            # table + HTML report
    python3 tools/walk_analysis.py rec.npz --html out.html --json out.json --max-duty 0.9

Three steps between the policy and the leg, each measured per joint:
  policy -> target    joint_commands (50 Hz, the policy's targets) vs the servo bridge's filtered
                      target q_target (the target filter smooths and extrapolates)
  target -> actual    q_target vs the measured angle q (the PWM controller and the servo)
  policy -> actual    joint_commands vs q: what the policy asked for and what the leg did
For each: RMS and p95 of the error (deg) and the delay (ms) that fits best (shift of the reference
that minimises the RMS, 0-250 ms). Further: share of cycles with |duty| at the limit (saturated:
the controller cannot give more), stuck share while the target moves (stick-slip), current.

Phases (from the mode events and the velocity command): stand (mode stand), walk_still (walk, zero
command), walk (walk, moving forward/sideways), turn (walk, mostly turning). Everything else is left out.

Works with older recordings (no cmd_vel / imu: no walk/turn split, no IMU numbers) and with the
<x>.parts/ folder a killed recorder leaves (merged first).
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from actuator_test import JOINTS, merge  # noqa: E402

HZ = 200.0  # common time grid
MAX_LAG = 0.25  # s, delay search range
PHASES = ("stand", "walk_still", "walk", "turn")
STEPS = (
    ("policy_target", "policy → target"),
    ("target_actual", "target → actual"),
    ("policy_actual", "policy → actual"),
)


# ------------------------------------------------------------------------------ loading
def load(path: str | Path) -> dict:
    path = Path(path).expanduser()
    if path.is_dir():
        path = merge(path)
    elif not path.exists() and path.with_suffix(".parts").is_dir():
        path = merge(path.with_suffix(".parts"))
    d = np.load(path, allow_pickle=True)
    a = d["act"]
    if len(a) < 100:
        sys.exit(f"{path}: only {len(a)} control cycles")
    # the actuator stamp is monotonic: put it on the wall clock of the other streams with the
    # smallest receive delay (5th percentile, robust against a late batch)
    off = np.percentile(a[:, 0] - a[:, 1], 5)
    t = a[:, 1] + off
    blk = a[:, 3 : 3 + 5 * 12].reshape(len(a), 12, 5)
    r = {
        "path": path,
        "t": t,
        "voltage": a[:, 2],
        "qt": blk[:, :, 0],
        "q": blk[:, :, 1],
        "qd": blk[:, :, 2],
        "duty": blk[:, :, 3],
        "cur": blk[:, :, 4],
    }
    cmd = d["cmd"] if "cmd" in d.files else np.zeros((0, 13))
    if len(cmd):
        r["cmd_t"], r["cmd"] = cmd[:, 0], cmd[:, 1:]
        if not ("cmd_names" in d.files and len(d["cmd_names"])):
            fix_cmd_order(r)
    for k in ("cmd_vel", "imu"):
        if k in d.files and len(d[k]):
            r[k] = d[k]
    r["events"] = [(float(e[0]), str(e[1])) for e in d["events"]] if "events" in d.files else []
    return r


def mode_at(events, t: np.ndarray) -> np.ndarray:
    """Mode per sample from the events (the texts without a space are modes)."""
    ev = [(ts, txt) for ts, txt in events if " " not in txt]
    out = np.full(len(t), "", dtype=object)
    if not ev:
        return out
    ts = np.array([e[0] for e in ev])
    idx = np.searchsorted(ts, t, side="right") - 1
    names = np.array([e[1] for e in ev], dtype=object)
    out[idx >= 0] = names[idx[idx >= 0]]
    return out


def hold(t_src: np.ndarray, v: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Zero-order hold (a command stays until the next one)."""
    i = np.clip(np.searchsorted(t_src, t, side="right") - 1, 0, len(t_src) - 1)
    return v[i]


def resample(r: dict) -> dict:
    """Everything on one grid at HZ, over the control cycles' time span."""
    t = np.arange(r["t"][0], r["t"][-1], 1.0 / HZ)
    g = {"t": t, "rel": t - t[0], "t0": float(t[0])}
    for k in ("qt", "q", "qd", "duty", "cur"):
        g[k] = np.stack([np.interp(t, r["t"], r[k][:, j]) for j in range(12)], axis=1)
    g["voltage"] = np.interp(t, r["t"], r["voltage"])
    if "cmd" in r:
        g["cmd"] = np.stack([np.interp(t, r["cmd_t"], r["cmd"][:, j]) for j in range(12)], axis=1)
        # no policy command for a while (idle, sit): no policy numbers there
        gap = np.diff(np.r_[r["cmd_t"], np.inf])
        g["cmd_ok"] = hold(r["cmd_t"], gap, t) < 0.2
    if "cmd_vel" in r:
        cv = r["cmd_vel"]
        g["vel"] = hold(cv[:, 0], cv[:, 1:4], t)
        g["vel"][t < cv[0, 0]] = 0.0
    if "imu" in r:
        im = r["imu"]
        qx, qy, qz, qw = (np.interp(t, im[:, 0], im[:, k]) for k in (1, 2, 3, 4))
        g["roll"] = np.degrees(np.arctan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy)))
        g["pitch"] = np.degrees(np.arcsin(np.clip(2 * (qw * qy - qz * qx), -1, 1)))
        g["gyro"] = np.stack([np.interp(t, im[:, 0], im[:, k]) for k in (5, 6, 7)], axis=1)
    mode = mode_at(r["events"], t)
    phase = np.full(len(t), "", dtype=object)
    phase[mode == "stand"] = "stand"
    walk = mode == "walk"
    if "vel" in g:
        v = g["vel"]
        lin, wz = np.hypot(v[:, 0], v[:, 1]), np.abs(v[:, 2])
        still = (lin < 0.02) & (wz < 0.05)
        phase[walk & still] = "walk_still"
        phase[walk & ~still & (wz * 0.15 > lin)] = "turn"  # 0.15 m: turning dominates
        phase[walk & ~still & (wz * 0.15 <= lin)] = "walk"
    else:
        phase[walk] = "walk"
    g["mode"], g["phase"] = mode, phase
    return g


# older recordings stored joint_commands in the order of the message: config order (stand, sit) or
# the policy's order, grouped by type (walk). Per message, whichever fits the servo target better.
POLICY_ORDER = [JOINTS.index(f"{leg}_{typ}") for typ in ("HAA", "HFE", "KFE") for leg in ("LF", "LH", "RF", "RH")]


def fix_cmd_order(r: dict) -> None:
    inv = np.argsort(POLICY_ORDER)  # column i of the message is joint POLICY_ORDER[i]
    c = r["cmd"]
    qt = np.stack([np.interp(r["cmd_t"], r["t"], r["qt"][:, j]) for j in range(12)], axis=1)
    swap = np.abs(c[:, inv] - qt).mean(axis=1) < np.abs(c - qt).mean(axis=1)
    c[swap] = c[swap][:, inv]
    r["cmd_order_guessed"] = True


# ------------------------------------------------------------------------------ metrics
def lag_fit(ref: np.ndarray, out: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """Delay (s) of out behind ref that minimises the RMS (offset removed), and that RMS (rad)."""
    best = (0.0, np.inf)
    for k in range(int(MAX_LAG * HZ) + 1):
        m = mask[k:]
        if m.sum() < HZ:
            break
        e = out[k:][m] - ref[: len(ref) - k][m]
        rms = float(np.std(e))  # without the offset: a steady error (gravity, calibration) says nothing about time
        if rms < best[1]:
            best = (k / HZ, rms)
    return best


def step_metrics(ref, out, mask) -> dict:
    e = np.degrees(out[mask] - ref[mask])
    # a delay only where the reference moves (standing still: any shift fits)
    moves = np.degrees(ref[mask].std()) > 1.0
    lag, rms_lag = lag_fit(ref, out, mask) if moves else (None, np.std(out[mask] - ref[mask]))
    return {
        "rms_deg": round(float(np.sqrt(np.mean(e * e))), 2),
        "p95_deg": round(float(np.percentile(np.abs(e), 95)), 2),
        "max_deg": round(float(np.abs(e).max()), 1),
        "mean_deg": round(float(e.mean()), 2),
        "lag_ms": None if lag is None else round(lag * 1e3),
        "rms_shifted_deg": round(float(np.degrees(rms_lag)), 2),
    }


def analyse(g: dict, max_duty: float) -> dict:
    res = {"duration_s": round(float(g["rel"][-1]), 1), "phases": {}}
    vt = np.gradient(g["qt"], 1.0 / HZ, axis=0)
    for ph in PHASES:
        m = g["phase"] == ph
        if m.sum() < 2 * HZ:
            continue
        p = {"seconds": round(float(m.sum() / HZ), 1), "joints": {}}
        if "roll" in g:
            p["imu"] = {
                "roll_p95_deg": round(float(np.percentile(np.abs(g["roll"][m] - np.median(g["roll"][m])), 95)), 2),
                "pitch_p95_deg": round(float(np.percentile(np.abs(g["pitch"][m] - np.median(g["pitch"][m])), 95)), 2),
                "gyro_rms_dps": [round(float(np.degrees(np.sqrt(np.mean(g["gyro"][m, i] ** 2)))), 1) for i in range(3)],
            }
        p["voltage_mean"] = round(float(g["voltage"][m].mean()), 2)
        for j, name in enumerate(JOINTS):
            jm = {}
            on = m
            mc = on & g["cmd_ok"] if "cmd" in g else None
            if mc is not None and mc.sum() > HZ:
                jm["policy_target"] = step_metrics(g["cmd"][:, j], g["qt"][:, j], mc)
                jm["policy_actual"] = step_metrics(g["cmd"][:, j], g["q"][:, j], mc)
            jm["target_actual"] = step_metrics(g["qt"][:, j], g["q"][:, j], on)
            d = np.abs(g["duty"][on, j])
            jm["duty_mean"] = round(float(d.mean()), 3)
            jm["duty_sat_pct"] = round(float(100 * (d >= 0.98 * max_duty).mean()), 1)
            moving = on & (np.abs(vt[:, j]) > 0.15)
            if moving.sum() > 30:
                jm["stuck_pct"] = round(float(100 * (moving & (np.abs(g["qd"][:, j]) < 1e-6)).sum() / moving.sum()), 1)
            c = g["cur"][on, j]
            if np.any(c > 0):
                jm["current_mean_a"], jm["current_p95_a"] = (
                    round(float(c.mean()), 3),
                    round(float(np.percentile(c, 95)), 3),
                )
            jm["range_deg"] = round(float(np.degrees(np.ptp(g["qt"][on, j]))), 1)
            p["joints"][name] = jm
        res["phases"][ph] = p
    return res


# ------------------------------------------------------------------------------ output
def table(res: dict) -> str:
    lines = [f"duration {res['duration_s']} s"]
    for ph, p in res["phases"].items():
        lines.append(
            f"\n== {ph} ({p['seconds']} s, {p['voltage_mean']} V)"
            + (f"  roll p95 {p['imu']['roll_p95_deg']}°  pitch p95 {p['imu']['pitch_p95_deg']}°" if "imu" in p else "")
        )
        has_pol = any("policy_actual" in v for v in p["joints"].values())
        head = f"{'joint':8s} {'tgt→act rms/p95/lag':>21s}"
        if has_pol:
            head += f" {'pol→tgt rms/lag':>16s} {'pol→act rms/p95/lag':>21s}"
        head += f" {'duty':>5s} {'sat%':>5s} {'stuck%':>6s}"
        lines.append(head)
        for name, v in p["joints"].items():
            ta = v["target_actual"]
            row = f"{name:8s} {ta['rms_deg']:6.2f}° {ta['p95_deg']:6.2f}° {ms(ta['lag_ms'])}"
            if has_pol:
                pt, pa = v.get("policy_target"), v.get("policy_actual")
                row += f" {pt['rms_deg']:7.2f}° {ms(pt['lag_ms'])}" if pt else " " * 17
                row += f" {pa['rms_deg']:6.2f}° {pa['p95_deg']:6.2f}° {ms(pa['lag_ms'])}" if pa else " " * 22
            row += f" {v['duty_mean']:5.2f} {v['duty_sat_pct']:5.1f} " + (
                f"{v['stuck_pct']:6.1f}" if "stuck_pct" in v else f"{'-':>6s}"
            )
            lines.append(row)
    return "\n".join(lines)


def ms(v) -> str:
    return f"{'-':>6s}" if v is None else f"{v:4d}ms"


def svg_lines(x, ys, colors, w=560, h=120, labels=None, ylab="") -> str:
    """A small line plot as SVG (no plotting library on the Pi or in the venv)."""
    x = np.asarray(x)
    if len(x) < 2:
        return ""
    step = max(1, len(x) // 1200)
    x = x[::step]
    ys = [np.asarray(y)[::step] for y in ys]
    lo = min(float(np.nanmin(y)) for y in ys)
    hi = max(float(np.nanmax(y)) for y in ys)
    if hi - lo < 1e-9:
        hi, lo = hi + 1, lo - 1
    pad = 0.05 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    L, B = 42, 18

    def px(v):
        return L + (v - x[0]) / (x[-1] - x[0]) * (w - L - 6)

    def py(v):
        return 4 + (hi - v) / (hi - lo) * (h - B - 4)

    out = [
        f'<svg viewBox="0 0 {w} {h}" class="plot">',
        f'<line x1="{L}" y1="{h - B}" x2="{w - 6}" y2="{h - B}" class="ax"/>',
        f'<text x="{L - 4}" y="{py(hi - pad) + 4:.0f}" class="tk" text-anchor="end">{hi - pad:.3g}</text>',
        f'<text x="{L - 4}" y="{py(lo + pad) + 4:.0f}" class="tk" text-anchor="end">{lo + pad:.3g}</text>',
        f'<text x="{L}" y="{h - 4}" class="tk">{x[0]:.1f} s</text>',
        f'<text x="{w - 6}" y="{h - 4}" class="tk" text-anchor="end">{x[-1]:.1f} s</text>',
        f'<text x="{L + 4}" y="14" class="tk">{html.escape(ylab)}</text>',
    ]
    if lo < 0 < hi:
        out.append(f'<line x1="{L}" y1="{py(0):.1f}" x2="{w - 6}" y2="{py(0):.1f}" class="zero"/>')
    for y, c in zip(ys, colors):
        pts = " ".join(f"{px(a):.1f},{py(b):.1f}" for a, b in zip(x, y) if np.isfinite(b))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="1.2"/>')
    if labels:
        xx = w - 6
        for lab, c in reversed(list(zip(labels, colors))):
            xx -= 8 + 7 * len(lab)
            out.append(f'<text x="{xx}" y="14" class="tk" fill="{c}">{html.escape(lab)}</text>')
    out.append("</svg>")
    return "".join(out)


def bars(res: dict, step: str, key: str, unit: str) -> str:
    """One row of bars per joint, one bar per phase."""
    cols = {"stand": "#8e8e93", "walk_still": "#64a8ff", "walk": "#4ccf7e", "turn": "#f0b429"}
    vals = {
        ph: [p["joints"][j].get(step, {}).get(key) if step else p["joints"][j].get(key) for j in JOINTS]
        for ph, p in res["phases"].items()
    }
    mx = max([v for vs in vals.values() for v in vs if v is not None] + [1e-9])
    rows = []
    for i, j in enumerate(JOINTS):
        cells = "".join(
            f'<div class="bar" style="width:{100 * (vals[ph][i] or 0) / mx:.1f}%;background:{cols[ph]}" '
            f'title="{ph}: {vals[ph][i]} {unit}"><span>{"" if vals[ph][i] is None else vals[ph][i]}</span></div>'
            for ph in vals
        )
        rows.append(f'<div class="brow"><b>{j}</b><div class="bcell">{cells}</div></div>')
    legend = " ".join(f'<span style="color:{cols[ph]}">■ {ph}</span>' for ph in vals)
    return f'<div class="bars"><p class="legend">{legend}</p>{"".join(rows)}</div>'


def report(g: dict, res: dict, r: dict, max_duty: float) -> str:
    rel = g["rel"]
    when = datetime.fromtimestamp(g["t0"]).strftime("%Y-%m-%d %H:%M:%S")
    ev = [f"<li>{ts - g['t0']:7.1f} s · {html.escape(txt)}</li>" for ts, txt in r["events"]]
    parts = [
        f"<h1>Walk analysis</h1><p class='sub'>{html.escape(r['path'].name)} · {when} · "
        f"{res['duration_s']} s · max duty {max_duty}</p>"
    ]
    # timeline
    tl = []
    if "vel" in g:
        tl.append(
            svg_lines(
                rel,
                [g["vel"][:, 0], g["vel"][:, 1], g["vel"][:, 2]],
                ["#4ccf7e", "#64a8ff", "#f0b429"],
                labels=["vx m/s", "vy m/s", "wz rad/s"],
                ylab="command",
            )
        )
    if "roll" in g:
        tl.append(
            svg_lines(rel, [g["roll"], g["pitch"]], ["#ff6b6b", "#64a8ff"], labels=["roll °", "pitch °"], ylab="IMU")
        )
    tl.append(svg_lines(rel, [g["voltage"]], ["#aaa"], ylab="supply V"))
    phase_strip = "".join(f'<span class="ph ph-{p or "none"}" style="flex:{n}"></span>' for p, n in runs(g["phase"]))
    parts.append(
        f"<h2>Timeline</h2><div class='strip'>{phase_strip}</div>"
        "<p class='legend'><span class='ph-stand'>■ stand</span> <span class='ph-walk_still'>■ walk_still</span> "
        "<span class='ph-walk'>■ walk</span> <span class='ph-turn'>■ turn</span> "
        "<span class='ph-none'>■ other</span></p>"
        + "".join(tl)
    )
    # summary bars
    step = "policy_actual" if "cmd" in g else "target_actual"
    parts.append(f"<h2>Following error ({dict(STEPS)[step]}), RMS °</h2>" + bars(res, step, "rms_deg", "°"))
    parts.append(f"<h2>Delay ({dict(STEPS)[step]}), ms</h2>" + bars(res, step, "lag_ms", "ms"))
    parts.append("<h2>Controller: target → actual, RMS °</h2>" + bars(res, "target_actual", "rms_deg", "°"))
    parts.append(
        f"<h2>Duty at the limit (|duty| ≥ {0.98 * max_duty:.2f}), % of the cycles</h2>"
        + bars(res, None, "duty_sat_pct", "%")
    )
    # a window of walking per joint
    for ph in ("walk", "turn", "walk_still"):
        # the longest run of it, 1 s in (the start of a walk is not the walk)
        best, start = (0, 0), 0
        for ph_, n in runs(g["phase"]):
            if ph_ == ph and n > best[1]:
                best = (start, n)
            start += n
        if best[1] > 3 * HZ:
            i0 = best[0] + int(min(HZ, best[1] - 2 * HZ))
            sl = slice(i0, min(best[0] + best[1], i0 + int(4 * HZ)))
            plots = []
            for j, name in enumerate(JOINTS):
                ys = [np.degrees(g["qt"][sl, j]), np.degrees(g["q"][sl, j])]
                cols, labs = ["#64a8ff", "#4ccf7e"], ["target", "actual"]
                if "cmd" in g:
                    ys.insert(0, np.where(g["cmd_ok"][sl], np.degrees(g["cmd"][sl, j]), np.nan))
                    cols.insert(0, "#f0b429")
                    labs.insert(0, "policy")
                plots.append(
                    f"<div><h3>{name}</h3>{svg_lines(rel[sl], ys, cols, w=420, h=110, labels=labs, ylab='°')}"
                    f"{svg_lines(rel[sl], [g['duty'][sl, j]], ['#ff6b6b'], w=420, h=60, ylab='duty')}</div>"
                )
            parts.append(f"<h2>4 s of {ph}: policy, target, actual</h2><div class='grid'>{''.join(plots)}</div>")
            break
    parts.append("<h2>Numbers</h2><pre>" + html.escape(table(res)) + "</pre>")
    parts.append(f"<h2>Events</h2><ol class='ev'>{''.join(ev[:400])}</ol>")
    css = """
:root{--bg:#fff;--fg:#1c1c1e;--muted:#6e6e73;--line:#ddd}
@media (prefers-color-scheme:dark){:root{--bg:#111;--fg:#eee;--muted:#999;--line:#333}}
body{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}
body{margin:0 auto;max-width:1100px;padding:16px;overflow-x:hidden}
h1{margin:.2em 0}
.sub,.legend{color:var(--muted)}
h2{margin-top:1.6em;font-size:16px}
h3{margin:.4em 0 0;font-size:13px}
.plot{width:100%;max-width:900px;display:block}
.plot .ax,.plot .zero{stroke:var(--line)}
.plot .tk{font-size:10px;fill:var(--muted)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:4px 16px}
.brow{display:flex;align-items:center;gap:8px;font-size:12px}
.brow b{width:64px;font-weight:600}
.bcell{flex:1;display:flex;flex-direction:column;gap:1px;padding:2px 44px 2px 0;border-left:1px solid var(--line)}
.bar{height:9px;min-width:1px;position:relative}
.bar span{position:absolute;left:100%;padding-left:4px;white-space:nowrap}
.bar span{font-size:9px;line-height:9px;color:var(--muted)}
.strip{display:flex;height:10px;max-width:900px;margin-left:42px;border-radius:3px;overflow:hidden}
.ph-stand{background:#8e8e93;color:#8e8e93}
.ph-walk_still{background:#64a8ff;color:#64a8ff}
.ph-walk{background:#4ccf7e;color:#4ccf7e}
.ph-turn{background:#f0b429;color:#f0b429}
.ph-none{background:var(--line);color:var(--muted)}
.legend span{background:none}
pre{overflow-x:auto;font-size:12px}
.ev{font:12px ui-monospace,monospace;color:var(--muted);columns:2}
"""
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>Walk analysis</title><style>{css}</style></head><body>{''.join(parts)}</body></html>"
    )


def runs(a):
    out, start = [], 0
    for i in range(1, len(a) + 1):
        if i == len(a) or a[i] != a[start]:
            out.append((a[start], i - start))
            start = i
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz", help="recording (.npz), or the .parts folder of one that did not end cleanly")
    ap.add_argument("--html", help="report (default: next to the recording, <name>.html)")
    ap.add_argument("--json", help="also write the numbers as JSON")
    ap.add_argument("--max-duty", type=float, default=0.9, help="control.pwm.max_duty during the recording")
    args = ap.parse_args(argv)
    r = load(args.npz)
    g = resample(r)
    res = analyse(g, args.max_duty)
    if not res["phases"]:
        print("no stand or walk in this recording (mode events missing?)")
    print(table(res))
    out = Path(args.html) if args.html else r["path"].with_suffix(".html")
    out.write_text(report(g, res, r, args.max_duty))
    print(f"\nreport: {out}")
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
