#!/usr/bin/env python3
"""Plot the step responses saved by tools/gain_test.py (run on the laptop after copying
tools/gain_test_traces/ from the Pi).

    python tools/plot_gain_test.py tools/gain_test_traces            # all settings, one figure per joint
    python tools/plot_gain_test.py tools/gain_test_traces --showcase "pos P32 D32::factory position mode" \
        "pwm kp8000 kd150::PWM mode, PD on the Pi"      (label::legend text)

Default: per joint a figure with one panel per step (+amp, -2 amp, back), every setting as a
line, normalised to the step (1.0 = target), with the 90 % line. --showcase: one clean figure
(first step, the given settings only, large fonts, light and dark PNG) for the project website.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = ["#2a6fdb", "#e8590c", "#2f9e44", "#ae3ec9", "#d6336c", "#1098ad", "#f59f00", "#5c7cfa", "#868e96"]


def load(folder: Path):
    runs = defaultdict(lambda: defaultdict(dict))  # joint -> label -> step -> trace (latest wins)
    for f in sorted(folder.glob("*.json")):
        if f.name.startswith("jitter_"):
            continue
        d = json.loads(f.read_text())
        amp = abs(d["step_deg"]) / (2 if d["step"] == 1 else 1)  # steps: +amp, -2 amp, +amp
        runs[d["joint"]][f"{d['label']} {amp:.0f}deg"][d["step"]] = d
    return runs


def norm(d):
    return [1000 * t for t in d["t"]], [q / d["step_deg"] for q in d["q_deg"]]


def plot_all(runs, out: Path):
    for joint, labels in runs.items():
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
        for c, (label, steps) in enumerate(sorted(labels.items())):
            for k, ax in enumerate(axes):
                if k in steps:
                    t, y = norm(steps[k])
                    ax.plot(t, y, color=PALETTE[c % len(PALETTE)], lw=1.4, label=label if k == 0 else None)
        for k, ax in enumerate(axes):
            ax.axhline(1.0, color="k", lw=0.8)
            ax.axhline(0.9, color="k", lw=0.6, ls=":")
            ax.set_xlabel("time after the step [ms]")
            ax.set_title(["+step", "-2 step", "back to start"][k])
            ax.grid(alpha=0.3)
            ax.set_xlim(0, 600)
        axes[0].set_ylabel("position / step size")
        axes[0].legend(fontsize=8)
        fig.suptitle(f"{joint}: step responses (leg in the air)")
        fig.tight_layout()
        p = out / f"step_{joint}.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        print(p)


def plot_showcase(runs, labels, out: Path):
    for theme, fg, bg in (("light", "#1f2328", "#ffffff"), ("dark", "#e6edf3", "#0d1117")):
        for joint, have in runs.items():
            pairs = [(lab.split("::")[0], lab.split("::")[-1]) for lab in labels]
            sel = [(lab, name) for lab, name in pairs if lab in have and 0 in have[lab]]
            if not sel:
                continue
            fig, ax = plt.subplots(figsize=(9, 5.2), facecolor=bg)
            ax.set_facecolor(bg)
            for c, (lab, name) in enumerate(sel):
                t, y = norm(have[lab][0])
                ax.plot(t, y, color=PALETTE[c], lw=2.6, label=name)
            ax.axhline(1.0, color=fg, lw=1, alpha=0.6)
            ax.axhline(0.9, color=fg, lw=0.8, ls=":", alpha=0.6)
            ax.text(5, 0.92, "90 %", color=fg, fontsize=11, alpha=0.8)
            ax.set_xlim(0, 500)
            ax.set_xlabel("time after the command [ms]", color=fg, fontsize=13)
            ax.set_ylabel("joint angle / commanded step", color=fg, fontsize=13)
            ax.set_title(f"How fast a Feetech STS3215 joint follows a {abs(have[sel[0][0]][0]['step_deg']):.0f}° step",
                         color=fg, fontsize=15, pad=12)
            ax.tick_params(colors=fg, labelsize=11)
            for s in ax.spines.values():
                s.set_color(fg)
                s.set_alpha(0.4)
            ax.grid(alpha=0.15, color=fg)
            leg = ax.legend(fontsize=12, frameon=False)
            for txt in leg.get_texts():
                txt.set_color(fg)
            fig.tight_layout()
            p = out / f"showcase_{joint}_{theme}.png"
            fig.savefig(p, dpi=160, facecolor=bg)
            plt.close(fig)
            print(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path, help="default: the trace folder")
    ap.add_argument("--showcase", nargs="+", metavar="LABEL")
    args = ap.parse_args()
    runs = load(args.folder)
    out = args.out or args.folder
    out.mkdir(parents=True, exist_ok=True)
    if args.showcase:
        plot_showcase(runs, args.showcase, out)
    else:
        plot_all(runs, out)


if __name__ == "__main__":
    main()
