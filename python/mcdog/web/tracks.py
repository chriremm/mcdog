"""Tracks: everything the robot walks, as a file per walk (Go tab goals, free drive, joystick, gamepad).

A track starts when the robot is in Walk and the odometry is fresh, and ends ``gap`` s after it left
Walk. Every ``period`` s it takes a sample of the odometry pose and the velocity command, with the
wall-clock time, so a video of the same run can be played in sync (static/track.html).

Files in ``<log_dir>/tracks/``:

    <id>.csv    written while it walks (a crash keeps what was walked so far)
                t,time,x,y,yaw_deg,vx,vy,wz_deg,goal
                t: s since the start of the track; time: unix time (s, UTC); x, y in m in the odometry
                frame; yaw_deg unwrapped (a 360 turn ends at 360); vx, vy (m/s), wz_deg (deg/s): command;
                goal: the goal step running then (empty: free drive / joystick)
    <id>.json   when it ends: {"id", "start" (ISO), "start_unix", "duration", "distance", "policy",
                "events": [{"t", "text"}], "samples": {"t": [...], "x": [...], ...}} - the same columns
"""
from __future__ import annotations

import csv
import json
import math
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

COLUMNS = ("t", "time", "x", "y", "yaw_deg", "vx", "vy", "wz_deg", "goal")
ID_RE = re.compile(r"^t\d{8}-\d{6}(-\d+)?$")


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class TrackRecorder:
    def __init__(self, log_dir: str | Path, period: float = 0.05, gap: float = 1.5, keep: int = 500):
        self.dir = Path(log_dir).expanduser() / "tracks"
        self.period = period
        self.gap = gap
        self.keep = keep
        self.lock = threading.Lock()
        self.cur: dict | None = None
        self._csv = None
        self._writer = None
        self._t_last = -math.inf
        self._left_walk: float | None = None
        self._meta: dict[str, dict] = {}   # summaries of the finished tracks, by id

    # ------------------------------------------------------------ recording
    def sample(self, odo: dict | None, mode: str | None, command=None, goal: str = "", policy: str | None = None,
               now: float | None = None) -> None:
        """Called often (the goal loop, 20 Hz); keeps one sample per ``period``."""
        now = time.time() if now is None else now
        walking = mode == "walk" and odo is not None
        with self.lock:
            if not walking:
                if self.cur is not None:
                    if self._left_walk is None:
                        self._left_walk = now
                    elif now - self._left_walk > self.gap:
                        self._finish()
                return
            self._left_walk = None
            if self.cur is None:
                self._begin(now, policy)
            if now - self._t_last < self.period * 0.9:
                return
            self._t_last = now
            c = self.cur
            yaw = float(odo.get("yaw", 0.0))
            c["yaw"] = yaw if c["yaw_prev"] is None else c["yaw"] + wrap(yaw - c["yaw_prev"])
            c["yaw_prev"] = yaw
            cmd = list(command or (0.0, 0.0, 0.0)) + [0.0, 0.0, 0.0]
            x, y = float(odo.get("x", 0.0)), float(odo.get("y", 0.0))
            if c["last_xy"] is not None:
                c["distance"] += math.hypot(x - c["last_xy"][0], y - c["last_xy"][1])
            c["last_xy"] = (x, y)
            row = {"t": round(now - c["start_unix"], 3), "time": round(now, 3), "x": round(x, 4), "y": round(y, 4),
                   "yaw_deg": round(math.degrees(c["yaw"]), 2), "vx": round(float(cmd[0]), 3),
                   "vy": round(float(cmd[1]), 3), "wz_deg": round(math.degrees(float(cmd[2])), 1), "goal": goal or ""}
            for k in COLUMNS:
                c["samples"][k].append(row[k])
            if c["goal_prev"] != row["goal"]:
                if row["goal"]:
                    c["events"].append({"t": row["t"], "text": row["goal"]})
                c["goal_prev"] = row["goal"]
            if self._writer is not None:
                self._writer.writerow(row)
                self._csv.flush()

    def note(self, text: str, now: float | None = None) -> None:
        """An event on the running track (goal start / end ...)."""
        now = time.time() if now is None else now
        with self.lock:
            if self.cur is not None:
                self.cur["events"].append({"t": round(now - self.cur["start_unix"], 3), "text": str(text)})

    def close(self) -> None:
        with self.lock:
            if self.cur is not None:
                self._finish()

    def _begin(self, now: float, policy: str | None) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tid = datetime.fromtimestamp(now).strftime("t%Y%m%d-%H%M%S")
        n = 1
        while (self.dir / f"{tid}.csv").exists():
            n += 1
            tid = datetime.fromtimestamp(now).strftime("t%Y%m%d-%H%M%S") + f"-{n}"
        self.cur = {"id": tid, "start_unix": now,
                    "start": datetime.fromtimestamp(now, timezone.utc).astimezone().isoformat(timespec="milliseconds"),
                    "policy": policy, "events": [], "samples": {k: [] for k in COLUMNS},
                    "yaw": 0.0, "yaw_prev": None, "last_xy": None, "distance": 0.0, "goal_prev": ""}
        self._t_last = -math.inf
        self._csv = open(self.dir / f"{tid}.csv", "w", newline="")
        self._writer = csv.DictWriter(self._csv, fieldnames=COLUMNS)
        self._writer.writeheader()

    def _finish(self) -> None:
        c, self.cur = self.cur, None
        if self._csv is not None:
            self._csv.close()
        self._csv = self._writer = None
        self._left_walk = None
        if c is None:
            return
        if len(c["samples"]["t"]) < 2:      # walked for a moment only: not worth a file
            (self.dir / f"{c['id']}.csv").unlink(missing_ok=True)
            return
        (self.dir / f"{c['id']}.json").write_text(json.dumps(self._doc(c), separators=(",", ":")))
        self._prune()

    @staticmethod
    def _doc(c: dict) -> dict:
        s = c["samples"]
        return {"id": c["id"], "start": c["start"], "start_unix": c["start_unix"],
                "duration": s["t"][-1] if s["t"] else 0.0, "distance": round(c["distance"], 3),
                "policy": c["policy"], "columns": list(COLUMNS), "events": c["events"], "samples": s,
                "units": {"t": "s", "time": "unix s", "x": "m", "y": "m", "yaw_deg": "deg", "vx": "m/s",
                          "vy": "m/s", "wz_deg": "deg/s"}}

    def _prune(self) -> None:
        files = sorted(self.dir.glob("t*.json"))
        for f in files[:-self.keep] if len(files) > self.keep else []:
            f.unlink(missing_ok=True)
            f.with_suffix(".csv").unlink(missing_ok=True)

    # ------------------------------------------------------------ reading
    def list(self, n: int = 30) -> list[dict]:
        out = []
        with self.lock:
            cur = self.cur and {"id": self.cur["id"], "start": self.cur["start"], "recording": True,
                                "duration": self.cur["samples"]["t"][-1] if self.cur["samples"]["t"] else 0.0,
                                "distance": round(self.cur["distance"], 3), "goals": len(self.cur["events"])}
        if cur:
            out.append(cur)
        if self.dir.is_dir():
            for f in sorted(self.dir.glob("t*.json"), reverse=True)[:n]:
                m = self._meta.get(f.stem)
                if m is None:
                    try:
                        d = json.loads(f.read_text())
                    except (OSError, json.JSONDecodeError):
                        continue
                    m = self._meta[f.stem] = {"id": d["id"], "start": d["start"], "duration": d["duration"],
                                              "distance": d["distance"], "goals": len(d.get("events") or []),
                                              "recording": False}
                out.append(m)
        return out

    def get(self, tid: str) -> dict | None:
        """The track as JSON (also the one being recorded); None if there is none."""
        if not ID_RE.match(tid or ""):
            return None
        with self.lock:
            if self.cur is not None and self.cur["id"] == tid:
                return json.loads(json.dumps(self._doc(self.cur)))
        f = self.dir / f"{tid}.json"
        try:
            return json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            return None

    def csv_path(self, tid: str) -> Path | None:
        if not ID_RE.match(tid or ""):
            return None
        p = self.dir / f"{tid}.csv"
        return p if p.is_file() else None
