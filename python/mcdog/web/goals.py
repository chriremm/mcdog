"""Go tab of the web app: closed-loop moves on the odometry, their results and the calibration.

A goal is a list of steps (``mcdog.goto.Step``): {"move": [x, y]} in m in the robot frame,
{"turn": deg} (+ = left). From Stand the robot first switches to Walk; the steps run one after the
other, each one ends with ``settle`` s standing still, then its result (what the odometry says it
did) goes to the test log. With ``stand_after`` the robot stands when all steps are done.

Stops (zero velocity, robot keeps walking in place or stands): Stop goal, STOP / E-STOP, any
mode change, a joystick moved on any device, the device that started it goes quiet for
``owner_timeout`` s (locked phone, Wi-Fi gone), odometry missing or stale, no progress, timeout.

Free drive: {"t": "drive", "vx": m/s, "vy": m/s, "wz": deg/s, "start": bool} from the Go tab's
sliders, sent again and again while it drives; only a message with "start" starts it (the same stops as a goal; no message for ``owner_timeout`` s ->
stop). The command is kept inside the policy's trained command ranges (its deploy.yaml).

Tracks (tracks.py): everything walked, with the time, goes to <log_dir>/tracks/ as CSV and JSON.

Calibration: enter what you measured (tape measure, protractor) for a finished step; the
suggestion per factor is the median of ``factor_in_use * measured / estimated`` over the last
``suggest_runs`` measured steps of that axis with the current odometry source.
"""
from __future__ import annotations

import asyncio
import json
import math
import statistics
import time
from collections import deque

from mcdog.goto import GoalParams, GoalRunner, Step

from .backend import Backend
from .testing import TestBench, policy_info
from .tracks import TrackRecorder

DEFAULTS = {
    "rate": 20.0,             # Hz, velocity commands while a goal runs
    "owner_timeout": 1.0,     # s without a message from the device that started it -> stop
    "odom_timeout": 0.5,      # s, odometry older than this -> stop
    "walk_timeout": 4.0,      # s to get from Stand into Walk
    "stand_after": True,
    "suggest_runs": 5,
    "presets": {              # buttons in the Go tab
        "moves": [0.5, 1.0, 2.0],
        "turns": [90, 180, 360],
    },
    "params": {},             # mcdog.goto.GoalParams overrides (v_max, w_max, pos_tol, ...)
}
AXES = ("forward", "lateral", "yaw")
HISTORY = 50


def goals_config(wcfg: dict) -> dict:
    out = json.loads(json.dumps(DEFAULTS))
    for k, v in (wcfg.get("goals") or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


class GoalSession:
    def __init__(self, backend: Backend, bench: TestBench, wcfg: dict):
        self.backend = backend
        self.bench = bench
        self.g = goals_config(wcfg)
        self.ranges_cfg = wcfg["ranges"]
        self.runner = GoalRunner(GoalParams.from_dict(self.g["params"]), self.ranges_cfg)
        self.owner = None              # the WebSocket that started it (None: REST / script)
        self.owner_seen = 0.0
        self.stand_after = bool(self.g["stand_after"])
        self.goal_id = ""
        self._logged = 0               # results of the current run already logged
        self._calib_used: dict | None = None
        self._source = None
        self.history: deque[dict] = deque(maxlen=HISTORY)
        self.busy = False              # starting (waiting for Walk)
        self.free: dict | None = None  # free drive: {"cmd": [vx, vy, wz], "owner", "seen", "id"}
        self.tracks = TrackRecorder(bench.log_dir)
        self._policy_ranges: tuple[str | None, dict] = (None, {})
        self._load_history()

    # ------------------------------------------------------------ command ranges
    def ranges(self) -> dict:
        """web.ranges, narrowed to the policy's trained command_ranges (deploy.yaml) when known."""
        deploy = self.bench.context.get("policy") or self.backend.deploy()
        if deploy != self._policy_ranges[0]:
            cr = {}
            if deploy:
                from pathlib import Path
                cr = policy_info(Path(deploy)).get("command_ranges") or {}
            self._policy_ranges = (deploy, cr if isinstance(cr, dict) else {})
        cr = self._policy_ranges[1]
        out = {}
        for k, (lo, hi) in self.ranges_cfg.items():
            r = cr.get(k)
            if isinstance(r, (list, tuple)) and len(r) == 2:
                lo, hi = max(float(lo), float(r[0])), min(float(hi), float(r[1]))
            out[k] = [float(lo), float(hi)]
        return out

    # ------------------------------------------------------------ history
    def _load_history(self) -> None:
        try:
            lines = self.bench.log_path.read_text(errors="replace").splitlines()
        except OSError:
            return
        by_id: dict[str, dict] = {}
        for line in lines:
            if '"goal' not in line:
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("event") == "goal" and e.get("id"):
                rec = {k: e.get(k) for k in ("id", "time", "label", "axis", "target", "estimated", "cmd_estimated",
                                            "dx", "dy", "dyaw_deg", "cross", "drift", "result", "reason",
                                            "duration", "corrections", "source", "calibration", "measured")}
                by_id[rec["id"]] = rec
                self.history.append(rec)
            elif e.get("event") == "goal_measured" and e.get("id") in by_id:
                by_id[e["id"]]["measured"] = e.get("measured")

    # ------------------------------------------------------------ requests
    def seen(self, ws) -> None:
        if ws is not None and ws is self.owner:
            self.owner_seen = time.monotonic()
        if self.free is not None and ws is not None and ws is self.free["owner"]:
            self.free["seen"] = time.monotonic()

    def odometry(self) -> dict | None:
        o = self.backend.odometry()
        if o is None or float(o.get("age", 0.0)) > float(self.g["odom_timeout"]):
            return None
        return o

    async def start(self, data: dict, owner=None) -> tuple[bool, str]:
        if self.busy:
            return False, "a goal is starting"
        if self.backend.estop_active():
            return False, "E-STOP active - release it first"
        try:
            raw = data.get("steps")
            if not isinstance(raw, list) or not raw or len(raw) > 40:
                return False, "steps: a list of 1-40 {\"move\": [x, y]} / {\"turn\": deg}"
            steps = [Step.parse(s) for s in raw]
            p = GoalParams.from_dict(self.g["params"])
            rng = self.ranges()
            v_top = max(rng["lin_vel_x"][1], 0.03)
            w_top = max(min(-rng["ang_vel_z"][0], rng["ang_vel_z"][1]), 0.1)
            if data.get("speed") is not None:
                p.v_max = float(data["speed"])
            if data.get("turn_speed") is not None:
                p.w_max = math.radians(float(data["turn_speed"]))
            p.v_max = min(max(p.v_max, 0.03), v_top)
            p.w_max = min(max(p.w_max, 0.1), w_top)
            p.v_min = min(p.v_min, p.v_max)
            p.w_min = min(p.w_min, p.w_max)
        except (TypeError, ValueError, IndexError) as e:
            return False, f"bad goal: {e}"
        if self.odometry() is None:
            return False, "no odometry (odometry_node running? IMU and joint states?)"
        self.busy = True
        try:
            if self.runner.active or self.free is not None:
                self.cancel("replaced by a new goal")
            ok, msg = await self._ensure_walk()
            if not ok:
                return False, msg
            odo = self.odometry()
            if odo is None:
                return False, "odometry went stale"
            self.owner, self.owner_seen = owner, time.monotonic()
            self.stand_after = bool(data.get("stand_after", self.g["stand_after"]))
            self.goal_id = time.strftime("g%Y%m%d-%H%M%S")
            self._logged = 0
            self._calib_used = dict(odo.get("calibration") or {})
            self._source = odo.get("source")
            self.runner.ranges = rng
            ok, msg = self.runner.start(steps, odo, time.monotonic(), label=str(data.get("label") or ""), params=p)
            if ok:
                self.tracks.note(f"goal {self.goal_id}: {self.runner.label}")
                self.bench.log("goal_start", id=self.goal_id, label=self.runner.label,
                               steps=[s.to_dict() for s in steps], params={"v_max": p.v_max, "w_max": p.w_max},
                               source=self._source, calibration=self._calib_used)
            return ok, msg
        finally:
            self.busy = False

    async def _ensure_walk(self) -> tuple[bool, str]:
        mode = self.backend.status().get("mode")
        if mode == "walk":
            return True, ""
        if mode != "stand":
            return False, f"Stand first (mode {mode})"
        loop = asyncio.get_running_loop()
        ok, msg = await loop.run_in_executor(None, self.backend.request, "walk")
        if not ok:
            return False, f"walk: {msg}"
        t_end = time.monotonic() + float(self.g["walk_timeout"])
        while time.monotonic() < t_end:
            if self.backend.status().get("mode") == "walk":
                await asyncio.sleep(0.3)   # a few steps in place before it goes
                return True, ""
            await asyncio.sleep(0.05)
        return False, "the robot did not switch to Walk"

    # ------------------------------------------------------------ free drive
    async def drive(self, data: dict, owner=None) -> tuple[bool, str]:
        """Start or change the free drive: vx, vy in m/s, wz in deg/s (clipped to the ranges)."""
        if self.backend.estop_active():
            return False, "E-STOP active - release it first"
        try:
            vx, vy = float(data.get("vx", 0.0)), float(data.get("vy", 0.0))
            wz = math.radians(float(data.get("wz", 0.0)))
        except (TypeError, ValueError):
            return False, "drive: vx, vy (m/s), wz (deg/s) must be numbers"
        if not all(math.isfinite(v) for v in (vx, vy, wz)):
            return False, "drive: values must be finite"
        rng = self.ranges()
        cmd = [min(max(v, rng[k][0]), rng[k][1]) for v, k in ((vx, "lin_vel_x"), (vy, "lin_vel_y"), (wz, "ang_vel_z"))]
        if self.free is None and self.busy and not data.get("start"):
            return True, ""                 # still switching to Walk
        if self.free is None and not data.get("start"):
            return False, "not driving"     # stopped elsewhere: only the Drive button starts it again
        if self.free is not None:
            self.free.update(cmd=cmd, seen=time.monotonic(), owner=owner if owner is not None else self.free["owner"])
            return True, ""
        if self.busy:
            return False, "a goal is starting"
        if self.odometry() is None:
            return False, "no odometry (odometry_node running? IMU and joint states?)"
        self.busy = True
        try:
            if self.runner.active:
                self.cancel("replaced by free drive")
            ok, msg = await self._ensure_walk()
            if not ok:
                return False, msg
            self.free = {"cmd": cmd, "owner": owner, "seen": time.monotonic(), "id": time.strftime("d%Y%m%d-%H%M%S")}
            self.bench.log("drive_start", id=self.free["id"])   # the track marks it by its goal column
            return True, "free drive"
        finally:
            self.busy = False

    def _stop_free(self, reason: str) -> bool:
        if self.free is None:
            return False
        f, self.free = self.free, None
        self.backend.set_velocity(0.0, 0.0, 0.0)
        self.bench.log("drive_end", id=f["id"], reason=reason)
        self.tracks.note(f"free drive stopped: {reason}")
        return True

    def tick_free(self) -> None:
        now = time.monotonic()
        f = self.free
        mode = self.backend.status().get("mode")
        reason = None
        if self.odometry() is None:
            reason = "odometry missing or stale"
        elif mode != "walk":
            reason = f"mode changed to {mode}"
        elif self.backend.estop_active():
            reason = "E-STOP"
        elif now - f["seen"] > float(self.g["owner_timeout"]):
            reason = "lost the device that drives"
        if reason:
            self._stop_free(reason)
            return
        self.backend.set_velocity(*f["cmd"])

    def cancel(self, reason: str) -> bool:
        """Stop the goal or the free drive (zero velocity). True if one was running."""
        stopped = self._stop_free(reason)
        if not self.runner.active:
            return stopped
        self.runner.cancel(reason, self.backend.odometry())
        self.backend.set_velocity(0.0, 0.0, 0.0)
        self._log_results()
        self.bench.log("goal_end", id=self.goal_id, state="cancelled", reason=reason)
        self.tracks.note(f"goal {self.goal_id} cancelled: {reason}")
        return True

    @property
    def active(self) -> bool:
        return self.runner.active or self.busy or self.free is not None

    def record(self) -> None:
        st = self.backend.status()
        goal = ""
        if self.runner.active and self.runner.cur is not None:
            goal = self.runner.cur.step.label()
        elif self.free is not None:
            goal = "free drive"
        self.tracks.sample(self.odometry(), st.get("mode"), st.get("command"), goal,
                           policy=self.bench.context.get("policy"))

    async def run(self) -> None:
        period = 1.0 / float(self.g["rate"])
        while True:
            await asyncio.sleep(period)
            try:
                self.record()
            except Exception as e:  # noqa: BLE001 - the track must never stop the robot
                print(f"track: {e}")
            if self.free is not None and not self.runner.active:
                try:
                    self.tick_free()
                except Exception as e:  # noqa: BLE001
                    self._stop_free(f"error: {e}")
                continue
            if not self.runner.active:
                continue
            try:
                self.tick()
            except Exception as e:  # noqa: BLE001 - a bug here must stop the robot, not the app
                self.runner.abort(f"error: {e}")
                self.backend.set_velocity(0.0, 0.0, 0.0)
                self.bench.log("goal_end", id=self.goal_id, state="aborted", reason=str(e))

    def tick(self) -> None:
        now = time.monotonic()
        odo = self.odometry()
        mode = self.backend.status().get("mode")
        reason = None
        if odo is None:
            reason = "odometry missing or stale"
        elif mode != "walk":
            reason = f"mode changed to {mode}"
        elif self.backend.estop_active():
            reason = "E-STOP"
        elif self.owner is not None and now - self.owner_seen > float(self.g["owner_timeout"]):
            reason = "lost the device that started it"
        if reason:
            self.runner.abort(reason, odo)
            self.backend.set_velocity(0.0, 0.0, 0.0)
            self._finish()
            return
        cmd = self.runner.update(odo, now)
        self.backend.set_velocity(*cmd)
        self._log_results()
        if not self.runner.active:
            self._finish()

    def _finish(self) -> None:
        self._log_results()
        st = self.runner.status()
        self.bench.log("goal_end", id=self.goal_id, state=st["state"], reason=st["reason"])
        self.tracks.note(f"goal {self.goal_id} {st['state']}{': ' + st['reason'] if st['reason'] else ''}")
        if st["state"] == "done" and self.stand_after:
            def stand():
                ok, msg = self.backend.request("stand")
                if not ok:
                    self.bench.log("note", text=f"stand after the goal: {msg}")
            try:   # in a thread: the ROS service call may wait up to 2 s
                asyncio.get_running_loop().run_in_executor(None, stand)
            except RuntimeError:
                stand()

    def _log_results(self) -> None:
        for res in self.runner.results[self._logged:]:
            rid = f"{self.goal_id}-{res['index'] + 1}"
            rec = {"id": rid, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "label": res["label"],
                   "axis": res["axis"], "target": res["target"], "estimated": res.get("estimated"),
                   "cmd_estimated": res.get("cmd_estimated"), "dx": res.get("dx"), "dy": res.get("dy"),
                   "dyaw_deg": res.get("dyaw_deg"), "cross": res.get("cross"), "drift": res.get("drift"),
                   "result": res["result"], "reason": res["reason"], "duration": res["duration"],
                   "corrections": res.get("corrections"),
                   "source": self._source, "calibration": self._calib_used, "measured": None}
            self.history.append(rec)
            self.bench.log("goal", **{k: v for k, v in rec.items() if k != "measured"})
        self._logged = len(self.runner.results)

    # ------------------------------------------------------------ measuring, calibration
    def measure(self, rid: str, value) -> tuple[bool, str]:
        rec = next((r for r in self.history if r["id"] == rid), None)
        if rec is None:
            return False, f"no goal step {rid!r}"
        try:
            v = float(value)
        except (TypeError, ValueError):
            return False, "measured must be a number"
        if not math.isfinite(v):
            return False, "measured must be a number"
        rec["measured"] = v
        self.bench.log("goal_measured", id=rid, label=rec["label"], axis=rec["axis"], target=rec["target"],
                       estimated=rec["estimated"], measured=v, source=rec["source"], calibration=rec["calibration"])
        return True, f"{rec['label']}: measured {v:g}"

    def suggestions(self, current: dict | None) -> dict:
        """Per factor: suggested value from the last measured steps, or None."""
        cal = current or {}
        source = (self.backend.odometry() or {}).get("source", self._source)
        out = {}
        for axis in AXES:
            vals = []
            for r in reversed(self.history):
                if r["axis"] != axis or r.get("measured") is None or r.get("estimated") in (None, 0):
                    continue
                if source and r.get("source") and r["source"] != source:
                    continue
                est, meas = abs(float(r["estimated"])), abs(float(r["measured"]))
                used = float((r.get("calibration") or {}).get(axis, cal.get(axis, 1.0)))
                if est < (0.05 if axis != "yaw" else 10.0):
                    continue   # too short to say anything
                vals.append(used * meas / est)
                if len(vals) >= int(self.g["suggest_runs"]):
                    break
            if vals:
                out[axis] = {"value": round(statistics.median(vals), 4), "runs": len(vals),
                             "spread": round((max(vals) - min(vals)) / 2, 4), "current": cal.get(axis)}
            else:
                out[axis] = None
        return out

    def state(self) -> dict:
        odo = self.backend.odometry()
        cal = (odo or {}).get("calibration")
        return {"odometry": odo, "goal": self.status(), "history": list(self.history)[-20:],
                "calibration": cal, "suggestions": self.suggestions(cal),
                "presets": self.g["presets"], "stand_after": bool(self.g["stand_after"]),
                "ranges": self.ranges(), "tracks": self.tracks.list(10),
                "defaults": {"speed": GoalParams.from_dict(self.g["params"]).v_max,
                             "turn_speed": round(math.degrees(GoalParams.from_dict(self.g["params"]).w_max), 1)}}

    def status(self) -> dict:
        st = self.runner.status()
        st["id"] = self.goal_id
        st["starting"] = self.busy
        st["free"] = None if self.free is None else {"cmd": [round(v, 3) for v in self.free["cmd"]]}
        return st
