"""Web remote control: phone joysticks, modes, emotes, video, all served by the robot.

    mcdog-web --dummy               # without robot / ROS: simulated state machine
    ros2 run mcdog_web web_node     # on the robot (ROS 2 backend)

then open http://<robot>:8080 on the phone.

WebSocket /ws (JSON, client -> server):
    {"t": "joy", "x": fwd, "y": left, "r": yaw_left, "speed": 0..1}   x, y, r in -1..1, ~20 Hz
    {"t": "mode", "mode": "stand" | "walk" | "sit" | "recover" | "stop"}   recover = get up (recovery policy)
    {"t": "estop", "on": true | false}                                 latched E-STOP / release
    {"t": "emote", "name": "bow"}
    {"t": "pose", "pose_deg": {"LF_HFE": 60, ...}}                     pose mode (from stand), ~10 Hz
    {"t": "power_off"}                                                 torque off, shut the computer down
    {"t": "goal", "steps": [{"move": [x, y]} | {"turn": deg}, ...], "speed": m/s, "turn_speed": deg/s,
     "stand_after": bool}                                              closed-loop moves on the odometry (goals.py)
    {"t": "goal_stop"}                                                 (also stops the free drive)
    {"t": "drive", "vx": m/s, "vy": m/s, "wz": deg/s, "start": bool}   free drive from the Go tab's sliders,
                                                                       sent again at ~5 Hz while it drives
server -> client:
    {"t": "status", "mode": ..., "voltage": ..., "control": "you" | "other" | "free", "estop": bool, ...}
                                                                                          (status_rate)
    {"t": "imu", "rpy": [...], "gyro": [...], "gravity": [...], "age": s}               (imu_rate, if any)
    {"t": "reply", "ok": bool, "msg": "..."}                        ("kind": "estop", "on": .. for E-STOP)

Safety: velocity goes back to zero when no joystick message arrives for
``web.deadman`` seconds (phone locked, Wi-Fi gone, thumb lifted). Only one
device drives at a time (the last one that moved its joystick, until it is idle
for ``web.lease`` seconds); stop works from every device.
Status also carries the joint angles and servo temperatures (telemetry, 3D view).
REST: /api/config, /api/model, /api/emotes[/{name}[/play]], /api/pose, /api/mode/{mode},
      POST /api/estop/on | /api/estop/off.
Test settings (Tests tab, see testing.py): GET /api/tests, POST /api/tests/policy {"name", "keep"},
      /api/tests/gains {"kp", "kd", "backemf"} | {"reset": true}, /api/tests/record {"action": "start" |
      "stop", "seconds", "note"}, /api/tests/note {"text"}. Every change and mode change goes to the
      JSONL test log.
Go tab (goals.py): GET /api/goals, POST /api/goals/start {"steps", ...}, /api/goals/stop,
      /api/goals/measure {"id", "measured"}, /api/odometry/reset, /api/odometry/calibration
      {"forward", "lateral", "yaw"}. Status carries "odometry" and "goal".
    /api/slam/points: SLAM map points on the floor plan (slam.py), /api/slam/stream every SLAM line (NDJSON). Status carries "slam" (docs/slam.md).
Tracks (tracks.py): GET /api/tracks, /api/tracks/{id}.json, /api/tracks/{id}.csv; player static/track.html.
E-STOP: latched at the servo driver (servo_bridge/estop), works from every device like stop;
only an explicit release (estop off) lets the robot stand again.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from importlib import resources
from pathlib import Path

from aiohttp import WSMsgType, web

from ..config import RobotConfig, load_config
from ..emotes import Emote, EmoteError, EmoteLibrary
from ..servo.supply import lipo_percent
from .backend import Backend, DummyBackend, deg
from .goals import GoalSession
from . import slam as slam_feed
from .model import skeleton
from .system import SystemInfo
from .testing import GAINS, KP_OSCILLATES, TRAINED_SPREAD, TestBench, gain_defaults, trained_gains

MODES = ("stand", "walk", "sit", "recover", "stop")
TASKS_KEY = web.AppKey("tasks", list)
SLAM_KEY = web.AppKey("slam", object)
REMOTE_KEY: web.AppKey = web.AppKey("remote")
DEFAULTS = {
    "host": "0.0.0.0",
    "port": 8080,
    "deadman": 0.3,
    "lease": 1.0,
    "status_rate": 5.0,
    "imu_rate": 20.0,
    "token": None,
    "ranges": {"lin_vel_x": [-0.3, 0.4], "lin_vel_y": [-0.2, 0.2], "ang_vel_z": [-0.8, 0.8]},
    "video": {"url": None, "kind": "webrtc"},
    "tests": {"policies_dir": "~/policies", "log_dir": "~/act_tests"},
}


def web_config(cfg: RobotConfig) -> dict:
    out = json.loads(json.dumps(DEFAULTS))
    for k, v in (cfg.raw.get("web") or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


def scale(v: float, lo: float, hi: float) -> float:
    """Joystick -1..1 -> command range [lo, hi] (0 stays 0, both directions scaled separately)."""
    v = max(-1.0, min(1.0, float(v)))
    return v * hi if v >= 0 else -v * lo


class RemoteControl:
    """Protocol state shared by all connections."""

    def __init__(self, backend: Backend, wcfg: dict, bench: TestBench | None = None):
        self.backend = backend
        self.bench = bench
        self.w = wcfg
        self.system = SystemInfo()
        self.clients: set[web.WebSocketResponse] = set()
        self.driver: web.WebSocketResponse | None = None
        self.last_joy = 0.0
        self.moving = False
        self.goals: GoalSession | None = None
        self.slam: slam_feed.SlamFeed | None = None   # live poses of mcdog_slam (docs/slam.md)

    def control_of(self, ws) -> str:
        if self.driver is None or time.monotonic() - self.last_joy > self.w["lease"]:
            return "free"
        return "you" if ws is self.driver else "other"

    def joy(self, ws, msg: dict) -> None:
        now = time.monotonic()
        if self.control_of(ws) == "other":
            return
        r = self.w["ranges"]
        speed = max(0.0, min(1.0, float(msg.get("speed", 1.0))))
        vx = scale(msg.get("x", 0), *r["lin_vel_x"]) * speed
        vy = scale(msg.get("y", 0), *r["lin_vel_y"]) * speed
        wz = scale(msg.get("r", 0), *r["ang_vel_z"]) * speed
        if self.goals is not None and self.goals.active:
            if not any(abs(v) > 1e-4 for v in (vx, vy, wz)):
                self.moving = False   # idle sticks do not fight the goal, nor does the deadman
                return
            self.goals.cancel("joystick moved")
        if any(abs(v) > 1e-4 for v in (vx, vy, wz)) or ws is self.driver:
            self.driver = ws
            self.last_joy = now
        self.backend.set_velocity(vx, vy, wz)
        self.moving = True

    async def watchdog(self) -> None:
        """Deadman: zero velocity when the driving device goes quiet."""
        while True:
            await asyncio.sleep(0.05)
            if self.moving and time.monotonic() - self.last_joy > self.w["deadman"]:
                self.backend.set_velocity(0.0, 0.0, 0.0)
                self.moving = False

    async def watch_tests(self) -> None:
        """Test log: every change of mode, walking policy and gains (from the app or from
        elsewhere, e.g. ros2 param set), and recordings that ran out."""
        if self.bench is None:
            return
        while True:
            await asyncio.sleep(0.1)
            try:
                self.sync_tests()
            except Exception as e:  # noqa: BLE001 - logging must never stop the app
                print(f"test log: {e}")
                await asyncio.sleep(2.0)

    def sync_tests(self) -> None:
        """Log what changed since the last look, so the next entry carries the current context."""
        self.bench.recording()
        deploy = self.backend.deploy()   # resolved: "current" would not say which policy it was
        deploy = str(Path(deploy).resolve()) if deploy else deploy
        for key, old, new in self.bench.update_context(mode=self.backend.status().get("mode"),
                                                       policy=deploy, gains=self.backend.gains()):
            self.bench.log(key, **{"from": old, "to": new})

    async def broadcast_imu(self) -> None:
        """IMU orientation at a higher rate than the status, for a smooth IMU view."""
        period = 1.0 / float(self.w["imu_rate"])
        while True:
            await asyncio.sleep(period)
            imu = self.backend.imu() if self.clients else None
            if imu is None:
                continue
            for ws in list(self.clients):
                try:
                    await ws.send_json({"t": "imu", **imu})
                except (ConnectionError, RuntimeError):
                    self.clients.discard(ws)

    async def broadcast_status(self) -> None:
        period = 1.0 / float(self.w["status_rate"])
        while True:
            await asyncio.sleep(period)
            if not self.clients:
                continue
            base = self.backend.status()
            base["joints_deg"] = deg(self.backend.joint_positions())
            base["temperatures"] = {k: round(float(v), 1) for k, v in self.backend.joint_temperatures().items()}
            base["imu"] = self.backend.imu()
            base["system"] = self.system.get()
            base["estop"] = self.backend.estop_active()
            if self.bench is not None:   # the REC button in the header (joint data for tools/walk_analysis.py)
                base["recording"] = self.bench.recording()
            if self.goals is not None:
                odo = self.backend.odometry()
                base["odometry"] = odo and {k: odo.get(k) for k in ("x", "y", "yaw", "active", "stance", "age",
                                                                    "source", "distance")}
                base["goal"] = self.goals.status()
            if self.slam is not None:
                base["slam"] = self.slam.status()
            if isinstance(base.get("voltage"), (int, float)):
                base["battery_pct"] = round(lipo_percent(float(base["voltage"])))
            for ws in list(self.clients):
                try:
                    await ws.send_json({"t": "status", **base, "clients": len(self.clients),
                                        "control": self.control_of(ws)})
                except (ConnectionError, RuntimeError):
                    self.clients.discard(ws)


def make_app(backend: Backend, cfg: RobotConfig, library: EmoteLibrary | None = None,
             static_dir: Path | None = None, bench: TestBench | None = None) -> web.Application:
    wcfg = web_config(cfg)
    bench = bench or TestBench(wcfg["tests"]["policies_dir"], wcfg["tests"]["log_dir"],
                               presets=((cfg.raw.get("control") or {}).get("pwm") or {}).get("presets"))
    rc = RemoteControl(backend, wcfg, bench)
    goals = rc.goals = GoalSession(backend, bench, wcfg)
    lib = library or EmoteLibrary(cfg)
    static = Path(static_dir or resources.files("mcdog.web") / "static")
    token = wcfg.get("token")

    @web.middleware
    async def auth(request, handler):
        if token and (request.path.startswith("/api") or request.path == "/ws"):
            given = request.headers.get("X-Mcdog-Token") or request.query.get("token")
            if given != str(token):
                return web.json_response({"ok": False, "msg": "token required"}, status=401)
        return await handler(request)

    @web.middleware
    async def revalidate(request, handler):
        # the app is updated by copying files onto the robot: without this the phone kept running
        # an old app.js from its cache (heuristic caching on Last-Modified)
        resp = await handler(request)
        if request.path == "/" or request.path.startswith("/static"):
            resp.headers["Cache-Control"] = "no-cache"
        return resp

    app = web.Application(middlewares=[auth, revalidate])

    def emote_json(e: Emote) -> dict:
        return {**e.to_dict(), "builtin": e.builtin, "length": round(e.length, 2)}

    async def index(_):
        return web.FileResponse(static / "index.html")

    async def api_config(_):
        video = {**wcfg["video"], "rotate": int((cfg.raw.get("camera") or {}).get("rotate", 0))}  # camera mount
        return web.json_response({"ranges": wcfg["ranges"], "video": video, "deadman": wcfg["deadman"],
                                  "battery": {"low": float(cfg.safety.get("low_voltage", 11.1)),
                                              "stop": float(cfg.safety["min_voltage"])},
                                  "joints": cfg.joint_names, "modes": list(MODES),
                                  "limits_deg": {j.name: [round(math.degrees(j.lower)), round(math.degrees(j.upper))]
                                                 for j in cfg.joints}})

    async def api_model(_):
        if cfg.urdf_path is None:
            return web.json_response({"ok": False, "msg": "no robot description"}, status=404)
        return web.json_response({**skeleton(cfg.urdf_path), "stand_deg": deg(cfg.pose("stand"))})

    async def api_emotes(_):
        return web.json_response([emote_json(e) for e in lib.all()])

    async def api_emote_get(request):
        try:
            return web.json_response(emote_json(lib.get(request.match_info["name"])))
        except EmoteError as e:
            return web.json_response({"ok": False, "msg": str(e)}, status=404)

    async def api_emote_put(request):
        try:
            data = await request.json()
            data["name"] = request.match_info["name"]
            e = Emote.from_dict(data)
            lib.save(e)
            return web.json_response({"ok": True, "msg": f"saved {e.name}", "emote": emote_json(lib.get(e.name))})
        except (EmoteError, ValueError, json.JSONDecodeError) as e:
            return web.json_response({"ok": False, "msg": str(e)}, status=400)

    async def api_emote_delete(request):
        try:
            lib.delete(request.match_info["name"])
            return web.json_response({"ok": True, "msg": "deleted"})
        except EmoteError as e:
            return web.json_response({"ok": False, "msg": str(e)}, status=400)

    def play(name: str) -> tuple[bool, str]:
        try:
            e = lib.get(name)
            e.validate(cfg)
        except EmoteError as err:
            return False, str(err)
        return backend.play_emote(e)

    async def api_emote_play(request):
        ok, msg = play(request.match_info["name"])
        return web.json_response({"ok": ok, "msg": msg}, status=200 if ok else 409)

    async def api_pose(_):
        return web.json_response({"pose_deg": deg(backend.joint_positions())})

    async def api_mode(request):
        mode = request.match_info["mode"]
        if mode not in MODES:
            return web.json_response({"ok": False, "msg": f"unknown mode {mode}"}, status=400)
        goals.cancel(f"mode {mode}")
        ok, msg = backend.request(mode)
        return web.json_response({"ok": ok, "msg": msg}, status=200 if ok else 409)

    async def api_estop(request):
        state = request.match_info["state"]
        if state not in ("on", "off"):
            return web.json_response({"ok": False, "msg": "use /api/estop/on or /api/estop/off"}, status=400)
        goals.cancel("E-STOP")
        ok, msg = await asyncio.get_running_loop().run_in_executor(None, estop, state == "on")
        return web.json_response({"ok": ok, "msg": msg}, status=200 if ok else 409)

    def estop(on: bool) -> tuple[bool, str]:
        if on:
            backend.set_velocity(0.0, 0.0, 0.0)
        ok, msg = backend.estop(on)
        rc.sync_tests()
        bench.log("estop", on=on, ok=ok, msg=msg)
        return ok, msg

    # ------------------------------------------------------------ test settings
    def tests_state() -> dict:
        deploy, gains = backend.deploy(), backend.gains()
        # resolved: policy_node starts with ~/policies/current/deploy.yaml (a symlink)
        current = next((p for p in bench.policies() if deploy and Path(p["path"]).resolve() == Path(deploy).resolve()),
                       None)
        return {"policies": bench.policies(), "deploy": deploy, "current": current and current["name"],
                "default": bench.default_policy(), "gains": gains, "gain_spec": GAINS,
                "gain_defaults": gain_defaults(cfg.raw), "trained": trained_gains(cfg.raw, current),
                "trained_spread": TRAINED_SPREAD, "kp_red": KP_OSCILLATES,
                "presets": bench.presets, "preset": bench.preset_of(gains), "mode": backend.status().get("mode"),
                "recording": bench.recording(), "log": bench.tail(30), "log_path": str(bench.log_path)}

    async def body(request) -> dict:
        try:
            data = await request.json()
        except (json.JSONDecodeError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def answer(ok: bool, msg: str, **extra):
        return web.json_response({"ok": ok, "msg": msg, **extra}, status=200 if ok else 409)

    async def api_tests(_):
        return web.json_response(tests_state())

    async def api_tests_policy(request):
        data = await body(request)
        name, keep = str(data.get("name", "")), bool(data.get("keep", False))
        path = bench.resolve(name)
        mode = backend.status().get("mode")
        if path is None:
            ok, msg = False, f"no policy {name!r} in {bench.policies_dir}"
        elif mode != "idle":
            ok, msg = False, f"switch the policy only while idle (mode {mode}): Sit first"
        else:
            ok, msg = await asyncio.get_running_loop().run_in_executor(None, backend.set_deploy, str(path))
            if ok and keep:
                try:
                    bench.set_default(name)
                    msg += f", {bench.policies_dir / 'current'} -> {name} (also after a restart)"
                except OSError as e:
                    ok, msg = False, f"{msg}, but the default symlink failed: {e}"
        bench.log("set_policy", name=name, keep=keep, ok=ok, msg=msg)
        rc.sync_tests()
        return answer(ok, msg, state=tests_state())

    async def api_tests_gains(request):
        data = await body(request)
        preset = None
        if data.get("reset"):
            want = gain_defaults(cfg.raw)
        elif data.get("preset") is not None:
            preset = bench.preset(str(data["preset"]))
            if preset is None:
                return answer(False, f"no gain preset {data['preset']!r} (control.pwm.presets)")
            want = {k: preset[k] for k in GAINS}
        else:
            try:
                want = {k: round(float(data[k]), 4) for k in GAINS if data.get(k) is not None}
            except (TypeError, ValueError):
                return answer(False, "gains must be numbers")
        if not want:
            return answer(False, "nothing to set (kp, kd, backemf)")
        ok, msg = await asyncio.get_running_loop().run_in_executor(None, backend.set_gains, want)
        bench.log("set_gains", requested=want, requested_preset=preset and preset["name"], ok=ok, msg=msg)
        rc.sync_tests()
        return answer(ok, msg, state=tests_state())

    async def api_tests_record(request):
        data = await body(request)
        loop = asyncio.get_running_loop()
        if data.get("action") == "stop":
            ok, msg = await loop.run_in_executor(None, bench.stop_recording)
        else:
            try:
                seconds = float(data.get("seconds") or 600)
            except (TypeError, ValueError):
                return answer(False, "seconds must be a number")
            rc.sync_tests()
            ok, msg = bench.start_recording(seconds, str(data.get("note") or "").strip())
        return answer(ok, msg, state=tests_state())

    async def api_tests_note(request):
        text = str((await body(request)).get("text") or "").strip()
        if not text:
            return answer(False, "empty note")
        rc.sync_tests()
        bench.log("note", text=text[:2000])
        return answer(True, "note saved", state=tests_state())

    # ------------------------------------------------------------ SLAM (docs/slam.md)
    async def api_slam_stream(request):
        """Every line of mcdog_slam as it arrives (NDJSON, the frames and the map points), each with the
        web app's receive time "rx" (wall-clock s) added: tools/stream_capture.py records it."""
        resp = web.StreamResponse(headers={"Content-Type": "application/x-ndjson", "Cache-Control": "no-store"})
        await resp.prepare(request)
        if rc.slam is None:
            return resp
        q: asyncio.Queue = asyncio.Queue(maxsize=2000)
        rc.slam.listeners.add(q)
        try:
            while True:
                try:
                    data = await asyncio.wait_for(q.get(), 2.0)
                    line = data.rstrip()[:-1] + f',"rx":{time.time():.4f}}}'.encode() + b"\n"
                except asyncio.TimeoutError:
                    line = b"\n"            # keep-alive while no SLAM runs
                await resp.write(line)
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            rc.slam.listeners.discard(q)
        return resp

    async def api_slam_points(_):
        """The SLAM map points on the floor plan: {"aligned", "count", "points": [[x, y, height], ...]} (m,
        odometry frame), empty until the SLAM is aligned to the odometry (after ~0.6 m of walking)."""
        if rc.slam is None:
            return web.json_response({"aligned": False, "points": [], "count": 0})
        return web.json_response(rc.slam.points_floor())

    # ------------------------------------------------------------ odometry, goals (Go tab)
    async def api_goals(_):
        return web.json_response(goals.state())

    async def api_goals_start(request):
        ok, msg = await goals.start(await body(request))
        return answer(ok, msg, state=goals.state())

    async def api_tracks(_):
        return web.json_response({"tracks": goals.tracks.list(100)})

    async def api_track(request):
        tid, ext = request.match_info["id"], request.match_info["ext"]
        if ext == "csv":
            path = goals.tracks.csv_path(tid)
            if path is None:
                raise web.HTTPNotFound(text=f"no track {tid}")
            return web.FileResponse(path, headers={"Content-Type": "text/csv",
                                                   "Content-Disposition": f'attachment; filename="mcdog-{tid}.csv"'})
        d = goals.tracks.get(tid)
        if d is None:
            raise web.HTTPNotFound(text=f"no track {tid}")
        headers = {"Content-Disposition": f'attachment; filename="mcdog-{tid}.json"'} if "download" in request.query else None
        return web.json_response(d, headers=headers)

    async def api_goals_stop(_):
        ok = goals.cancel("stopped")
        return answer(True, "goal stopped" if ok else "no goal running", state=goals.state())

    async def api_goals_measure(request):
        data = await body(request)
        ok, msg = goals.measure(str(data.get("id", "")), data.get("measured"))
        return answer(ok, msg, state=goals.state())

    def odom_reset() -> tuple[bool, str]:
        ok, msg = backend.reset_odometry()
        bench.log("odom_reset", ok=ok, msg=msg)
        return ok, msg

    async def api_odom_reset(_):
        goals.cancel("odometry reset")
        ok, msg = await asyncio.get_running_loop().run_in_executor(None, odom_reset)
        return answer(ok, msg, state=goals.state())

    async def api_odom_calibration(request):
        data = await body(request)
        try:
            want = {k: float(data[k]) for k in ("forward", "lateral", "yaw") if data.get(k) is not None}
        except (TypeError, ValueError):
            return answer(False, "factors must be numbers")
        if not want:
            return answer(False, "nothing to set (forward, lateral, yaw)")
        before = (backend.odometry() or {}).get("calibration")
        ok, msg = await asyncio.get_running_loop().run_in_executor(None, backend.set_odometry_calibration, want)
        bench.log("odom_calibration", requested=want, before=before, ok=ok, msg=msg)
        return answer(ok, msg, state=goals.state())

    async def ws_handler(request):
        ws = web.WebSocketResponse(heartbeat=5.0)
        await ws.prepare(request)
        rc.clients.add(ws)
        try:
            async for raw in ws:
                if raw.type != WSMsgType.TEXT:
                    continue
                try:
                    msg = json.loads(raw.data)
                except json.JSONDecodeError:
                    continue
                kind = msg.get("t")
                goals.seen(ws)
                if kind in ("mode", "estop", "power_off", "emote", "pose"):   # anything else stops a goal
                    goals.cancel(f"{kind} {msg.get('mode') or msg.get('name') or ''}".strip())
                if kind == "joy":
                    rc.joy(ws, msg)
                elif kind == "mode" and msg.get("mode") in MODES:
                    if msg["mode"] == "stop":
                        backend.set_velocity(0.0, 0.0, 0.0)
                    ok, text = backend.request(msg["mode"])
                    await ws.send_json({"t": "reply", "ok": ok, "msg": text})
                elif kind == "estop":
                    # in a thread: a hung servo_bridge makes this wait up to ~3 s, the other phones
                    # (and their STOP) must not wait with it
                    on = bool(msg.get("on", True))
                    ok, text = await asyncio.get_running_loop().run_in_executor(None, estop, on)
                    await ws.send_json({"t": "reply", "ok": ok, "msg": text, "kind": "estop", "on": on})
                elif kind == "goal":
                    ok, text = await goals.start(msg, owner=ws)
                    await ws.send_json({"t": "reply", "ok": ok, "msg": text, "kind": "goal"})
                elif kind == "drive":
                    ok, text = await goals.drive(msg, owner=ws)
                    if not ok or text:   # changes while it drives are silent
                        await ws.send_json({"t": "reply", "ok": ok, "msg": text, "kind": "drive"})
                elif kind == "goal_stop":
                    ok = goals.cancel("stopped")
                    await ws.send_json({"t": "reply", "ok": True, "msg": "goal stopped" if ok else "no goal running",
                                        "kind": "goal"})
                elif kind == "emote":
                    ok, text = play(str(msg.get("name", "")))
                    await ws.send_json({"t": "reply", "ok": ok, "msg": text})
                elif kind == "power_off":
                    backend.set_velocity(0.0, 0.0, 0.0)
                    ok, text = backend.power_off()
                    await ws.send_json({"t": "reply", "ok": ok, "msg": text})
                elif kind == "pose" and isinstance(msg.get("pose_deg"), dict):
                    try:
                        targets = {str(k): math.radians(float(v)) for k, v in msg["pose_deg"].items()}
                    except (TypeError, ValueError):
                        continue
                    ok, text = backend.set_pose(targets)
                    if not ok:   # success is silent: it streams at ~10 Hz
                        await ws.send_json({"t": "reply", "ok": ok, "msg": text})
        finally:
            rc.clients.discard(ws)
            if goals.owner is ws or (goals.free is not None and goals.free["owner"] is ws):
                goals.cancel("the device that started it disconnected")
            if rc.driver is ws:   # the driving phone left: stop moving at once
                rc.driver = None
                backend.set_velocity(0.0, 0.0, 0.0)
        return ws

    async def start_tasks(app_):
        app_[TASKS_KEY] = [asyncio.create_task(rc.watchdog()), asyncio.create_task(rc.broadcast_status()),
                            asyncio.create_task(rc.broadcast_imu()), asyncio.create_task(rc.watch_tests()),
                            asyncio.create_task(goals.run())]
        try:   # SLAM poses over UDP from mcdog_slam; a second web app on the same host just goes without
            app_[SLAM_KEY], rc.slam = await slam_feed.start(backend.odometry, int(wcfg.get("slam_port", 9870)))
        except OSError:
            app_[SLAM_KEY] = None

    async def stop_tasks(app_):
        goals.cancel("web app stopped")
        goals.tracks.close()
        for t in app_[TASKS_KEY]:
            t.cancel()
        if app_.get(SLAM_KEY) is not None:
            app_[SLAM_KEY].close()
        backend.set_velocity(0.0, 0.0, 0.0)
        bench.close()   # a running recording keeps its data

    app.on_startup.append(start_tasks)
    app.on_cleanup.append(stop_tasks)
    app.router.add_get("/", index)
    app.router.add_get("/ws", ws_handler)
    app.router.add_get("/api/config", api_config)
    app.router.add_get("/api/model", api_model)
    app.router.add_get("/api/emotes", api_emotes)
    app.router.add_get("/api/emotes/{name}", api_emote_get)
    app.router.add_put("/api/emotes/{name}", api_emote_put)
    app.router.add_delete("/api/emotes/{name}", api_emote_delete)
    app.router.add_post("/api/emotes/{name}/play", api_emote_play)
    app.router.add_get("/api/pose", api_pose)
    app.router.add_post("/api/mode/{mode}", api_mode)
    app.router.add_post("/api/estop/{state}", api_estop)
    app.router.add_get("/api/tests", api_tests)
    app.router.add_post("/api/tests/policy", api_tests_policy)
    app.router.add_post("/api/tests/gains", api_tests_gains)
    app.router.add_post("/api/tests/record", api_tests_record)
    app.router.add_post("/api/tests/note", api_tests_note)
    app.router.add_get("/api/goals", api_goals)
    app.router.add_get("/api/tracks", api_tracks)
    app.router.add_get(r"/api/tracks/{id}.{ext:json|csv}", api_track)
    app.router.add_post("/api/goals/start", api_goals_start)
    app.router.add_post("/api/goals/stop", api_goals_stop)
    app.router.add_post("/api/goals/measure", api_goals_measure)
    app.router.add_post("/api/odometry/reset", api_odom_reset)
    app.router.add_get("/api/slam/points", api_slam_points)
    app.router.add_get("/api/slam/stream", api_slam_stream)
    app.router.add_post("/api/odometry/calibration", api_odom_calibration)
    app.router.add_static("/static", static)
    app[REMOTE_KEY] = rc
    return app


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="mcdog-web", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dummy", action="store_true", help="simulated robot (no ROS, no hardware)")
    ap.add_argument("--config")
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    a = ap.parse_args(argv)
    if not a.dummy:
        raise SystemExit("on the robot run the ROS 2 node: ros2 run mcdog_web web_node  "
                         "(or mcdog-web --dummy to try the app without a robot)")
    cfg = load_config(a.config)
    wcfg = web_config(cfg)
    backend = DummyBackend(cfg)
    app = make_app(backend, cfg)
    print(f"mcdog web control (dummy) on http://{a.host or wcfg['host']}:{a.port or wcfg['port']}")
    web.run_app(app, host=a.host or wcfg["host"], port=a.port or wcfg["port"], print=None)


if __name__ == "__main__":
    main()
