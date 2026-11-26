"""Go tab: closed-loop moves on the (dummy) odometry, stop rules, measured values, calibration."""
import asyncio
import json
import math

import pytest

from mcdog.config import load_config

aiohttp = pytest.importorskip("aiohttp")
from aiohttp.test_utils import TestClient, TestServer  # noqa: E402

from mcdog.emotes import EmoteLibrary  # noqa: E402
from mcdog.web.backend import DummyBackend  # noqa: E402
from mcdog.web.server import make_app  # noqa: E402
from mcdog.web.testing import TestBench  # noqa: E402


async def started(tmp_path):
    cfg = load_config()
    backend = DummyBackend(cfg)
    bench = TestBench(tmp_path / "pol", tmp_path / "logs")
    app = make_app(backend, cfg, library=EmoteLibrary(cfg, user_dir=tmp_path / "emotes"), bench=bench)
    client = TestClient(TestServer(app))
    await client.start_server()
    await client.post("/api/mode/stand")
    for _ in range(120):
        if backend.status()["mode"] == "stand":
            break
        await asyncio.sleep(0.05)
    assert backend.status()["mode"] == "stand"
    return client, backend, bench


async def until(pred, seconds=20.0, ws=None):
    """Wait for pred(); keeps the WebSocket alive like the app does (idle joystick at 20 Hz)."""
    for _ in range(int(seconds / 0.05)):
        if pred():
            return True
        if ws is not None:
            await ws.send_json({"t": "joy", "x": 0, "y": 0, "r": 0, "speed": 0.5})
        await asyncio.sleep(0.05)
    return pred()


async def reply(ws, kind="goal"):
    while True:
        m = await ws.receive_json(timeout=5)
        if m.get("t") == "reply" and m.get("kind") == kind:
            return m


def test_goal_moves_measures_and_calibrates(tmp_path):
    async def main():
        client, backend, bench = await started(tmp_path)
        try:
            assert (await client.post("/api/odometry/reset")).status == 200
            ws = await client.ws_connect("/ws")
            await ws.send_json({"t": "goal", "steps": [{"move": [0.3, 0]}, {"turn": 90}], "speed": 0.2})
            m = await reply(ws)
            assert m["ok"], m
            assert backend.status()["mode"] == "walk"            # switched from Stand by itself
            done = await until(lambda: backend.status()["mode"] == "stand", 30, ws)   # stand_after
            assert done
            s = await (await client.get("/api/goals")).json()
            assert s["goal"]["state"] == "done", s["goal"]
            move, turn = s["history"][-2:]
            assert move["axis"] == "forward" and move["estimated"] == pytest.approx(0.3, abs=0.03)
            assert turn["axis"] == "yaw" and turn["estimated"] == pytest.approx(90, abs=4)
            odo = backend.odometry()
            assert math.hypot(odo["x"], odo["y"]) == pytest.approx(0.3, abs=0.04)
            assert math.degrees(odo["yaw"]) == pytest.approx(90, abs=4)
            # tape measure says 0.27 m: the odometry overestimates, the factor goes down
            r = await client.post("/api/goals/measure", json={"id": move["id"], "measured": 0.27})
            sug = (await r.json())["state"]["suggestions"]["forward"]
            assert sug["value"] == pytest.approx(0.27 / move["estimated"], rel=1e-3) and sug["runs"] == 1
            assert (await client.post("/api/goals/measure", json={"id": "nope", "measured": 1})).status == 409
            r = await client.post("/api/odometry/calibration", json={"forward": sug["value"]})
            assert (await r.json())["state"]["calibration"]["forward"] == sug["value"]
            assert (await client.post("/api/odometry/calibration", json={"forward": 0})).status == 409
            await ws.close()
        finally:
            await client.close()
            backend.close()
        log = [json.loads(line) for line in bench.log_path.read_text().splitlines()]
        events = [e["event"] for e in log]
        for ev in ("odom_reset", "goal_start", "goal", "goal_end", "goal_measured", "odom_calibration"):
            assert ev in events, ev
        # a restart of the web app finds the measured steps again (suggestions survive)
        cfg = load_config()
        b2 = DummyBackend(cfg)
        try:
            from mcdog.web.goals import GoalSession
            from mcdog.web.server import web_config
            gs = GoalSession(b2, TestBench(tmp_path / "pol", tmp_path / "logs"), web_config(cfg))
            assert [h["measured"] for h in gs.history] == [0.27, None]
        finally:
            b2.close()

    asyncio.run(main())


def test_goal_stops_on_joystick_stop_and_lost_phone(tmp_path):
    async def main():
        client, backend, bench = await started(tmp_path)
        try:
            ws = await client.ws_connect("/ws")
            # joystick moved: the goal stops, the stick drives
            await ws.send_json({"t": "goal", "steps": [{"turn": 360}]})
            assert (await reply(ws))["ok"]
            await until(lambda: abs(backend.odometry()["wz"]) > 0.05, 5, ws)
            await ws.send_json({"t": "joy", "x": 0.5, "y": 0, "r": 0, "speed": 0.5})
            await asyncio.sleep(0.1)
            st = (await (await client.get("/api/goals")).json())["goal"]
            assert st["state"] == "cancelled" and "joystick" in st["reason"]
            assert st["results"][0]["result"] == "cancelled"
            # Stop goal button
            await ws.send_json({"t": "goal", "steps": [{"move": 1.0}]})
            assert (await reply(ws))["ok"]
            await ws.send_json({"t": "goal_stop"})
            assert "stopped" in (await reply(ws))["msg"]
            assert backend.status()["command"] == [0.0, 0.0, 0.0]
            # the phone goes quiet (locked): stops after owner_timeout
            await ws.send_json({"t": "goal", "steps": [{"move": 1.0}]})
            assert (await reply(ws))["ok"]
            await asyncio.sleep(1.5)
            st = (await (await client.get("/api/goals")).json())["goal"]
            assert st["state"] == "aborted" and "lost the device" in st["reason"]
            assert backend.status()["command"] == [0.0, 0.0, 0.0]
            # E-STOP stops it too, and a goal is refused while it is latched
            await ws.send_json({"t": "goal", "steps": [{"move": 1.0}]})
            assert (await reply(ws))["ok"]
            await ws.send_json({"t": "estop", "on": True})
            await reply(ws, "estop")
            st = (await (await client.get("/api/goals")).json())["goal"]
            assert st["state"] == "cancelled"
            await ws.send_json({"t": "goal", "steps": [{"move": 1.0}]})
            m = await reply(ws)
            assert not m["ok"] and "E-STOP" in m["msg"]
            await ws.close()
        finally:
            await client.close()
            backend.close()

    asyncio.run(main())


def test_goal_refused_when_not_standing_or_bad(tmp_path):
    async def main():
        cfg = load_config()
        backend = DummyBackend(cfg)
        app = make_app(backend, cfg, library=EmoteLibrary(cfg, user_dir=tmp_path / "emotes"),
                       bench=TestBench(tmp_path / "pol", tmp_path / "logs"))
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            r = await client.post("/api/goals/start", json={"steps": [{"move": 1}]})
            assert r.status == 409 and "Stand first" in (await r.json())["msg"]
            r = await client.post("/api/goals/start", json={"steps": [{"fly": 1}]})
            assert r.status == 409 and "bad goal" in (await r.json())["msg"]
            r = await client.post("/api/goals/start", json={"steps": []})
            assert r.status == 409
            s = await (await client.get("/api/goals")).json()
            assert s["odometry"]["x"] == 0 and s["goal"]["state"] == "idle" and s["presets"]["turns"]
        finally:
            await client.close()
            backend.close()

    asyncio.run(main())
