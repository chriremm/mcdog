"""Emote library, the controller's emote mode and the web server (dummy backend)."""
import asyncio
import math

import numpy as np
import pytest

from mcdog.config import load_config
from mcdog.controller import Controller, Mode
from mcdog.emotes import Emote, EmoteError, EmoteLibrary
from mcdog.policy import RobotObservation

aiohttp = pytest.importorskip("aiohttp")
from aiohttp.test_utils import TestClient, TestServer  # noqa: E402

from mcdog.web.backend import Backend, DummyBackend  # noqa: E402
from mcdog.web.server import make_app  # noqa: E402


def lib(tmp_path):
    return EmoteLibrary(load_config(), user_dir=tmp_path / "emotes")


# ----------------------------------------------------------------------------- emotes
def test_builtin_emotes_are_valid(tmp_path):
    cfg = load_config()
    emotes = lib(tmp_path).all()
    assert {"bow", "sit", "nod", "wave", "pee", "circle"} <= {e.name for e in emotes}
    for e in emotes:
        e.validate(cfg)


def test_partial_pose_keeps_stand_and_full_name_wins():
    cfg = load_config()
    e = Emote("x", [Emote.from_dict({"keyframes": [{"pose_deg": {"HFE": 50, "LF_HFE": 60}}]}).keyframes[0]])
    pose = e.poses(cfg)[0]
    assert math.isclose(pose["LF_HFE"], math.radians(60)) and math.isclose(pose["RH_HFE"], math.radians(50))
    assert pose["LF_KFE"] == cfg.pose("stand")["LF_KFE"]


def test_save_validate_delete(tmp_path):
    lb = lib(tmp_path)
    good = Emote.from_dict({"name": "mine", "keyframes": [{"duration": 0.5, "pose_deg": {"KFE": -90}}]})
    lb.save(good)
    assert "mine" in lb.names() and not lb.get("mine").builtin
    for bad in ({"name": "Bad Name", "keyframes": [{"pose_deg": {}}]},
                {"name": "far", "keyframes": [{"pose_deg": {"HAA": 170}}]},
                {"name": "slow", "keyframes": [{"duration": 60, "pose_deg": {}}]},
                {"name": "nojoint", "keyframes": [{"pose_deg": {"TAIL": 3}}]}):
        with pytest.raises(EmoteError):
            lb.save(Emote.from_dict(bad))
    with pytest.raises(EmoteError):
        lb.delete("bow")  # built-in
    lb.delete("mine")
    assert "mine" not in lb.names()


# ----------------------------------------------------------------------------- controller
def test_controller_plays_emote_and_returns_to_stand(tmp_path):
    cfg = load_config()
    c = Controller(cfg)
    q = dict(cfg.pose("crouch"))

    def step(t):
        out = c.step(t, RobotObservation(np.zeros(3), np.eye(3), q, dict.fromkeys(q, 0.0), np.zeros(3)))
        if out.targets:
            q.update(out.targets)
        return out

    c.request("stand")
    t = 0.0
    while c.mode != Mode.STAND and t < 5:
        step(t)
        t += 0.02
    e = lib(tmp_path).get("bow")
    durations, holds = [f.duration for f in e.keyframes], [f.hold for f in e.keyframes]
    assert c.request_emote("bow", e.poses(cfg), durations, holds)[0]
    step(t)
    assert c.mode == Mode.EMOTE and c.emote_name == "bow"
    deepest = 0.0
    while c.mode == Mode.EMOTE and t < 15:
        step(t)
        deepest = max(deepest, q["LF_HFE"])
        t += 0.02
    assert c.mode == Mode.STAND and math.isclose(deepest, math.radians(70), abs_tol=0.01)
    assert c.request_emote("bow", e.poses(cfg), durations)[0]  # allowed again from stand
    c.request("stop")
    step(t)
    assert c.mode == Mode.IDLE and c.request_emote("bow", e.poses(cfg), durations)[0] is False


# ----------------------------------------------------------------------------- web server
class RecordingBackend(DummyBackend):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.velocities = []

    def set_velocity(self, vx, vy, wz):
        self.velocities.append((vx, vy, wz))
        super().set_velocity(vx, vy, wz)


def run(coro):
    return asyncio.run(coro)


async def _client(tmp_path, backend: Backend):
    cfg = load_config()
    app = make_app(backend, cfg, library=EmoteLibrary(cfg, user_dir=tmp_path / "emotes"))
    client = TestClient(TestServer(app))
    await client.start_server()
    return client


def test_web_api_modes_and_emotes(tmp_path):
    async def main():
        backend = DummyBackend(load_config())
        c = await _client(tmp_path, backend)
        try:
            cfgj = await (await c.get("/api/config")).json()
            assert len(cfgj["joints"]) == 12 and cfgj["ranges"]["lin_vel_x"] == [-0.3, 0.4]
            assert (await c.post("/api/mode/stand")).status == 200
            assert (await c.post("/api/mode/fly")).status == 400
            await asyncio.sleep(3.5)  # dummy stands up
            assert backend.status()["mode"] == "stand"
            r = await c.post("/api/emotes/nod/play")
            assert r.status == 200 and backend.status()["mode"] in ("stand", "emote:nod")
            pose = (await (await c.get("/api/pose")).json())["pose_deg"]
            body = {"keyframes": [{"duration": 0.5, "pose_deg": pose}]}
            r = await c.put("/api/emotes/recorded", json=body)
            assert r.status == 200, await r.text()
            names = [e["name"] for e in await (await c.get("/api/emotes")).json()]
            assert "recorded" in names
            assert (await c.put("/api/emotes/BAD NAME", json=body)).status == 400
        finally:
            await c.close()
            backend.close()

    run(main())


def test_web_deadman_and_single_driver(tmp_path):
    async def main():
        backend = RecordingBackend(load_config())
        c = await _client(tmp_path, backend)
        try:
            a = await c.ws_connect("/ws")
            b = await c.ws_connect("/ws")
            await a.send_json({"t": "joy", "x": 1.0, "y": 0, "r": 0, "speed": 0.5})
            await asyncio.sleep(0.05)
            assert backend.velocities[-1] == pytest.approx((0.2, 0.0, 0.0))   # 0.4 m/s * 50 %
            await b.send_json({"t": "joy", "x": -1.0, "y": 0, "r": 0, "speed": 1.0})  # a drives: ignored
            await asyncio.sleep(0.05)
            assert backend.velocities[-1] == pytest.approx((0.2, 0.0, 0.0))
            await asyncio.sleep(0.5)  # a goes quiet: deadman -> zero
            assert backend.velocities[-1] == (0.0, 0.0, 0.0)
            await b.send_json({"t": "mode", "mode": "stop"})                    # stop works from anyone
            reply = await b.receive_json(timeout=2)
            while reply.get("t") != "reply":
                reply = await b.receive_json(timeout=2)
            assert reply["ok"]
            await a.close()
            await b.close()
        finally:
            await c.close()
            backend.close()

    run(main())


# ----------------------------------------------------------------------------- pose mode
def test_controller_pose_mode_rate_limited_and_clamped():
    cfg = load_config()
    c = Controller(cfg, pose_rate=1.0)
    q = dict(cfg.pose("crouch"))

    def step(t):
        out = c.step(t, RobotObservation(np.zeros(3), np.eye(3), q, dict.fromkeys(q, 0.0), np.zeros(3)))
        if out.targets:
            q.update(out.targets)
        return out

    assert c.request_pose({"LF_HFE": 1.0})[0] is False   # not from idle
    c.request("stand")
    t = 0.0
    while c.mode != Mode.STAND and t < 5:
        step(t)
        t += 0.02
    start = q["LF_HFE"]
    ok, _ = c.request_pose({"LF_HFE": start + 0.5, "LF_HAA": 10.0})   # HAA far beyond its limit
    assert ok
    step(t)
    assert c.mode == Mode.POSE
    t += 0.1
    step(t)
    assert q["LF_HFE"] - start == pytest.approx(0.12, abs=1e-6)         # 1 rad/s * (0.02 + 0.1) s
    for _ in range(100):
        t += 0.02
        step(t)
    assert q["LF_HFE"] == pytest.approx(start + 0.5)
    assert q["LF_HAA"] == pytest.approx(cfg.joint("LF_HAA").upper)      # clamped
    assert c.request_pose({"TAIL": 1.0})[0] is False
    c.request("stand")                                                  # ends pose mode
    while c.mode != Mode.STAND and t < 20:
        t += 0.02
        step(t)
    assert q["LF_HFE"] == pytest.approx(cfg.pose("stand")["LF_HFE"], abs=1e-3)


def test_web_model_and_pose_over_websocket(tmp_path):
    async def main():
        backend = DummyBackend(load_config())
        c = await _client(tmp_path, backend)
        try:
            m = await (await c.get("/api/model")).json()
            assert set(m["legs"]) == {"LF", "RF", "LH", "RH"} and len(m["legs"]["LF"]) == 4
            assert "LF_HFE" in m["stand_deg"]
            ws = await c.ws_connect("/ws")
            await ws.send_json({"t": "pose", "pose_deg": {"LF_HFE": 60}})       # not standing yet
            reply = await ws.receive_json(timeout=2)
            while reply.get("t") != "reply":
                reply = await ws.receive_json(timeout=2)
            assert reply["ok"] is False
            await c.post("/api/mode/stand")
            await asyncio.sleep(3.5)
            await ws.send_json({"t": "pose", "pose_deg": {"LF_HFE": 60}})
            await asyncio.sleep(1.0)
            assert backend.status()["mode"] == "pose"
            status = await ws.receive_json(timeout=2)
            while status.get("t") != "status":
                status = await ws.receive_json(timeout=2)
            assert "joints_deg" in status and "temperatures" in status
            await ws.close()
        finally:
            await c.close()
            backend.close()

    run(main())


# ----------------------------------------------------------------------------- e-stop, get up
def test_web_estop_latches_until_released(tmp_path):
    async def main():
        backend = DummyBackend(load_config())
        c = await _client(tmp_path, backend)
        try:
            assert (await c.post("/api/mode/stand")).status == 200
            ws = await c.ws_connect("/ws")
            await ws.send_json({"t": "estop", "on": True})
            reply = await ws.receive_json(timeout=2)
            while reply.get("t") != "reply":
                reply = await ws.receive_json(timeout=2)
            assert reply["ok"] and backend.estop_active()
            await asyncio.sleep(0.1)
            assert backend.status()["mode"] == "idle"
            assert (await c.post("/api/mode/stand")).status == 409            # refused while latched
            assert (await c.post("/api/emotes/nod/play")).status == 409
            status = await ws.receive_json(timeout=2)
            while status.get("t") != "status":
                status = await ws.receive_json(timeout=2)
            assert status["estop"] is True
            assert (await c.post("/api/estop/off")).status == 200
            assert not backend.estop_active()
            assert (await c.post("/api/mode/stand")).status == 200
            assert (await c.post("/api/estop/maybe")).status == 400
            await ws.close()
        finally:
            await c.close()
            backend.close()

    run(main())


def test_web_recover_mode_is_routed(tmp_path):
    async def main():
        backend = DummyBackend(load_config())
        c = await _client(tmp_path, backend)
        try:
            r = await c.post("/api/mode/recover")   # dummy has no recovery policy: refused, not 400
            assert r.status == 409 and "recovery" in (await r.json())["msg"]
            assert "recover" in (await (await c.get("/api/config")).json())["modes"]
        finally:
            await c.close()
            backend.close()

    run(main())
