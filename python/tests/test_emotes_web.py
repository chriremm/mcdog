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
    assert {"bow", "sit", "nod", "wave"} <= {e.name for e in emotes}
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
    assert c.request_emote("bow", e.poses(cfg), [1.0], [0.0])[0]
    step(t)
    assert c.mode == Mode.EMOTE and c.emote_name == "bow"
    deepest = 0.0
    while c.mode == Mode.EMOTE and t < 15:
        step(t)
        deepest = max(deepest, q["LF_HFE"])
        t += 0.02
    assert c.mode == Mode.STAND and math.isclose(deepest, math.radians(63), abs_tol=0.01)
    assert c.request_emote("bow", e.poses(cfg), [1.0])[0]  # allowed again from stand
    c.request("stop")
    step(t)
    assert c.mode == Mode.IDLE and c.request_emote("bow", e.poses(cfg), [1.0])[0] is False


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
