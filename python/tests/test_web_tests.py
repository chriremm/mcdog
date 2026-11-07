"""Test settings of the web app: policy switching, PWM gains, recordings, JSONL test log."""
import asyncio
import json
import sys
import time

import numpy as np
import pytest

from mcdog.config import load_config
from mcdog.controller import Controller, Mode
from mcdog.policy import DeploySpec, ObsTerm, RobotObservation

aiohttp = pytest.importorskip("aiohttp")
from aiohttp.test_utils import TestClient, TestServer  # noqa: E402

from mcdog.emotes import EmoteLibrary  # noqa: E402
from mcdog.web.backend import DummyBackend  # noqa: E402
from mcdog.web.server import make_app  # noqa: E402
from mcdog.web.testing import TestBench  # noqa: E402

PRESETS = [{"name": "1 default", "kp": 3.64, "kd": 0.64, "backemf": 1.0},
           {"name": "4", "kp": 7.0, "kd": 1.3, "backemf": 1.0}]
# stands in for tools/actuator_test.py record: writes the .npz on SIGINT or when the time is up
FAKE_RECORDER = [sys.executable, "-c", """
import argparse, signal, sys, time
ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--seconds", type=float)
a = ap.parse_args()
def save(*_):
    open(a.out + ".npz", "wb").write(b"npz"); sys.exit(0)
signal.signal(signal.SIGINT, save)
time.sleep(a.seconds); save()
"""]


def spec(cfg):
    names = cfg.joint_names
    return DeploySpec(names, np.array([cfg.pose("stand")[n] for n in names], dtype=np.float32), 0.25,
                      [ObsTerm("joint_pos", 12), ObsTerm("actions", 12)], 0.02)


def test_controller_set_policy_only_while_idle():
    cfg = load_config()
    c = Controller(cfg)
    assert c.request("walk")[0] is False
    ok, _ = c.set_policy(spec(cfg), lambda x: np.zeros(12))
    assert ok and c.policy is not None
    c.request("stand")
    q = dict(cfg.pose("crouch"))
    t = 0.0
    while c.mode != Mode.STAND and t < 5:
        out = c.step(t, RobotObservation(np.zeros(3), np.eye(3), q, dict.fromkeys(q, 0.0), np.zeros(3)))
        q.update(out.targets or {})
        t += 0.02
    ok, msg = c.set_policy(None, None)
    assert not ok and "idle" in msg
    assert c.request("walk")[0]


def make_policies(root):
    for name in ("alpha", "beta", "recovery"):
        d = root / name
        d.mkdir(parents=True)
        (d / "deploy.yaml").write_text(f"task: T-{name}\ncontrol_dt: 0.02\nstiffness: 3.64\ndamping: 0.64\n"
                                       "observations:\n- {name: joint_pos, dim: 12}\n")
    (root / "current").symlink_to(root / "alpha")


def test_bench_lists_policies_and_moves_the_default(tmp_path):
    make_policies(tmp_path / "pol")
    b = TestBench(tmp_path / "pol", tmp_path / "logs", presets=PRESETS)
    assert [p["name"] for p in b.policies()] == ["alpha", "beta"]   # current / recovery are not offered
    assert b.policies()[0]["uses_imu"] is False and b.default_policy() == "alpha"
    b.set_default("beta")
    assert b.default_policy() == "beta" and b.resolve("../etc") is None
    assert b.preset_of({"kp": 7.0, "kd": 1.3, "backemf": 1.0}) == "4"
    assert b.preset_of({"kp": 7.1, "kd": 1.3, "backemf": 1.0}) is None
    v1 = TestBench(tmp_path / "pol", tmp_path / "logs",
                   presets=[*PRESETS, {**PRESETS[0], "name": "v1", "backemf": 0.0}])
    assert v1.preset_of({"kp": 3.64, "kd": 0.64, "backemf": 0.0}) == "v1"   # same kp / kd, other controller
    assert v1.preset_of({"kp": 3.64, "kd": 0.64, "backemf": 1.0}) == "1 default"


def test_bench_recording_stops_with_sigint_and_logs(tmp_path):
    b = TestBench(tmp_path / "pol", tmp_path / "logs", recorder=FAKE_RECORDER)
    b.update_context(policy="/p/alpha/deploy.yaml", gains={"kp": 3.64, "kd": 0.64, "backemf": 1.0}, mode="idle")
    ok, msg = b.start_recording(60, note="walk backward")
    assert ok and b.recording()
    assert not b.start_recording(60)[0]
    b.log("note", text="shakes")
    time.sleep(0.5)   # the recorder needs a moment for its SIGINT handler
    ok, msg = b.stop_recording()
    assert ok and "saved" in msg and b.recording() is None
    log = [json.loads(line) for line in b.log_path.read_text().splitlines()]
    assert [e["event"] for e in log] == ["record_start", "note", "record_stop"]
    assert log[0]["text"] == "walk backward" and log[0]["policy"] == "/p/alpha/deploy.yaml"
    assert log[1]["recording"] == log[0]["file"] == log[2]["file"] and log[2]["bytes"] > 0


def run(coro):
    return asyncio.run(coro)


def test_web_tests_api(tmp_path):
    async def main():
        cfg = load_config()
        make_policies(tmp_path / "pol")
        backend = DummyBackend(cfg)
        bench = TestBench(tmp_path / "pol", tmp_path / "logs", recorder=FAKE_RECORDER, presets=PRESETS)
        app = make_app(backend, cfg, library=EmoteLibrary(cfg, user_dir=tmp_path / "emotes"), bench=bench)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            for path in ("/", "/static/app.js"):   # copied onto the robot: phones must not keep an old app
                assert (await client.get(path)).headers["Cache-Control"] == "no-cache"
            s = await (await client.get("/api/tests")).json()
            assert [p["name"] for p in s["policies"]] == ["alpha", "beta"] and s["preset"] is None
            assert s["gains"] == s["gain_defaults"] == {"kp": 4.4, "kd": 0.77, "backemf": 1.0}   # control.pwm
            r = await client.post("/api/tests/gains", json={"preset": "1 default"})
            assert (await r.json())["state"]["preset"] == "1 default"
            r = await client.post("/api/tests/policy", json={"name": "beta", "keep": True})
            assert r.status == 200 and (await r.json())["state"]["current"] == "beta"
            assert bench.default_policy() == "beta"
            trained = (await r.json())["state"]["trained"]   # from beta's deploy.yaml
            assert trained == {"kp": 3.64, "kd": 0.64, "source": "beta"}
            r = await client.post("/api/tests/gains", json={"kp": 20})
            assert r.status == 409 and "outside" in (await r.json())["msg"]
            r = await client.post("/api/tests/gains", json={"preset": "4"})
            assert r.status == 200 and (await r.json())["state"]["preset"] == "4"
            r = await client.post("/api/tests/gains", json={"reset": True})
            assert (await r.json())["state"]["gains"]["kp"] == 4.4
            r = await client.post("/api/tests/gains", json={"preset": "4"})
            r = await client.post("/api/tests/record", json={"action": "start", "seconds": 30, "note": "n1"})
            assert r.status == 200
            await client.post("/api/tests/note", json={"text": "shakes when walking backward"})
            await asyncio.sleep(0.5)
            await backend_stand(client)
            r = await client.post("/api/tests/policy", json={"name": "alpha"})
            assert r.status == 409 and "idle" in (await r.json())["msg"]
            r = await client.post("/api/tests/record", json={"action": "stop"})
            assert r.status == 200
            await asyncio.sleep(0.3)
        finally:
            await client.close()
            backend.close()
        log = [json.loads(line) for line in bench.log_path.read_text().splitlines()]
        events = [e["event"] for e in log]
        for ev in ("set_policy", "policy", "set_gains", "gains", "record_start", "note", "mode", "record_stop"):
            assert ev in events, ev
        refused = [e for e in log if e["event"] == "set_gains" and e["ok"] is False]
        assert refused and refused[0]["requested"] == {"kp": 20.0}
        note = next(e for e in log if e["event"] == "note")
        assert note["preset"] == "4" and note["recording"] and note["policy"].endswith("beta/deploy.yaml")

    run(main())


async def backend_stand(client):
    await client.post("/api/mode/stand")
    for _ in range(50):
        if (await (await client.get("/api/tests")).json())["mode"] != "idle":
            return
        await asyncio.sleep(0.05)


def test_failed_estop_is_reported_as_such(tmp_path):
    class Hung(DummyBackend):
        def estop(self, on):
            return False, "E-STOP: no answer from servo_bridge"

    async def main():
        cfg = load_config()
        backend = Hung(cfg)
        app = make_app(backend, cfg, library=EmoteLibrary(cfg, user_dir=tmp_path / "emotes"),
                       bench=TestBench(tmp_path / "pol", tmp_path / "logs"))
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            ws = await client.ws_connect("/ws")
            await ws.send_json({"t": "estop", "on": True})
            while (m := await ws.receive_json(timeout=3))["t"] != "reply":
                pass
            assert m == {"t": "reply", "ok": False, "msg": "E-STOP: no answer from servo_bridge", "kind": "estop",
                         "on": True}
            await ws.close()
        finally:
            await client.close()
            backend.close()

    run(main())
