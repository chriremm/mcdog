"""tools/walk_analysis.py and the parts of tools/actuator_test.py record (no robot, no ROS)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import actuator_test as at  # noqa: E402
import walk_analysis as wa  # noqa: E402

LAG = 0.03  # s, the leg behind the target


def _recording(dur: float = 12.0, rate: float = 220.0, policy_order: bool = False):
    """A fake walk: stand 4 s, walk forward 4 s, turn 4 s; the leg follows the target LAG s late."""
    t = np.arange(0, dur, 1 / rate)
    t0 = 1.8e9
    act = np.zeros((len(t), 63))
    act[:, 0], act[:, 1], act[:, 2] = t0 + t + 0.002, t, 11.5
    for j in range(12):
        qt = 0.3 * np.sin(2 * np.pi * 2.0 * t + j)
        q = 0.3 * np.sin(2 * np.pi * 2.0 * (t - LAG) + j)
        b = 3 + 5 * j
        act[:, b], act[:, b + 1], act[:, b + 2] = qt, q, np.gradient(q, t)
        act[:, b + 3] = np.clip(2 * (qt - q), -0.9, 0.9)
    tc = np.arange(0, dur, 0.02)
    cmd = np.zeros((len(tc), 13))
    cmd[:, 0] = t0 + tc
    for j in range(12):
        cmd[:, 1 + j] = 0.3 * np.sin(2 * np.pi * 2.0 * tc + j)
    if policy_order:  # an old recording: the walk messages in the policy's order
        w = tc >= 4.0
        cmd[w, 1:] = cmd[w, 1:][:, wa.POLICY_ORDER]
    vel = np.array([[t0 + 0.0, 0, 0, 0], [t0 + 4.0, 0.3, 0, 0], [t0 + 8.0, 0, 0, 1.0]])
    events = np.array([[t0, "stand"], [t0 + 4.0, "walk"], [t0 + 1, "policy main"]], dtype=object)
    imu = np.zeros((len(tc), 11))
    imu[:, 0], imu[:, 4] = t0 + tc, 1.0
    return {"act": act, "cmd": cmd, "cmd_vel": vel, "imu": imu, "events": events}


def test_merge_parts(tmp_path):
    parts = tmp_path / "rec.parts"
    parts.mkdir()
    rec = _recording()
    half = len(rec["act"]) // 2
    np.savez(parts / "0000.npz", act=rec["act"][:half], events=rec["events"][:1], cmd_names=np.array(at.JOINTS))
    np.savez(
        parts / "0001.npz", act=rec["act"][half:], cmd=rec["cmd"], events=rec["events"], cmd_names=np.array(at.JOINTS)
    )
    np.savez(parts / "0002.tmp.npz", act=np.zeros((3, 63)))  # a part the kill cut short: ignored
    out = at.merge(parts)
    assert out == tmp_path / "rec.npz" and not parts.exists()
    d = np.load(out, allow_pickle=True)
    assert np.array_equal(d["act"], rec["act"]) and len(d["cmd"]) == len(rec["cmd"])
    assert d["imu"].shape == (0, 11) and len(d["events"]) == 3


def test_analysis_finds_phases_and_lag(tmp_path):
    p = tmp_path / "walk.npz"
    np.savez(p, cmd_names=np.array(at.JOINTS), **_recording())
    g = wa.resample(wa.load(p))
    res = wa.analyse(g, 0.9)
    assert set(res["phases"]) == {"stand", "walk", "turn"}
    for ph in ("walk", "turn"):
        for v in res["phases"][ph]["joints"].values():
            assert abs(v["target_actual"]["lag_ms"] - LAG * 1e3) <= 10
            assert v["policy_target"]["rms_deg"] < 0.5  # the target is the policy's command here
            assert v["target_actual"]["rms_shifted_deg"] < 0.5
    html = wa.report(g, res, wa.load(p), 0.9)
    assert "<svg" in html and "turn" in html


def test_old_recording_command_order_is_guessed(tmp_path):
    p = tmp_path / "old.npz"
    np.savez(p, **_recording(policy_order=True))  # no cmd_names
    res = wa.analyse(wa.resample(wa.load(p)), 0.9)
    for v in res["phases"]["walk"]["joints"].values():
        assert v["policy_target"]["rms_deg"] < 0.5
