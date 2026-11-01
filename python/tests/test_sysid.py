import numpy as np
import pytest

from mcdog.sysid import SIGNALS, ServoModel, fit_model, frequency_response, generate, step_metrics
from mcdog.sysid.recording import Recording, median_filter


@pytest.mark.parametrize("name", sorted(SIGNALS))
def test_signals_bounded_and_start_at_zero(name):
    t, y = generate(name, duration=6.0, rate=200, amplitude=0.2, velocity=1.0)
    assert len(t) == len(y) == 1200
    assert np.all(np.isfinite(y))
    assert np.abs(y).max() <= 0.2 + 1e-9
    if name not in ("step", "staircase"):
        assert abs(y[0]) < 1e-6 and abs(y[-1]) < 0.02  # faded in and out


def test_chirp_frequency_increases():
    t, y = generate("chirp", 10.0, 1000, amplitude=1.0, f0=1.0, f1=10.0, ramp=0.0)
    zc = np.nonzero(np.diff(np.sign(y)))[0]
    early, late = np.diff(t[zc[:5]]).mean(), np.diff(t[zc[-5:]]).mean()
    assert late < early / 5


def synthetic(model, signal="prbs", duration=6.0, **kw):
    t, off = generate(signal, duration, 200, **kw)
    q_cmd = 0.3 + off
    q, dq, tau = model.simulate(t, q_cmd, q0=0.3)
    n = len(t)
    return Recording(t, q_cmd, q, dq, tau, np.full(n, 12.0), np.full(n, 30.0), meta={"signal": signal, "joint": "X"})


def test_model_step_response_is_sane():
    m = ServoModel(kp=8.0, kd=0.25, inertia=0.004, delay=0.01)
    rec = synthetic(m, "step", 2.0, amplitude=0.2)
    s = step_metrics(rec)
    assert 0.005 < s["dead_time"] < 0.05
    assert 0.9 < s["final"] < 1.05


def test_torque_saturation_respected():
    m = ServoModel(kp=50.0, stall=1.0)
    rec = synthetic(m, "step", 1.0, amplitude=1.0)
    assert np.abs(rec.tau).max() <= 1.0 + 1e-9


def test_fit_recovers_parameters():
    true = ServoModel(kp=10.0, kd=0.3, inertia=0.005, friction=0.03, delay=0.012)
    recs = [synthetic(true, "prbs", 5.0, amplitude=0.15), synthetic(true, "multisine", 5.0, amplitude=0.15)]
    init = ServoModel(kp=5.0, kd=0.5, inertia=0.01, friction=0.01, delay=0.02)
    fit, rep = fit_model(recs, init, iters=300)
    assert rep["rms_after_deg"] < 0.2 < rep["rms_before_deg"]
    assert abs(fit.kp - true.kp) / true.kp < 0.25
    assert abs(fit.delay - true.delay) < 0.006


def test_frequency_response_of_known_model():
    m = ServoModel(kp=10.0, kd=0.3, inertia=0.005, delay=0.01)
    rec = synthetic(m, "chirp", 30.0, amplitude=0.05, f0=0.2, f1=20.0)
    fr = frequency_response(rec, f_min=0.3, f_max=15.0)
    assert abs(fr.gain_db[0]) < 1.0              # unity gain at low frequency
    assert fr.bandwidth() is not None and 1.0 < fr.bandwidth() < 15.0
    assert np.all(np.diff(fr.phase[fr.coherence > 0.9]) < 5)  # phase lag grows


def test_recording_roundtrip(tmp_path):
    rec = synthetic(ServoModel(), "sine", 1.0, amplitude=0.1, f0=2.0)
    p = rec.save(tmp_path / "x.csv")
    r2 = Recording.load(p)
    assert np.allclose(r2.q, rec.q, atol=1e-5) and r2.meta["signal"] == "sine"


def test_temperature_glitches_are_filtered():
    T = np.full(200, 31.0)
    T[[20, 21, 90, 150]] = [150, 82, 128, 67]  # isolated glitches as seen on the RH leg
    T[180:] = 33.0
    f = median_filter(T)
    assert f.max() == 33.0 and f[0] == 31.0 and len(f) == len(T)


def test_record_stops_on_sustained_temperature_only(tmp_path):
    from mcdog.config import load_config
    from mcdog.servo.bus import ServoBus
    from mcdog.servo.robot import Robot
    from mcdog.servo.virtual import VirtualSerial, VirtualServo
    from mcdog.sysid.recording import record

    cfg = load_config(calibration=tmp_path / "none.yaml")
    cfg.restrict([3])
    servo = VirtualServo(3)
    robot = Robot(cfg, ServoBus(VirtualSerial([servo]), timeout=0.01))
    rec = record(robot, "LF_KFE", "step", 0.3, 100.0, q0=-0.5, settle=0.05, amplitude=0.1)
    assert "stopped" not in rec.meta and len(rec.t) == 30
    servo.temperature = cfg.safety["max_temperature"] + 5
    rec = record(robot, "LF_KFE", "step", 0.3, 100.0, q0=-0.5, settle=0.05, amplitude=0.1)
    assert rec.meta["stopped"].startswith("temperature") and len(rec.t) == 9


def test_live_temperature_filter_ignores_glitch_bursts():
    from mcdog.servo.temperature import TemperatureFilter

    f = TemperatureFilter(9)
    readings = [31, 31, 150, 82, 31, 31, 31, 128, 31, 31, 31]  # bursts as seen on the RH leg
    out = [f.update(np.array([t, 30.0]))[0] for t in readings]
    assert f.full and max(out[4:]) == 31.0
    for _ in range(9):  # a real rise comes through after half the window
        last = f.update(np.array([75.0, 30.0]))
    assert last[0] == 75.0 and last[1] == 30.0
