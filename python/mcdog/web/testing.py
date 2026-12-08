"""Test settings of the web app: walking policy, PWM gains, recordings and a test log.

Policies:   <policies_dir>/*/deploy.yaml (~/policies on the robot), <policies_dir>/current is the
            symlink mcdog.service starts with. Switching (idle only) loads the policy at runtime;
            "keep after restart" also points the symlink at it.
Recording:  tools/actuator_test.py record --out <log_dir>/web_<time> --seconds N, stopped with
            SIGINT (it keeps its data).
Test log:   <log_dir>/web_tests.jsonl, one JSON object per line. Every line carries the context
            (policy, gains, mode, recording) so a later analysis needs nothing else:
              {"time": "2026-11-07T21:03:12.411+01:00", "event": "gains" | "policy" | "mode" |
               "record_start" | "record_stop" | "note" | "estop", "policy": "...deploy.yaml",
               "gains": {"kp":..,"kd":..,"backemf":..}, "preset": "name" | null, "mode": "idle",
               "recording": "web_...npz" | null,
               ...event fields (text, file, seconds, ok, msg, from/to)}
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import yaml

# what servo_bridge accepts (GAIN_PARAMS there); the defaults come from control.pwm (gain_defaults)
GAINS = {
    "kp": {"param": "pwm_kp", "min": 0.5, "max": 12.0, "step": 0.01, "unit": "N·m/rad"},
    "kd": {"param": "pwm_kd", "min": 0.0, "max": 2.5, "step": 0.01, "unit": "N·m·s/rad"},
    "backemf": {"param": "pwm_backemf", "min": 0.0, "max": 1.0, "step": 0.05, "unit": ""},
}
TRAINED_SPREAD = 0.2   # policies trained with kp, kd randomised +-20 % around their stiffness / damping
KP_OSCILLATES = 5.5    # above: kp 7 / kd 1.3 already ran into an 8-9 Hz HAA limit cycle (gain sweep 2026-11-07)


def gain_defaults(raw: dict) -> dict[str, float]:
    """control.pwm kp / kd / backemf: what servo_bridge starts with."""
    pw = (raw.get("control") or {}).get("pwm") or {}
    return {"kp": float(pw.get("kp", 4.4)), "kd": float(pw.get("kd", 0.77)), "backemf": float(pw.get("backemf", 1.0))}


def trained_gains(raw: dict, policy: dict | None = None) -> dict:
    """Training centre of kp / kd: the policy's deploy.yaml (stiffness / damping), else actuator."""
    if policy and policy.get("stiffness") is not None and policy.get("damping") is not None:
        return {"kp": float(policy["stiffness"]), "kd": float(policy["damping"]), "source": policy["name"]}
    act = raw.get("actuator") or {}
    return {"kp": float(act.get("stiffness", 4.4)), "kd": float(act.get("damping", 0.77)), "source": "actuator"}
RECORDER = Path(__file__).resolve().parents[3] / "tools" / "actuator_test.py"


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def policy_info(deploy: Path) -> dict:
    info = {"name": deploy.parent.name, "path": str(deploy)}
    try:
        d = yaml.safe_load(deploy.read_text()) or {}
        obs = [o.get("name") if isinstance(o, dict) else str(o) for o in d.get("observations") or []]
        info.update(task=d.get("task"), control_dt=d.get("control_dt"), stiffness=d.get("stiffness"),
                    damping=d.get("damping"), command_ranges=d.get("command_ranges"),
                    uses_imu=any(n in ("base_ang_vel", "projected_gravity") for n in obs) if obs else None,
                    modified=datetime.fromtimestamp(deploy.stat().st_mtime).astimezone().isoformat(timespec="seconds"))
    except (OSError, yaml.YAMLError) as e:
        info["error"] = str(e)
    return info


class TestBench:
    """Policies on disk, the recorder process and the JSONL test log (backend independent)."""

    __test__ = False   # not a pytest class

    def __init__(self, policies_dir: str | Path = "~/policies", log_dir: str | Path = "~/act_tests",
                 recorder: list[str] | None = None, skip: tuple[str, ...] = ("current", "recovery", "fallback"),
                 presets: list[dict] | None = None):
        self.policies_dir = Path(policies_dir).expanduser()
        self.log_dir = Path(log_dir).expanduser()
        self.log_path = self.log_dir / "web_tests.jsonl"
        self.recorder = recorder or [sys.executable, str(RECORDER), "record"]
        self.skip = skip
        # gain sets to try one by one (config control.pwm.presets: [{name, kp, kd, backemf}])
        self.presets = [{"name": str(p["name"]), **{k: float(p[k]) for k in GAINS}} for p in presets or []]
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.rec_file: Path | None = None
        self.rec_started = 0.0
        self.rec_seconds = 0.0
        self.context: dict = {"policy": None, "gains": None, "mode": None}

    # ---------------------------------------------------------------- policies
    def policies(self) -> list[dict]:
        if not self.policies_dir.is_dir():
            return []
        out = [policy_info(d / "deploy.yaml") for d in sorted(self.policies_dir.iterdir())
               if d.name not in self.skip and not d.is_symlink() and (d / "deploy.yaml").is_file()]
        return out

    def resolve(self, name: str) -> Path | None:
        """deploy.yaml of a policy directory name (only directories inside policies_dir)."""
        for p in self.policies():
            if p["name"] == name:
                return Path(p["path"])
        return None

    def default_policy(self) -> str | None:
        cur = self.policies_dir / "current"
        return cur.resolve().name if cur.is_symlink() else None

    def set_default(self, name: str) -> None:
        """Point <policies_dir>/current at the policy (atomic rename), used at the next start."""
        tmp = self.policies_dir / ".current.tmp"
        if tmp.is_symlink() or tmp.exists():
            tmp.unlink()
        tmp.symlink_to(self.policies_dir / name)
        os.replace(tmp, self.policies_dir / "current")

    # ---------------------------------------------------------------- recording
    def recording(self) -> dict | None:
        with self.lock:
            if self.proc is None:
                return None
            if self.proc.poll() is None:
                return {"file": self.rec_file.name, "elapsed": round(time.monotonic() - self.rec_started, 1),
                        "seconds": self.rec_seconds}
            done = self._finished("ended")   # ran out (--seconds) or failed
        self.log("record_stop", **done)
        return None

    def start_recording(self, seconds: float, note: str = "") -> tuple[bool, str]:
        if self.recording():
            return False, f"already recording {self.rec_file.name}"
        seconds = max(5.0, min(3600.0, float(seconds)))
        self.log_dir.mkdir(parents=True, exist_ok=True)
        stem = self.log_dir / f"web_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
        try:
            log = open(stem.with_suffix(".log"), "w")  # noqa: SIM115 - the child writes into it
            proc = subprocess.Popen([*self.recorder, "--out", str(stem), "--seconds", f"{seconds:g}"],
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            log.close()
        except OSError as e:
            return False, f"recorder did not start: {e}"
        with self.lock:
            self.proc, self.rec_file = proc, stem.with_suffix(".npz")
            self.rec_started, self.rec_seconds = time.monotonic(), seconds
        self.log("record_start", file=self.rec_file.name, seconds=seconds, text=note or None,
                 command=" ".join(proc.args))
        return True, f"recording {self.rec_file.name} ({seconds:g} s max)"

    def stop_recording(self, timeout: float = 60.0) -> tuple[bool, str]:   # merging a long one takes s
        with self.lock:
            proc = self.proc
        if proc is None:
            return False, "not recording"
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)   # the recorder saves on SIGINT
            try:
                proc.wait(timeout)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(3.0)
        with self.lock:
            if self.proc is not proc:   # recording() saw it end meanwhile and logged it
                return True, "recording ended"
            done = self._finished("stopped")
        self.log("record_stop", **done)
        return (True, f"saved {done['file']}") if done["bytes"] else (False, f"{done['file']} not written, see .log")

    def _finished(self, how: str) -> dict:   # holds self.lock
        f, rc = self.rec_file, self.proc.returncode
        self.proc = self.rec_file = None
        return {"file": f.name, "how": how, "returncode": rc, "bytes": f.stat().st_size if f.exists() else 0,
                "_recording": f.name}

    def preset(self, name: str) -> dict | None:
        return next((p for p in self.presets if p["name"] == name), None)

    def preset_of(self, gains: dict | None) -> str | None:
        """Name of the preset these gains are (None: set by hand)."""
        for p in self.presets if gains else []:
            if all(abs(float(gains.get(k, -1)) - p[k]) < 1e-6 for k in GAINS):
                return p["name"]
        return None

    # ---------------------------------------------------------------- log
    def update_context(self, **kw) -> list[tuple[str, object, object]]:
        """New policy / gains / mode; returns the changes (key, old, new)."""
        changes = []
        for k, v in kw.items():
            if v is not None and self.context.get(k) != v:
                changes.append((k, self.context.get(k), v))
                self.context[k] = v
        return changes

    def log(self, event: str, **fields) -> dict:
        rec = fields.pop("_recording", None)
        if rec is None:
            with self.lock:
                rec = self.rec_file.name if self.rec_file and self.proc else None
        entry = {"time": now_iso(), "event": event, **self.context, "preset": self.preset_of(self.context["gains"]),
                 "recording": rec,
                 **{k: v for k, v in fields.items() if v is not None}}
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with self.lock, open(self.log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")
        return entry

    def tail(self, n: int = 30) -> list[dict]:
        try:
            with open(self.log_path, "rb") as f:   # only the end: the log grows over many sessions
                f.seek(max(0, f.seek(0, os.SEEK_END) - 256 * n))
                lines = f.read().decode(errors="replace").splitlines()[-n:]
        except OSError:
            return []
        out = []
        for line in lines:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        return out

    def close(self) -> None:
        if self.proc is not None:
            self.stop_recording()
