"""Camera service: one process owns the USB camera, serves it to the phone and records it for SLAM.

    mcdog-camera                       # on the robot (tools/systemd/mcdog-camera.service)
    mcdog-camera --fake                # without a camera: moving test picture (needs Pillow)

It runs apart from the robot stack (its own systemd unit, nice 10, not on the servo bridge's
CPU), so a slow phone, a full SD card or an unplugged camera never touches the control loop.
Nothing is decoded or re-encoded: the camera sends JPEG frames, they go out as they are.

HTTP (port ``camera.port``, 8081):
    GET  /stream.mjpg[?fps=N]   MJPEG for <img> (the web app's drive view), each part with X-Timestamp (capture
                                time, wall-clock ns) and X-Seq (frame number). Every client always gets
                                the newest frame, a slow phone skips frames instead of lagging behind
    GET  /snapshot.jpg          the newest frame
    GET  /status                JSON: device, size, fps (measured), clients, dropped frames, recording
    POST /record/start {"dir"}  write every frame to <dir>/mav0/cam0/data/<ns>.jpg + data.csv
    POST /record/stop           (EuRoC layout, the format ORB-SLAM3, OpenVINS tools and Kalibr read)

Timestamps: the kernel's capture time (CLOCK_MONOTONIC) shifted to wall-clock nanoseconds, the
same clock as the ROS stamps of /imu/data, so tools/slam_record.py can put both in one dataset.
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import queue
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .v4l2 import CameraError, Capture, Frame

log = logging.getLogger("mcdog.camera")

DEFAULTS = {
    "device": "auto",          # /dev/videoN, vendor:product of the USB camera, or auto (first camera)
    "width": 640,
    "height": 480,
    "fps": 90,                 # capture rate (everything is recorded at this rate)
    "stream_fps": 30,          # max. rate to the phone (?fps= overrides it, up to fps)
    "exposure_us": None,       # null = auto; e.g. 4000 = 4 ms fixed: less motion blur, darker
    "port": 8081,
    "record_dir": "~/slam_data",
    "rotate": 0,               # 0 | 180: how the camera is mounted (frames stay as the sensor sends them)
}
BOUNDARY = "mcdogframe"


def camera_config(raw: dict | None) -> dict:
    out = dict(DEFAULTS)
    out.update({k: v for k, v in (raw or {}).items() if k in DEFAULTS})
    return out


def wall_offset() -> float:
    """time.time() - time.monotonic(), taken as close together as possible."""
    best = None
    for _ in range(3):
        a = time.monotonic()
        w = time.time()
        b = time.monotonic()
        if best is None or b - a < best[0]:
            best = (b - a, w - (a + b) / 2)
    return best[1]


class FakeCapture:
    """A moving test picture instead of a camera (development, tests)."""

    def __init__(self, width: int = 320, height: int = 240, fps: float = 30, **_):
        from PIL import Image, ImageDraw  # only here: the robot does not need Pillow
        self.width, self.height, self.fps = width, height, float(fps)
        self.device, self.notes, self.seq, self.t_next = "fake", [], 0, 0.0
        self._img, self._draw = Image, ImageDraw

    def open(self) -> None:
        self.t_next = time.monotonic()

    def read(self, timeout: float = 1.0) -> Frame:
        self.t_next += 1.0 / self.fps
        time.sleep(max(0.0, self.t_next - time.monotonic()))
        img = self._img.new("RGB", (self.width, self.height), (30, 30, 40))
        d = self._draw.Draw(img)
        x = (self.seq * 4) % self.width
        d.rectangle([x, self.height // 3, x + 40, 2 * self.height // 3], fill=(240, 180, 40))
        d.text((8, 8), f"mcdog fake camera  #{self.seq}", fill=(255, 255, 255))
        out = io.BytesIO()
        img.save(out, "JPEG", quality=70)
        self.seq += 1
        return Frame(jpeg=out.getvalue(), stamp_mono=time.monotonic(), seq=self.seq)

    def close(self) -> None:
        pass


class Recorder:
    """Writes frames in a thread of its own; when the disk is too slow it drops frames (counted)
    instead of holding up the capture."""

    def __init__(self, root: Path):
        self.root = root
        self.dir = root / "mav0" / "cam0" / "data"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.csv = open(root / "mav0" / "cam0" / "data.csv", "a", buffering=1 << 16)  # noqa: SIM115
        if self.csv.tell() == 0:
            self.csv.write("#timestamp [ns],filename\n")
        self.q: queue.Queue = queue.Queue(maxsize=180)
        self.frames = self.dropped = self.bytes = 0
        self.started = time.time()
        self.thread = threading.Thread(target=self._run, name="recorder", daemon=True)
        self.thread.start()

    def put(self, stamp_ns: int, jpeg: bytes) -> None:
        try:
            self.q.put_nowait((stamp_ns, jpeg))
        except queue.Full:
            self.dropped += 1

    def _run(self) -> None:
        while True:
            item = self.q.get()
            if item is None:
                break
            ns, jpeg = item
            name = f"{ns}.jpg"
            with open(self.dir / name, "wb") as f:
                f.write(jpeg)
            self.csv.write(f"{ns},{name}\n")
            self.frames += 1
            self.bytes += len(jpeg)
        self.csv.close()

    def stop(self) -> dict:
        self.q.put(None)
        self.thread.join(timeout=30)
        return self.info()

    def info(self) -> dict:
        return {"dir": str(self.root), "frames": self.frames, "dropped": self.dropped,
                "mbytes": round(self.bytes / 1e6, 1), "seconds": round(time.time() - self.started, 1)}


class CameraService:
    def __init__(self, cfg: dict, fake: bool = False):
        self.cfg = cfg
        make = FakeCapture if fake else Capture
        self.cam = make(device=cfg["device"], width=cfg["width"], height=cfg["height"], fps=cfg["fps"],
                        exposure_us=cfg["exposure_us"])
        self.cond = threading.Condition()
        self.frame: Frame | None = None
        self.stamp_ns = 0
        self.count = 0                 # frames since start
        self.gaps = 0                  # frames the camera / driver dropped (sequence gaps)
        self.clients = 0
        self.error: str | None = None
        self.fps_meas = 0.0
        self.recorder: Recorder | None = None
        self.last_record: dict | None = None
        self.running = True

    # ---------------------------------------------------------------- capture
    def run_capture(self) -> None:
        backoff = 1.0
        while self.running:
            try:
                self.cam.open()
                log.info("camera %s %dx%d @ %g fps%s", self.cam.device, self.cam.width, self.cam.height,
                         self.cam.fps, (" (" + ", ".join(self.cam.notes) + ")") if self.cam.notes else "")
                self.error, backoff = None, 1.0
                self._loop()
            except (CameraError, OSError) as e:
                self.error = str(e)
                log.warning("camera: %s, again in %.0f s", e, backoff)
            finally:
                self.cam.close()
            if self.running:
                time.sleep(backoff)
                backoff = min(backoff * 2, 10.0)

    def _loop(self) -> None:
        offset, t_off = wall_offset(), time.monotonic()
        last_seq, n, t0 = None, 0, time.monotonic()
        while self.running:
            f = self.cam.read(timeout=2.0)
            if not f.jpeg:
                continue
            now = time.monotonic()
            if now - t_off > 5.0:                 # follow NTP adjustments of the wall clock
                offset, t_off = wall_offset(), now
            if last_seq is not None and f.seq > last_seq + 1:
                self.gaps += f.seq - last_seq - 1
            last_seq = f.seq
            ns = int((f.stamp_mono + offset) * 1e9)
            f.stamp_ns = ns
            rec = self.recorder
            if rec is not None:
                rec.put(ns, f.jpeg)
            with self.cond:
                self.frame, self.stamp_ns = f, ns
                self.count += 1
                self.cond.notify_all()
            n += 1
            if now - t0 >= 2.0:
                self.fps_meas, n, t0 = n / (now - t0), 0, now

    def wait_frame(self, after: int, timeout: float = 2.0) -> tuple[int, Frame | None]:
        with self.cond:
            self.cond.wait_for(lambda: self.count > after or not self.running, timeout)
            return self.count, self.frame

    # ---------------------------------------------------------------- recording
    def record_start(self, folder: str | None) -> dict:
        if self.recorder is not None:
            return {"ok": False, "msg": "already recording", **self.recorder.info()}
        if folder:
            root = Path(folder).expanduser()
        else:
            root = Path(self.cfg["record_dir"]).expanduser() / time.strftime("%Y-%m-%d_%H-%M-%S")
        self.recorder = Recorder(root)
        (root / "mav0" / "cam0").mkdir(parents=True, exist_ok=True)
        (root / "mav0" / "cam0" / "camera.json").write_text(json.dumps(
            {"device": self.cam.device, "width": self.cam.width, "height": self.cam.height,
             "fps": self.cam.fps, "exposure_us": self.cfg["exposure_us"], "rotate": self.cfg["rotate"],
             "timestamps": "kernel capture time (CLOCK_MONOTONIC) shifted to wall clock, ns"}, indent=1))
        log.info("recording to %s", root)
        return {"ok": True, "msg": f"recording to {root}", "dir": str(root)}

    def record_stop(self) -> dict:
        rec, self.recorder = self.recorder, None
        if rec is None:
            return {"ok": False, "msg": "not recording"}
        self.last_record = rec.stop()
        log.info("recording stopped: %s", self.last_record)
        return {"ok": True, "msg": "stopped", **self.last_record}

    def status(self) -> dict:
        return {"device": self.cam.device, "width": self.cam.width, "height": self.cam.height,
                "fps_set": self.cam.fps, "fps": round(self.fps_meas, 1), "frames": self.count,
                "camera_dropped": self.gaps, "clients": self.clients, "error": self.error,
                "notes": self.cam.notes, "stream_fps": self.cfg["stream_fps"], "rotate": self.cfg["rotate"],
                "recording": self.recorder.info() if self.recorder else None, "last_record": self.last_record}

    def stop(self) -> None:
        self.running = False
        with self.cond:
            self.cond.notify_all()
        if self.recorder is not None:
            self.record_stop()


def make_handler(svc: CameraService):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):   # no line per request in the journal
            pass

        def _json(self, obj: dict, code: int = 200) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            url = urlparse(self.path)
            if url.path == "/stream.mjpg":
                fps = parse_qs(url.query).get("fps", [None])[0]
                self._stream(float(fps) if fps else float(svc.cfg["stream_fps"]))
            elif url.path == "/snapshot.jpg":
                _, f = svc.wait_frame(svc.count - 1 if svc.count else 0)
                if f is None:
                    return self._json({"error": svc.error or "no frame yet"}, 503)
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(f.jpeg)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(f.jpeg)
            elif url.path in ("/status", "/"):
                self._json(svc.status())
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):  # noqa: N802
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}") if n else {}
            except json.JSONDecodeError:
                return self._json({"ok": False, "msg": "bad JSON"}, 400)
            if self.path == "/record/start":
                self._json(svc.record_start(body.get("dir")))
            elif self.path == "/record/stop":
                self._json(svc.record_stop())
            else:
                self._json({"error": "not found"}, 404)

        def _stream(self, fps: float) -> None:
            fps = max(0.5, min(fps, max(svc.cam.fps, 1.0)))
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.send_response(200)
            self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            svc.clients += 1
            seen, t_next = 0, 0.0
            try:
                while svc.running:
                    now = time.monotonic()
                    if now < t_next:
                        time.sleep(t_next - now)
                    seen, f = svc.wait_frame(seen)          # the newest frame, never a queue
                    if f is None:
                        continue
                    t_next = max(t_next + 1.0 / fps, time.monotonic() - 0.5 / fps)
                    # X-Timestamp: capture time (wall-clock ns, as in the recordings), X-Seq: the driver's frame
                    # counter (frames since the service started). Browsers ignore them; mcdog_slam and tools/stream_capture.py use them
                    self.wfile.write(f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(f.jpeg)}\r\n"
                                     f"X-Timestamp: {f.stamp_ns}\r\nX-Seq: {seen}\r\n\r\n".encode() + f.jpeg + b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                pass
            finally:
                svc.clients -= 1

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def serve(svc: CameraService, host: str, port: int) -> Server:
    srv = Server((host, port), make_handler(svc))
    threading.Thread(target=svc.run_capture, name="capture", daemon=True).start()
    threading.Thread(target=srv.serve_forever, name="http", daemon=True).start()
    return srv


def main(argv: list[str] | None = None) -> None:
    from ..config import load_config

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=None, help="robot.yaml (default: repo config/)")
    ap.add_argument("--device", help="override camera.device (/dev/videoN, vvvv:pppp, auto)")
    ap.add_argument("--size", help="override WIDTHxHEIGHT")
    ap.add_argument("--fps", type=float, help="override capture fps")
    ap.add_argument("--port", type=int)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--fake", action="store_true", help="test picture instead of a camera (needs Pillow)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")

    raw = load_config(args.config).raw.get("camera")
    cfg = camera_config(raw)
    if args.device:
        cfg["device"] = args.device
    if args.size:
        cfg["width"], cfg["height"] = (int(v) for v in args.size.lower().split("x"))
    if args.fps:
        cfg["fps"] = args.fps
    if args.port:
        cfg["port"] = args.port
    if args.fake and not args.size:
        cfg["width"], cfg["height"] = 320, 240
    if args.fake and not args.fps:
        cfg["fps"] = 30
    svc = CameraService(cfg, fake=args.fake)
    srv = serve(svc, args.host, cfg["port"])
    log.info("http://%s:%d/stream.mjpg", socket.gethostname(), cfg["port"])
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        svc.stop()
        srv.shutdown()


if __name__ == "__main__":
    main()
