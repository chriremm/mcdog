"""Camera service: V4L2 struct layout, MJPEG stream (newest frame only), recording in the EuRoC layout."""
from __future__ import annotations

import ctypes
import json
import socket
import time
import urllib.request

import pytest

from mcdog.camera import server, v4l2

JPEG = b"\xff\xd8" + b"x" * 100 + b"\xff\xd9"


@pytest.mark.skipif(ctypes.sizeof(ctypes.c_void_p) != 8, reason="64-bit kernel layout (Pi 5, PC)")
def test_v4l2_layout_matches_the_kernel():
    assert ctypes.sizeof(v4l2.Format) == 208
    assert ctypes.sizeof(v4l2.Buffer) == 88
    assert ctypes.sizeof(v4l2.StreamParm) == 204
    assert ctypes.sizeof(v4l2.RequestBuffers) == 20
    assert v4l2.VIDIOC_DQBUF == 0xC0585611
    assert v4l2.VIDIOC_S_FMT == 0xC0D05605
    assert v4l2.VIDIOC_STREAMON == 0x40045612


class StubCapture:
    def __init__(self, fps=100.0, **_):
        self.device, self.width, self.height, self.fps, self.notes = "stub", 64, 48, fps, []
        self.seq = 0

    def open(self):
        pass

    def read(self, timeout=1.0):
        time.sleep(1.0 / self.fps)
        self.seq += 1 if self.seq != 5 else 3        # a gap of 2 dropped frames
        return v4l2.Frame(jpeg=JPEG + str(self.seq).encode(), stamp_mono=time.monotonic(), seq=self.seq)

    def close(self):
        pass


@pytest.fixture
def svc(tmp_path):
    cfg = server.camera_config({"fps": 100, "stream_fps": 20, "record_dir": str(tmp_path)})
    s = server.CameraService(cfg, fake=False)
    s.cam = StubCapture()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    srv = server.serve(s, "127.0.0.1", port)
    s.url = f"http://127.0.0.1:{port}"
    yield s
    s.stop()
    srv.shutdown()


def post(url, body=None):
    req = urllib.request.Request(url, data=json.dumps(body or {}).encode(), method="POST")
    return json.loads(urllib.request.urlopen(req, timeout=5).read())


def test_stream_is_rate_limited_and_counts_drops(svc):
    with urllib.request.urlopen(svc.url + "/stream.mjpg?fps=10", timeout=5) as r:
        assert r.headers["Content-Type"].startswith("multipart/x-mixed-replace")
        t0, data = time.monotonic(), b""
        while time.monotonic() - t0 < 1.0:
            data += r.read1(65536)
    parts = data.count(b"--" + server.BOUNDARY.encode())
    assert 7 <= parts <= 13                       # ~10 per second although the camera sends 100
    st = json.loads(urllib.request.urlopen(svc.url + "/status", timeout=5).read())
    assert st["camera_dropped"] == 2 and st["frames"] > 50
    snap = urllib.request.urlopen(svc.url + "/snapshot.jpg", timeout=5).read()
    assert snap.startswith(b"\xff\xd8")


def test_recording_writes_euroc_layout(svc, tmp_path):
    out = tmp_path / "run"
    assert post(svc.url + "/record/start", {"dir": str(out)})["ok"]
    assert not post(svc.url + "/record/start")["ok"]            # only one at a time
    time.sleep(0.3)
    info = post(svc.url + "/record/stop")
    assert info["ok"] and info["frames"] >= 10 and info["dropped"] == 0
    lines = (out / "mav0/cam0/data.csv").read_text().splitlines()
    assert lines[0].startswith("#timestamp")
    stamps = [int(ln.split(",")[0]) for ln in lines[1:]]
    assert stamps == sorted(stamps) and abs(stamps[-1] / 1e9 - time.time()) < 5    # wall clock, ns
    assert (out / "mav0/cam0/data" / lines[1].split(",")[1]).read_bytes().startswith(b"\xff\xd8")
    assert json.loads((out / "mav0/cam0/camera.json").read_text())["fps"] == 100


def test_find_device_passes_paths_through():
    assert v4l2.find_device("/dev/video4") == "/dev/video4"
