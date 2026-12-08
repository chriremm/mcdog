"""Minimal V4L2 capture (USB / UVC cameras) with ctypes: MJPEG frames as the camera sends them.

No OpenCV, no ffmpeg, no decoding: the camera compresses every frame to JPEG itself, this module
only copies the bytes out of the kernel's buffers (mmap). On the Pi 5 that is ~1 % of one core
at 90 frames/s. Every frame carries the kernel's capture timestamp (CLOCK_MONOTONIC, taken when
the USB transfer of the frame started), the time a SLAM system needs, not the time Python
happened to read it.

    cam = Capture("/dev/video0", 640, 480, 90)
    cam.open()
    frame = cam.read()        # Frame(jpeg=b"...", stamp_mono=..., seq=...)
    cam.close()

``find_device("32e4:9230")`` finds the capture node of a USB camera by vendor:product id, so the
config does not depend on the order /dev/video* get numbered at boot.
"""
from __future__ import annotations

import ctypes
import fcntl
import mmap
import os
import select
import time
from dataclasses import dataclass
from pathlib import Path

# ------------------------------------------------------------------ linux/videodev2.h (64-bit layout)
BUF_TYPE_VIDEO_CAPTURE = 1
MEMORY_MMAP = 1
FIELD_ANY = 0
PIX_FMT_MJPEG = int.from_bytes(b"MJPG", "little")
BUF_FLAG_ERROR = 0x0040
BUF_FLAG_TIMESTAMP_MASK = 0xE000
BUF_FLAG_TIMESTAMP_MONOTONIC = 0x2000
CID_EXPOSURE_AUTO = 0x009A0901           # 1 = manual, 3 = aperture priority (auto)
CID_EXPOSURE_ABSOLUTE = 0x009A0902       # units of 100 us
CID_EXPOSURE_AUTO_PRIORITY = 0x009A0903  # 0 = keep the frame rate even when it gets dark


class PixFormat(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint32) for n in (
        "width", "height", "pixelformat", "field", "bytesperline", "sizeimage", "colorspace", "priv",
        "flags", "ycbcr_enc", "quantization", "xfer_func")]


class _FmtUnion(ctypes.Union):
    # raw_data[200]; the kernel's union also holds pointers (v4l2_window), so it is 8-byte aligned
    _fields_ = [("pix", PixFormat), ("raw_data", ctypes.c_uint8 * 200), ("_align", ctypes.c_void_p)]


class Format(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint32), ("fmt", _FmtUnion)]


class Fract(ctypes.Structure):
    _fields_ = [("numerator", ctypes.c_uint32), ("denominator", ctypes.c_uint32)]


class CaptureParm(ctypes.Structure):
    _fields_ = [("capability", ctypes.c_uint32), ("capturemode", ctypes.c_uint32), ("timeperframe", Fract),
                ("extendedmode", ctypes.c_uint32), ("readbuffers", ctypes.c_uint32),
                ("reserved", ctypes.c_uint32 * 4)]


class _ParmUnion(ctypes.Union):
    _fields_ = [("capture", CaptureParm), ("raw_data", ctypes.c_uint8 * 200)]


class StreamParm(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint32), ("parm", _ParmUnion)]


class RequestBuffers(ctypes.Structure):
    _fields_ = [("count", ctypes.c_uint32), ("type", ctypes.c_uint32), ("memory", ctypes.c_uint32),
                ("capabilities", ctypes.c_uint32), ("flags", ctypes.c_uint8), ("reserved", ctypes.c_uint8 * 3)]


class Timeval(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_usec", ctypes.c_long)]


class Timecode(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint32), ("flags", ctypes.c_uint32), ("frames", ctypes.c_uint8),
                ("seconds", ctypes.c_uint8), ("minutes", ctypes.c_uint8), ("hours", ctypes.c_uint8),
                ("userbits", ctypes.c_uint8 * 4)]


class _BufM(ctypes.Union):
    _fields_ = [("offset", ctypes.c_uint32), ("userptr", ctypes.c_ulong), ("planes", ctypes.c_void_p),
                ("fd", ctypes.c_int32)]


class Buffer(ctypes.Structure):
    _fields_ = [("index", ctypes.c_uint32), ("type", ctypes.c_uint32), ("bytesused", ctypes.c_uint32),
                ("flags", ctypes.c_uint32), ("field", ctypes.c_uint32), ("timestamp", Timeval),
                ("timecode", Timecode), ("sequence", ctypes.c_uint32), ("memory", ctypes.c_uint32),
                ("m", _BufM), ("length", ctypes.c_uint32), ("reserved2", ctypes.c_uint32),
                ("request_fd", ctypes.c_int32)]


class Control(ctypes.Structure):
    _fields_ = [("id", ctypes.c_uint32), ("value", ctypes.c_int32)]


def _ioc(direction: int, nr: int, size: int) -> int:
    return (direction << 30) | (size << 16) | (ord("V") << 8) | nr


_W, _RW = 1, 3
VIDIOC_S_FMT = _ioc(_RW, 5, ctypes.sizeof(Format))
VIDIOC_REQBUFS = _ioc(_RW, 8, ctypes.sizeof(RequestBuffers))
VIDIOC_QUERYBUF = _ioc(_RW, 9, ctypes.sizeof(Buffer))
VIDIOC_QBUF = _ioc(_RW, 15, ctypes.sizeof(Buffer))
VIDIOC_DQBUF = _ioc(_RW, 17, ctypes.sizeof(Buffer))
VIDIOC_STREAMON = _ioc(_W, 18, ctypes.sizeof(ctypes.c_int))
VIDIOC_STREAMOFF = _ioc(_W, 19, ctypes.sizeof(ctypes.c_int))
VIDIOC_S_PARM = _ioc(_RW, 22, ctypes.sizeof(StreamParm))
VIDIOC_S_CTRL = _ioc(_RW, 28, ctypes.sizeof(Control))


# ------------------------------------------------------------------ capture
@dataclass
class Frame:
    jpeg: bytes
    stamp_mono: float      # s, CLOCK_MONOTONIC (time.monotonic()), start of the frame's exposure/transfer
    seq: int               # the driver's frame counter: gaps = frames the camera dropped
    stamp_ns: int = 0      # wall-clock ns of stamp_mono (set by the camera service)


class CameraError(RuntimeError):
    pass


def find_device(spec: str) -> str:
    """'/dev/video0' stays as it is; 'vvvv:pppp' -> the capture node of that USB camera; 'auto' ->
    the first capture node (index 0) of any camera."""
    if spec.startswith("/dev/"):
        return spec
    want = spec.lower() if ":" in spec else None
    nodes = sorted(Path("/sys/class/video4linux").glob("video*"), key=lambda p: int(p.name[5:] or 0))
    for node in nodes:
        try:
            if (node / "index").read_text().strip() != "0":   # index 1 = the UVC metadata node
                continue
        except OSError:
            continue
        if want is None:
            return f"/dev/{node.name}"
        dev = (node / "device").resolve()
        for parent in (dev, *dev.parents):
            vid, pid = parent / "idVendor", parent / "idProduct"
            if vid.is_file() and pid.is_file():
                if f"{vid.read_text().strip()}:{pid.read_text().strip()}".lower() == want:
                    return f"/dev/{node.name}"
                break
    raise CameraError(f"no camera '{spec}' found (connected? lsusb / v4l2-ctl --list-devices)")


class Capture:
    """One V4L2 capture device streaming MJPEG through mmap buffers."""

    def __init__(self, device: str, width: int = 640, height: int = 480, fps: float = 30,
                 exposure_us: float | None = None, buffers: int = 4):
        self.spec = device
        self.device = device
        self.width, self.height, self.fps = int(width), int(height), float(fps)
        self.exposure_us = exposure_us
        self.n_buffers = buffers
        self.fd: int | None = None
        self.maps: list[mmap.mmap] = []
        self.notes: list[str] = []     # what the driver changed (size, fps) and failed controls

    def _ioctl(self, req: int, arg) -> None:
        fcntl.ioctl(self.fd, req, arg)

    def open(self) -> None:
        self.device = find_device(self.spec)
        self.fd = os.open(self.device, os.O_RDWR | os.O_NONBLOCK)
        try:
            self._setup()
        except Exception:
            self.close()
            raise

    def _setup(self) -> None:
        fmt = Format(type=BUF_TYPE_VIDEO_CAPTURE)
        fmt.fmt.pix.width, fmt.fmt.pix.height = self.width, self.height
        fmt.fmt.pix.pixelformat, fmt.fmt.pix.field = PIX_FMT_MJPEG, FIELD_ANY
        self._ioctl(VIDIOC_S_FMT, fmt)
        if fmt.fmt.pix.pixelformat != PIX_FMT_MJPEG:
            raise CameraError(f"{self.device} cannot send MJPEG")
        if (fmt.fmt.pix.width, fmt.fmt.pix.height) != (self.width, self.height):
            self.notes.append(f"size {self.width}x{self.height} -> {fmt.fmt.pix.width}x{fmt.fmt.pix.height}")
            self.width, self.height = fmt.fmt.pix.width, fmt.fmt.pix.height
        parm = StreamParm(type=BUF_TYPE_VIDEO_CAPTURE)
        parm.parm.capture.timeperframe.numerator = 1000
        parm.parm.capture.timeperframe.denominator = round(self.fps * 1000)
        try:
            self._ioctl(VIDIOC_S_PARM, parm)
            tpf = parm.parm.capture.timeperframe
            if tpf.numerator:
                got = tpf.denominator / tpf.numerator
                if abs(got - self.fps) > 0.5:
                    self.notes.append(f"fps {self.fps:g} -> {got:g}")
                self.fps = got
        except OSError as e:
            self.notes.append(f"frame rate not settable ({e.strerror})")
        self._exposure()
        req = RequestBuffers(count=self.n_buffers, type=BUF_TYPE_VIDEO_CAPTURE, memory=MEMORY_MMAP)
        self._ioctl(VIDIOC_REQBUFS, req)
        if req.count < 2:
            raise CameraError(f"{self.device}: only {req.count} buffer(s)")
        for i in range(req.count):
            buf = Buffer(index=i, type=BUF_TYPE_VIDEO_CAPTURE, memory=MEMORY_MMAP)
            self._ioctl(VIDIOC_QUERYBUF, buf)
            self.maps.append(mmap.mmap(self.fd, buf.length, mmap.MAP_SHARED, mmap.PROT_READ,
                                       offset=buf.m.offset))
            self._ioctl(VIDIOC_QBUF, buf)
        self._ioctl(VIDIOC_STREAMON, ctypes.c_int(BUF_TYPE_VIDEO_CAPTURE))

    def _set(self, cid: int, value: int, what: str) -> None:
        try:
            self._ioctl(VIDIOC_S_CTRL, Control(id=cid, value=value))
        except OSError as e:
            self.notes.append(f"{what}: {e.strerror}")

    def _exposure(self) -> None:
        # auto (null): do not touch the controls at all. The fisheye camera (32e4:9230) on the Pi 5
        # stops sending frames a few seconds after any access to its exposure controls, even a read
        # (2026-12-08, 30 s runs after a USB reset: 3 x 98 fps without a stall untouched, 55-75 fps
        # with 0-2 stalls each after the writes/reads). Its defaults are what we want anyway: auto
        # exposure (aperture priority) with exposure_dynamic_framerate 0 (keeps the frame rate).
        if self.exposure_us is None:
            return
        # keep the frame rate when it gets darker (otherwise UVC cameras halve it on their own)
        self._set(CID_EXPOSURE_AUTO_PRIORITY, 0, "exposure_auto_priority")
        # short, fixed exposure: less motion blur for SLAM, darker image (may stall, see above)
        self._set(CID_EXPOSURE_AUTO, 1, "manual exposure")
        self._set(CID_EXPOSURE_ABSOLUTE, max(1, round(self.exposure_us / 100)), "exposure time")

    def read(self, timeout: float = 1.0) -> Frame:
        """The next frame (blocks up to ``timeout`` s). Raises CameraError when the camera is gone."""
        if self.fd is None:
            raise CameraError("not open")
        r, _, _ = select.select([self.fd], [], [], timeout)
        if not r:
            raise CameraError(f"no frame from {self.device} for {timeout:g} s")
        buf = Buffer(type=BUF_TYPE_VIDEO_CAPTURE, memory=MEMORY_MMAP)
        try:
            self._ioctl(VIDIOC_DQBUF, buf)
        except OSError as e:
            raise CameraError(f"{self.device}: {e.strerror}") from e
        try:
            data = self.maps[buf.index][:buf.bytesused] if not buf.flags & BUF_FLAG_ERROR else b""
        finally:
            self._ioctl(VIDIOC_QBUF, buf)
        stamp = buf.timestamp.tv_sec + buf.timestamp.tv_usec * 1e-6
        if (buf.flags & BUF_FLAG_TIMESTAMP_MASK) != BUF_FLAG_TIMESTAMP_MONOTONIC or stamp <= 0:
            stamp = time.monotonic()
        return Frame(jpeg=bytes(data), stamp_mono=stamp, seq=buf.sequence)

    def close(self) -> None:
        if self.fd is None:
            return
        try:
            self._ioctl(VIDIOC_STREAMOFF, ctypes.c_int(BUF_TYPE_VIDEO_CAPTURE))
        except OSError:
            pass
        for m in self.maps:
            m.close()
        self.maps = []
        os.close(self.fd)
        self.fd = None
