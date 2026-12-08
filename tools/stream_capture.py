#!/usr/bin/env python3
"""Record what the robot sees and what the SLAM makes of it, on the laptop (docs/slam.md).

    python3 tools/stream_capture.py                    # until Ctrl-C, into ~/mcdog_captures/<time>/
    python3 tools/stream_capture.py --fps 60 --secs 120 --label kitchen

Over Wi-Fi, nothing is installed or written on the robot. Needs aiohttp (pip install aiohttp).

    cam0/data/<stamp_ns>.jpg   camera frames as the camera service sends them (JPEG, no re-encoding,
                               sensor orientation: the camera on mcdog is upside down, camera.rotate)
    cam0/data.csv              stamp_ns (capture time on the robot, wall clock), seq (camera frame no.),
                               rx_ns (arrival on the laptop), file
    slam.jsonl                 every line of mcdog_slam: per frame state, tracked points, pose (SLAM units)
                               with "stamp" = the camera frame's stamp_ns, the map points every 2 s;
                               "rx" = arrival in the web app (robot wall clock, s)
    status.jsonl               the web app's status at 5 Hz: mode, odometry, SLAM aligned to the
                               odometry (x, y in m), goal, IMU, battery; "rx" = arrival on the laptop
    info.json                  host, settings, counts, camera status at the start

Frames and SLAM poses match by stamp_ns == "stamp" (the SLAM takes its own, slower stream, so only every
few frames has a pose). Robot and laptop clocks are only as close as NTP keeps them.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import aiohttp

BOUNDARY = b"--mcdogframe"


class Capture:
    def __init__(self, args):
        self.a = args
        stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        self.root = Path(args.out).expanduser() / (f"{stamp}_{args.label}" if args.label else stamp)
        (self.root / "cam0" / "data").mkdir(parents=True)
        self.n = {"frames": 0, "slam": 0, "slam_poses": 0, "status": 0, "bytes": 0}
        self.slam_state = "-"
        self.errors: list[str] = []
        self.base = f"http://{args.host}"
        self.params = {"token": args.token} if args.token else {}

    async def camera(self, session: aiohttp.ClientSession) -> None:
        csv = open(self.root / "cam0" / "data.csv", "w", buffering=1 << 16)  # noqa: SIM115
        csv.write("#stamp_ns,seq,rx_ns,file\n")
        url = f"{self.base}:{self.a.camera_port}/stream.mjpg?fps={self.a.fps}"
        try:
            while True:
                try:
                    async with session.get(url, timeout=aiohttp.ClientTimeout(sock_read=5)) as r:
                        buf = b""
                        while True:
                            chunk = await r.content.read(1 << 16)
                            if not chunk:
                                break
                            buf += chunk
                            buf = self._parts(buf, csv)
                except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                    self._error(f"camera: {e!r}")
                await asyncio.sleep(1.0)
        finally:
            csv.close()

    def _parts(self, buf: bytes, csv) -> bytes:
        while True:
            i = buf.find(BOUNDARY)
            if i < 0:
                return buf[-len(BOUNDARY):]
            h_end = buf.find(b"\r\n\r\n", i)
            if h_end < 0:
                return buf[i:]
            heads = {}
            for line in buf[i + len(BOUNDARY):h_end].split(b"\r\n"):
                if b":" in line:
                    k, v = line.split(b":", 1)
                    heads[k.strip().lower()] = v.strip()
            n = int(heads.get(b"content-length", b"0"))
            if len(buf) < h_end + 4 + n:
                return buf[i:]
            jpeg = buf[h_end + 4:h_end + 4 + n]
            rx = time.time_ns()
            stamp = int(heads.get(b"x-timestamp", b"0")) or rx      # an old camera service: arrival time
            seq = int(heads.get(b"x-seq", b"-1"))
            name = f"{stamp}.jpg"
            (self.root / "cam0" / "data" / name).write_bytes(jpeg)
            csv.write(f"{stamp},{seq},{rx},{name}\n")
            self.n["frames"] += 1
            self.n["bytes"] += n
            buf = buf[h_end + 4 + n:]

    async def slam(self, session: aiohttp.ClientSession) -> None:
        with open(self.root / "slam.jsonl", "w", buffering=1 << 16) as f:
            while True:
                try:
                    async with session.get(f"{self.base}:{self.a.web_port}/api/slam/stream", params=self.params,
                                           timeout=aiohttp.ClientTimeout(sock_read=10)) as r:
                        if r.status != 200:
                            self._error(f"slam stream: HTTP {r.status}")
                        else:
                            async for line in r.content:
                                line = line.strip()
                                if not line:
                                    continue
                                f.write(line.decode() + "\n")
                                self.n["slam"] += 1
                                if b'"pose"' in line:
                                    self.n["slam_poses"] += 1
                except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                    self._error(f"slam: {e!r}")
                await asyncio.sleep(2.0)

    async def status(self, session: aiohttp.ClientSession) -> None:
        with open(self.root / "status.jsonl", "w", buffering=1 << 14) as f:
            while True:
                try:
                    async with session.ws_connect(f"{self.base}:{self.a.web_port}/ws", params=self.params,
                                                  heartbeat=10) as ws:
                        async for msg in ws:
                            if msg.type != aiohttp.WSMsgType.TEXT:
                                continue
                            m = json.loads(msg.data)
                            if m.get("t") != "status":
                                continue
                            m["rx"] = round(time.time(), 4)
                            f.write(json.dumps(m, separators=(",", ":")) + "\n")
                            self.n["status"] += 1
                            s = m.get("slam")
                            self.slam_state = "not running" if not s else s.get("state", "?") + \
                                (f" x {s['x']:.2f} y {s['y']:.2f} m" if "x" in s else "")
                except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                    self._error(f"status: {e!r}")
                await asyncio.sleep(2.0)

    def _error(self, msg: str) -> None:
        if not self.errors or self.errors[-1] != msg:
            print(f"  ! {msg}")
        self.errors.append(msg)
        del self.errors[:-50]

    async def run(self) -> None:
        async with aiohttp.ClientSession() as session:
            info = {"host": self.a.host, "fps": self.a.fps, "label": self.a.label, "start": time.time()}
            try:
                url = f"{self.base}:{self.a.camera_port}/status"
                async with session.get(url, timeout=aiohttp.ClientTimeout(5)) as r:
                    info["camera"] = await r.json()
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as e:
                info["camera"] = f"not reachable: {e!r}"
            print(f"recording to {self.root}  (Ctrl-C ends)")
            tasks = [asyncio.create_task(self.camera(session)), asyncio.create_task(self.status(session))]
            if not self.a.no_slam:
                tasks.append(asyncio.create_task(self.slam(session)))
            t0 = last = time.monotonic()
            frames0 = 0
            try:
                while not self.a.secs or time.monotonic() - t0 < self.a.secs:
                    await asyncio.sleep(1.0)
                    if time.monotonic() - last >= 5.0:
                        fps = (self.n["frames"] - frames0) / (time.monotonic() - last)
                        last, frames0 = time.monotonic(), self.n["frames"]
                        print(f"  {time.monotonic() - t0:5.0f} s  camera {self.n['frames']} frames ({fps:.0f}/s, "
                              f"{self.n['bytes'] / 1e6:.0f} MB)  slam {self.n['slam_poses']} poses  "
                              f"[{self.slam_state}]")
            except (KeyboardInterrupt, asyncio.CancelledError):
                pass
            finally:
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                info.update(stop=time.time(), counts=self.n, errors=self.errors[-10:])
                (self.root / "info.json").write_text(json.dumps(info, indent=1))
                print(f"saved: {self.root}  {self.n}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", default="mcdog.local")
    ap.add_argument("--fps", type=float, default=30, help="camera frames per second to record (the camera runs ~99)")
    ap.add_argument("--secs", type=float, default=0, help="stop after this long (0 = until Ctrl-C)")
    ap.add_argument("--label", default="", help="appended to the folder name")
    ap.add_argument("--out", default="~/mcdog_captures")
    ap.add_argument("--no-slam", action="store_true", help="camera and status only")
    ap.add_argument("--camera-port", type=int, default=8081)
    ap.add_argument("--web-port", type=int, default=8080)
    ap.add_argument("--token", default=None, help="web.token of the robot, if set")
    args = ap.parse_args()
    try:
        asyncio.run(Capture(args).run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
