# Camera: live view on the phone and SLAM recordings

One process, `mcdog-camera`, owns the USB camera. It sends the picture to the web remote's drive
view and records every frame with its capture time for SLAM. It runs **apart from the robot
stack** (own systemd unit, nice 10, not on CPU 3 of the servo bridge's control thread, idle I/O
class), so a slow phone, a full SD card or an unplugged camera never touches the control loop.

```
USB camera ──MJPEG (the camera compresses)──▶ mcdog-camera (:8081) ──/stream.mjpg──▶ phone (<img> in the drive view)
                                                     │  newest frame only, max. stream_fps
                                                     └─/record/start──▶ ~/slam_data/<run>/mav0/cam0/  (all frames)
/imu/data, /odom, /cmd_vel (ROS) ──tools/slam_record.py──▶ ~/slam_data/<run>/mav0/{imu0,odom,cmd}/
```

**Why so light:** nothing is decoded or re-encoded. UVC cameras send every frame as a JPEG;
`mcdog/camera/v4l2.py` copies the bytes out of the kernel's buffers (V4L2 mmap, ctypes, no
OpenCV / ffmpeg) and passes them on. The Pi 5 has no H.264 encoder, so WebRTC would cost a
full core for x264; MJPEG costs almost nothing on the Pi and ~5-8 Mbit/s of Wi-Fi at 640x480,
30 fps. Every phone gets the **newest** frame, a slow one skips frames instead of lagging behind,
so the latency stays at roughly one frame + Wi-Fi (~50-100 ms).

## Set up on the Pi

```bash
cd ~/mcdog && git pull
sudo cp tools/systemd/mcdog-camera.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now mcdog-camera
journalctl -u mcdog-camera -f            # "camera /dev/video0 640x480 @ 90 fps"
curl -s localhost:8081/status            # fps measured, dropped frames, clients
sudo systemctl restart mcdog             # only so the web app reads the new web.video (lie the robot down first)
```

**USB power:** with a supply that does not announce 5 A (the robot's converter), the Pi 5 gives all USB
ports together only 600 mA. The camera asks for 500 mA, the servo adapter needs some too, and the
camera then stops sending after a few seconds (no kernel message, `v4l2-ctl --stream-mmap` stalls too,
only a USB reset brings it back). Fix (2026-12-08, tested: 2 x 1800 frames without a gap, 5 V rail
5.08 V, `vcgencmd get_throttled` 0x0): `usb_max_current_enable=1` in `/boot/firmware/config.txt`, reboot.

**Exposure controls:** the same camera also stalls a few seconds after any access to its exposure
controls (write or even read, 0-2 stalls in 30 s and only 55-75 fps; untouched: 98 fps, no stall).
With `exposure_us: null` the service therefore leaves the controls alone (the camera's defaults are
auto exposure at a fixed frame rate). A fixed exposure for SLAM needs testing on the Pi first. A
stalled camera only comes back after a USB reset:
`echo 0 | sudo tee /sys/bus/usb/devices/4-1/authorized; echo 1 | sudo tee /sys/bus/usb/devices/4-1/authorized`.

Then the drive view shows the camera; the layout switch in the header picks camera + small map,
split, map + small camera or the 3D robot ([web-control.md](web-control.md#map-staticmapjs-staticlayoutjs),
remembered per phone). Without the camera service the 3D robot stands in for the picture with
`camera …` on it until the stream is back. The stream is closed while the phone is locked,
another view is open or the layout is 3d.

Settings: `camera:` in `config/robot.yaml`.

| | |
|---|---|
| `device` | `32e4:9230` (USB vendor:product of the fisheye main camera), `/dev/videoN` or `auto` |
| `width`, `height`, `fps` | capture mode, must be an MJPEG mode of the camera: `v4l2-ctl -d /dev/video0 --list-formats-ext`. The log says what the driver made of it |
| `stream_fps` | max. to the phone (30). `http://mcdog.local:8081/stream.mjpg?fps=10` for less |
| `exposure_us` | `null` = auto. For SLAM a short fixed exposure (e.g. `4000`) gives less motion blur, if the room is bright enough |
| `port` | 8081 |
| `rotate` | `180` = mounted upside down (mcdog since 2026-12-08). The web app turns the picture; frames, snapshots and recordings stay as the sensor sends them (so the calibration stays valid), and `camera.json` of a recording says `rotate`. For SLAM the camera-to-body transform then includes 180° about the optical axis |

Try it without camera / robot: `pip install pillow && mcdog-camera --fake` and
`mcdog-web --dummy`, then `http://localhost:8080`.

If the servos start to jitter with the camera on: `lsusb -t` and put the camera on the other
USB controller than the servo adapter (the Pi 5 has two).

## Record a SLAM dataset

```bash
source ~/mcdog/tools/ros_env.sh
python3 ~/mcdog/tools/slam_record.py --label living_room --secs 90
```

Stand still 3 s at the start and end, then walk slowly with turns and some sideways motion (a
monocular system needs parallax: pure rotation on the spot gives it no depth). Ideally come
back to the start: loop closure. Output in the EuRoC layout:

| file | |
|---|---|
| `mav0/cam0/data/<ns>.jpg`, `data.csv` | every frame; stamp = kernel capture time (CLOCK_MONOTONIC) shifted to wall-clock ns |
| `mav0/cam0/camera.json` | device, size, fps, exposure |
| `mav0/imu0/data.csv` | `/imu/data`: gyro rad/s, accel m/s² **with gravity**, ROS stamp of the read (wall clock) |
| `mav0/odom/data.csv` | leg odometry x, y, yaw (reference, scale) |
| `mav0/cmd/data.csv` | velocity commands |
| `info.json` | rates, largest IMU gap, frames, dropped frames |

At 640x480 / 90 fps it is ~3 MB/s on the SD card (~200 MB a minute).

## On the PC (christian-msi)

```bash
rsync -a mcdog@mcdog.local:slam_data/ ~/slam_data/
python3 tools/slam_dataset.py check   ~/slam_data/<run>    # rates, gaps, still phases, sharpness
python3 tools/slam_dataset.py kalibr  ~/slam_data/<run>    # folder for kalibr_bagcreater (calibration)
python3 tools/slam_dataset.py orbslam ~/slam_data/<run>    # PNGs + times.txt for ORB-SLAM3
python3 tools/slam_dataset.py frames  ~/slam_data/<run> --out frames --every 3   # image folder (DPVO)
```

Order: 1. calibrate the camera (fisheye model `pinhole-equi`, AprilGrid, Kalibr), 2. camera-IMU
extrinsics and time offset (`kalibr_calibrate_imu_camera`), 3. SLAM: ORB-SLAM3 monocular and
monocular-inertial (`mono_inertial_euroc ... <run> <run>/times.txt`, camera model
`KannalaBrandt8` from the Kalibr result), later OpenVINS (estimates time offset and extrinsics
online, which suits the unsynchronized BNO055).

Limits of this setup: rolling shutter, camera and IMU not hardware-synchronized (the time offset
has to be estimated), the BNO055 at 100 Hz over UART is a weak IMU for VIO. The leg odometry in
the same dataset can supply the scale that a single camera cannot see.

## API

| | |
|---|---|
| `GET /stream.mjpg[?fps=N]` | MJPEG (multipart/x-mixed-replace) |
| `GET /snapshot.jpg` | newest frame |
| `GET /status` | device, size, fps set / measured, frames, `camera_dropped` (sequence gaps), clients, recording |
| `POST /record/start` `{"dir"}` | record every frame (default `record_dir/<date>`) |
| `POST /record/stop` | frames, dropped (disk too slow), MB, seconds |

Code: `python/mcdog/camera/` (`v4l2.py` capture, `server.py` service), `tools/slam_record.py`,
`tools/slam_dataset.py`, `tools/systemd/mcdog-camera.service`, `python/tests/test_camera.py`.
