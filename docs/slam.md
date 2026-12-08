# SLAM on the robot: ORB-SLAM3 with the fisheye camera

Goal: mcdog knows where it is in the flat and can walk to named places. First step: visual SLAM
live on the Pi, its pose in the web app's map view. The camera itself: [camera.md](camera.md).

## The idea in five sentences

- **SLAM** (simultaneous localization and mapping) builds a map and finds the robot in it at the same
  time: neither is known in advance, each is estimated from the other.
- **ORB-SLAM3** finds ~1000 corners per picture (ORB features: FAST corners with a binary descriptor)
  and follows them from frame to frame. From how they move it estimates the camera's motion and
  triangulates them into 3D **map points**. Every so often a frame becomes a **keyframe**; the map is
  the keyframes plus the points, refined in the background (bundle adjustment).
- **Loop closure:** when the robot sees a place again (bag of words over the features, `ORBvoc.txt`),
  ORB-SLAM3 notices it, and spreads the drift that built up along the way over the whole loop.
- **Scale:** one camera cannot tell a 3 m room from a 30 cm model of it. The map comes out in an
  arbitrary unit; the leg odometry (metres, docs/odometry.md) or the IMU supplies the scale.
- **Initialisation** needs parallax: walk a little sideways or forward at the start. Turning on the
  spot gives no depth, so it cannot start (or keeps getting lost) that way.

## On the Pi

```bash
# once: build (~1 h, low priority, the robot can stay on)
setsid nohup taskset -c 0-2 nice -n 15 ~/mcdog/slam/orbslam3/build_pi.sh > ~/slam/build.log 2>&1 &
tail -f ~/slam/build.log                              # ... BUILD_DONE

# run (camera service running, docs/camera.md); Ctrl-C saves the run
~/mcdog/slam/orbslam3/run_pi.sh                       # 20 fps from the stream; run_pi.sh 15 for less CPU
# or as a service (tools/systemd/mcdog-slam.service, not started at boot):
sudo systemctl start mcdog-slam                       # stop: sudo systemctl stop mcdog-slam (saves the run)
```

| | |
|---|---|
| `slam/orbslam3/mcdog_slam.cc` | the live program: frames from the camera service's MJPEG stream (it owns the camera), no viewer, every frame as a JSON line over UDP to 127.0.0.1:9870, the map points every 2 s |
| `slam/orbslam3/fisheye_640x480.yaml` | camera model (Kannala-Brandt fisheye, calibrated on the PC 2026-12-07), 1000 features, 20 fps |
| `slam/orbslam3/build_pi.sh` | ORB-SLAM3 commit 4452a3c with Pangolin v0.8 in `~/slam`, the same patches as the PC's Docker image |
| `~/slam_runs/<time>/` | `frames.csv` (state, tracked points, timing, pose per frame), `CameraTrajectory_euroc.txt`, `KeyFrameTrajectory.txt`, `mappoints.txt` |

UDP line per frame: `{"t", "state", "tracked", "kf", "mp", "map", "big", "ms", "pose": [x, y, z, qx, qy, qz, qw]}`.
`state` 1 = not initialised yet, 2 = tracking, 3 = recently lost, 4 = lost. `pose` is the camera in
the SLAM world: the first keyframe's camera frame, x right, y down, z forward, unknown scale.
`big` = 1 after a loop closure or map merge (the map jumped).

**In the web app** (`python/mcdog/web/slam.py`): the web app listens on that UDP port and puts
`slam` into its status: state, tracked points, keyframes, fps, and once aligned `x`, `y` (m) and `yaw`
on the leg odometry's floor. The alignment is a 2D similarity (scale, rotation, shift, mirrored or not)
fitted to pairs of SLAM and odometry positions, after ~0.6 m of walking; `scale` and `fit_rms` (m)
show how well both agree. `GET /api/slam/points`: the map points on that floor plan, `[x, y, height]`.

## Record on the laptop

```bash
python3 tools/stream_capture.py --label kitchen        # Ctrl-C ends; ~/mcdog_captures/<time>_kitchen/
```

Over Wi-Fi: the camera frames (30 fps, `--fps 60` for more, ~1.5 MB/s at 30) with the robot's capture
time, every SLAM line (pose per frame, map points) and the web app's status at 5 Hz (odometry, SLAM in
metres, mode, IMU). Frames and SLAM poses match by the capture time (`stamp`). Layout in the script.

**Camera upside down:** the frames go to SLAM as the sensor sends them (the calibration is for those),
so the camera-to-body transform includes 180° about the optical axis (`camera.rotate: 180`).

## Next steps

1. SLAM pose and map points in the web app's map view, scale from the leg odometry over the first metres.
2. Map the flat once, save the map (ORB-SLAM3 atlas), localise in it at the next start.
3. Named places ("kitchen", "sofa") in the map; the Go tab walks there on the SLAM pose instead of
   the odometry alone, along a route driven once by hand (teach and repeat).
4. Later: obstacles (the sparse map points are not enough: LiDAR while standing, or depth from a
   network), the IMU (mono-inertial, the BNO055 is weak for it), a fixed exposure against motion blur
   (stalled the camera on the Pi so far, camera.md).
