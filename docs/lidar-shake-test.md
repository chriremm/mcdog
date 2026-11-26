# Is the body calm enough for a 2D LiDAR? (shake test)

Before buying a cheap 2D LiDAR (LD19, RPLidar C1, 6-10 scans/s) for SLAM, measure how much the
body moves while walking. The BNO055 already sits on the body, so the test needs no new hardware:
record `/imu/data` while walking, then judge tilt and wobble the way a scan would see them.

Code: `tools/lidar_shake_record.py` (recording), `python/mcdog/lidar_shake.py` (analysis, tests in
`python/tests/test_lidar_shake.py`).

## What a 2D LiDAR suffers from

| effect | why it hurts | measured as |
|---|---|---|
| **tilt** of the scan plane | the 360° plane always has a downward side; mounted `h` above the floor and tilted by `a`, it meets the floor `h / tan(a)` away and maps it as a wall. On the upward side it passes over low furniture (sofa, bed edge). | angle between "up" in the body and its mean during the run (the mount is levelled to the mean attitude) |
| **yaw wobble within one scan** | one scan takes 0.1 s (10 Hz). Rotating by `dψ` meanwhile smears a wall `d · dψ` sideways at distance `d`. Cheap LiDARs and slam_toolbox do not de-skew. | yaw change over one scan from the gyro, minus the steady turn (1 s average), which SLAM handles as odometry |
| tilt change within one scan | the points of one scan come from slightly different planes | shown, not judged: bounded by the tilt anyway |

Geometry worth knowing: at `h = 0.20 m` the floor enters a 4 m range at just **2.9°** of tilt
(3 m: 3.8°, 2 m: 5.7°). Every 10 cm of extra mounting height roughly halves the floor problem.

## Thresholds (traffic light)

| check | green | yellow | red | reasoning |
|---|---|---|---|---|
| tilt p95 | ≤ 3° | ≤ 6° | > 6° | 3° ≈ scan plane ±16 cm at 3 m, still under a table top / over skirting; 6° ≈ ±31 cm |
| floor in range (≤ `--max-range`, default 4 m) | ≤ 5 % of the time | ≤ 20 % | > 20 % | SLAM scan matching shrugs off occasional outliers, not every second scan |
| yaw wobble per scan p95 | ≤ 1.5° | ≤ 4° | > 4° | 1.5° = 8 cm smear at 3 m, about one or two cells of a 5 cm map |

The verdict is the worst light. Also shown: tilt percentiles and time above 2/3/5/8°, roll/pitch
swing, the dominant frequency (gait ≈ 1.5-3 Hz; a lot of power above 5 Hz means servo buzz, which
a soft mount filters well), floor distance, plane height error at 2/3/4 m, gyro rms and the
vibration level of the accelerometer, sample rate and gaps.

What to do with the result:

- **GREEN**: mount the LiDAR rigidly and level, use it as is.
- **YELLOW**: soft mount (rubber dampers), mount higher, filter floor points (laser filters: range /
  angle box), map while walking slowly, or stop and scan.
- **RED**: a plain 2D LiDAR will see floor and smeared walls while walking. Calmer gait first, or
  stop-and-scan, or a gimbal, or a 3D/tilt-aware SLAM that uses the IMU.

## Running it on the robot

```bash
cd ~/mcdog && git pull
sudo systemctl start mcdog            # robot stack with the walking policy, as usual
source ~/mcdog/tools/ros_env.sh
ros2 topic hz /imu/data                # should be ~100 Hz; Ctrl+C

# 1. reference: standing still
python3 tools/lidar_shake_record.py --label stand --secs 20
# 2. walking straight, slow and fast (walk with the web remote during the recording)
python3 tools/lidar_shake_record.py --label walk_slow --secs 40 --walking-only
python3 tools/lidar_shake_record.py --label walk_fast --secs 40 --walking-only
# 3. turning on the spot
python3 tools/lidar_shake_record.py --label turn --secs 30 --walking-only
# optional: the same with camera 1 (fisheye, MJPEG 640x480 @ 90 fps) to look at motion blur
python3 tools/lidar_shake_record.py --label walk_cam --secs 30 --walking-only --camera /dev/video0
```

- `--height` is the height of the LiDAR's optical centre above the floor when standing (measure:
  top of the body + ~2 cm for an LD19). Default 0.20 m. `--scan-hz 8` for the RPLidar C1.
- `--walking-only` keeps only samples while the remote commands a velocity (`/cmd_vel`). Leave it
  out if you walk the robot some other way.
- Without the robot stack (e.g. carrying the robot by hand): `--direct` reads the BNO055 itself.
- Find the camera with `v4l2-ctl --list-devices` (package `v4l-utils`), needs `ffmpeg`.

Results go to `tools/lidar_shake/` (git-ignored): `<label>.csv` raw data, `<label>.json` full
result, `<label>.mkv` video, `summary.csv` one row per run. Re-analyze with other parameters:

```bash
cd ~/mcdog/python
python3 -m mcdog.lidar_shake ../tools/lidar_shake/walk_slow.csv --height 0.25 --scan-hz 8 --walking-only
```

## Results 2026-11-26 (policy v7.7_1118_smooth)

Data: `sysid/lidar_shake/2026-11-26_v7.7_1118_smooth/` (raw CSV, JSON, `summary.csv`). Scan plane
0.20 m, 10 Hz, 4 m range, `--walking-only`, walked with the web remote on the floor.

| run | analyzed | tilt p95 | floor within 4 m | yaw wobble/scan p95 | verdict |
|---|---|---|---|---|---|
| stand | 16 s | 0.0° | 0 % | 0.00° | GREEN |
| walk_slow | 54 s | 8.2° | 63 % | 4.5° | RED |
| walk_fast | 52 s | 8.1° | 52 % | 6.4° | RED |
| turn | 42 s | 8.9° | 66 % | 7.2° | RED |

- The tilt is a slow body sway (dominant ~0.7 Hz, roll/pitch swing 11-15°), not servo buzz, so a
  soft mount does not help much.
- Mounting higher helps only the floor check: walk_slow at 0.30 m 35 % floor (red), at 0.40 m
  17 % (yellow); tilt and yaw wobble stay red.
- Conclusion: with this gait a plain rigidly mounted 2D LiDAR does not work while walking. Options:
  stop-and-scan, IMU-deskewing / tilt-aware SLAM, or a calmer gait first.

## Limits of the test

- The BNO055 fusion runs at 100 Hz and lags a little; vibration above ~30 Hz is not visible. The
  LiDAR averages that out anyway, and its own rotation is not affected by it.
- The IMU sits in the body, the LiDAR would sit at the front: the same rotation, a bit more vertical
  bounce. Bounce shifts the whole plane up and down by a centimetre or two, much less than a few degrees of tilt do at 3 m.
- The extra mass on top (LD19 ≈ 45 g, C1 ≈ 110 g) changes the gait slightly; tape a similar weight
  on the front for a more honest test.
