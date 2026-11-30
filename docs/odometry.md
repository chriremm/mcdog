# Odometry and closed-loop moves (no camera)

Where did the robot walk? `odometry_node` estimates it from the joint encoders and the IMU, and
the web app's **Go** tab uses that to drive "1 m forward", "0.3 m left", "turn 90° / 180° / 360°"
in closed loop. Without a camera or LiDAR the estimate drifts with every step, so it is
calibrated with a tape measure (below).

```
/joint_states (100 Hz) ─┐                        /odom (nav_msgs/Odometry), TF odom -> base_link
/imu/data ──────────────┼─▶ odometry_node ──▶   odometry_node/state (JSON: pose, stance feet, ...)
policy_node/mode ───────┤    (mcdog.odometry)               │
/cmd_vel (comparison) ──┘                                    ▼
                                         web_node: Go tab (mcdog.web.goals, mcdog.goto) ──▶ /cmd_vel
```

## How it works

**Position: the stance feet.** Every `/joint_states` sample the four feet are computed in the
base frame (closed-form leg kinematics, `mcdog.dynamics.leg_fk`) and rotated by the IMU roll and
pitch into a gravity-aligned frame that turns with the body. A foot on the ground does not move in
the world, so between two samples the body moved by what its stance feet moved backward:

    r_1 - r_0 = C_z(psi_0) (p_0 - C_z(dpsi) p_1)        averaged over the stance feet

A foot counts as standing when it is within `contact_band` (12 mm) of the lowest foot in this and
in the previous sample, at most the `max_stance` (2) lowest ones. A trot has two feet down; when
the swing is low the two lowest are still the stance pair. There is always at least one, so no
sample is lost at touch-down.

**Heading: the IMU.** The BNO055 runs in IMUPLUS mode (gyro + accelerometer, no magnetometer):
its yaw drifts slowly but does not jump. The odometry adds up the yaw increments (unwrapped: a
360° turn ends at 360°, not 0°). Without IMU data (or `yaw_source: legs`) the heading comes from
the rotation of the stance feet (2D Kabsch); the Go tab history shows both for comparison.

It only integrates while the policy node is in `walk`: standing, sitting and emotes move the body
over the feet, but the robot does not go anywhere. For comparison the velocity command is
integrated too (`cmd` in the results): if it agrees better with the tape measure than the legs
do, `odometry.source: cmd` in `config/robot.yaml` switches to it.

**What it does not see:** feet sliding on the floor (they push backward -> the legs overestimate),
the rubber feet rolling, a kicked or lifted robot. Slip grows with speed and is different on tiles,
wood and carpet. That is what the calibration factors correct, on average:

| factor | scales | measure with |
|---|---|---|
| `forward` | x displacement (forward and backward) | 1-2 m forward / backward, tape measure |
| `lateral` | y displacement | 0.3-0.5 m sideways |
| `yaw` | heading increments | 360° turns, a line on the floor |

**Accuracy to expect (simulation):** synthetic trot with ideal contacts: < 2 % (python/tests/test_odometry.py);
MuJoCo crawl gait with real contacts, encoder quantisation: 2-4 % short (`sim/mujoco/odometry_test.py`).
On the real robot with the RL trot: to be measured (below).

## Closed-loop moves (Go tab)

**Go** in the header of the web app. From **Stand** (it switches to Walk by itself):

| | |
|---|---|
| ↑ / ↓ / ← / → buttons, or a distance + direction | move in the robot frame at the start, keeping the heading |
| ⟲ / ⟳ 90°, 180°, 360°, or an angle | turn in place (left = counter-clockwise), the position is held |
| square 1 m, there and back | test patterns: 4 × (1 m, 90° left); 1 m, 180°, 1 m, 180° |
| speed, turn | sliders: cruise speed in m/s, turn rate in °/s (defaults `web.goals.params` v_max / w_max; at most the policy's trained command range, v7.7: 0.26 m/s, 34°/s) |
| Free drive | three sliders (forward / left / turn left) and ▶ Drive: walks with that command until Stop, the sliders change it while it drives; same stops as a goal |
| stand when done | Stand after the last step (otherwise it keeps stepping in place) |
| ■ Stop goal / green banner ■ Stop | velocity zero at once, the robot keeps walking in place |
| Reset pose | here = x 0, y 0, heading 0 |

The view on top draws the path (grid 0.5 m), below it x, y, heading, the walked distance and the
stance feet. The main screen shows the pose under the 3D view and a green **GO** banner while a
goal runs.

Each step: accelerate, cruise, brake so that it can stop at the target (it looks ahead by the
measured speed × `lag`, `w_lag` for turns), then 1 s standing still (`settle`). Still short by more
than the tolerance (2 cm, 2°)? Then it goes again slowly (`v_min` / `w_min`, at most `corrections`
times, never back after an overshoot). Then the result goes to the test log. (2026-11-26, v7.7: with
`lag` 0.25 for turns too every 90° turn ended at 77-84° by the IMU: mcdog stops turning almost at
once, so `w_lag` is 0.03.)
The goal stops (zero velocity) on: Stop goal, STOP / E-STOP, any mode button or emote, a joystick
moved on any device, the phone that started it going quiet for 1 s (locked, Wi-Fi gone, tab
closed), odometry missing or older than 0.5 s, no progress for 4 s, or taking much longer than
expected. **STOP is still the E-STOP** (torque off): use Stop goal to just halt.

Settings: `web.goals` in `config/robot.yaml` (speeds, tolerances, `lag`, `w_lag`, `corrections`,
presets), the factors in the Calibration section of the tab.

### Tracks: everything it walked

Every stretch in Walk (goals, free drive, joystick, gamepad) is recorded as a track in
`~/act_tests/tracks/` (python/mcdog/web/tracks.py), 20 samples per second:
`t,time,x,y,yaw_deg,vx,vy,wz_deg,goal` (s since the start, unix time, odometry pose in m / deg with
the heading unwrapped, the velocity command, the goal step running). The CSV is written while it
walks, the JSON (same columns plus start time, distance, events) when it has left Walk for 1.5 s.
The Go tab lists them with CSV / JSON downloads; **play** opens `static/track.html`, which draws the
path and plays it next to a video file from the phone (the video stays on the phone). Sync: pause
the video where the robot takes its first step and press *sync here*, or *sync by file time*
(phones stamp the file at the end of the recording), or type the offset.

## Testing on the robot

Floor: flat, a few metres free, the same floor you want to use later. Battery charged.
Tape measure, painter's tape for marks.

1. Update and restart the robot (the new node needs a build):
   ```bash
   cd ~/mcdog && git pull && pip3 install --break-system-packages -e "python[policy,web]"
   cd ros2 && colcon build --symlink-install && sudo systemctl restart mcdog
   ros2 topic hz /odom                         # ~25 Hz
   ros2 topic echo --once /odometry_node/state # pose, stance feet, calibration
   ```
2. Phone: `http://mcdog.local:8080` → **Stand** → **Go** tab → **Reset pose**.
   Without driving, push the robot by hand: nothing may change (not walking = not integrating).
3. Mark the start: tape at the front feet (or the nose) and along the side of the body.
4. **Forward:** ↑ 1 m. When it stands, measure the distance from the start mark along the
   start direction, enter it under *Results* (m) → *save*. Repeat 3-5 times (Reset pose and new
   marks each time, or measure from the previous mark). Also try ↓ 1 m (backward) and ↑ 2 m.
5. **Sideways:** ← 0.3 m and → 0.3 m, measure the sideways distance.
6. **Turns:** a tape line on the floor along the body. ⟲ 360° and ⟳ 360°: how many degrees off
   is it at the end (overshoot = more than 360)? Enter the turned angle, e.g. `350` or `372`.
   Then 90° and 180°.
7. **Calibration:** each measured result shows the factor it implies; *Calibration* shows the
   median of the last 5 per factor. *use suggestions* → check → *Set factors* (saved on the
   robot in `~/.local/share/mcdog/odometry.yaml`). Repeat 4-6: the measurements should now land
   within a few percent of the target.
8. **Combined:** *square 1 m* and *there and back*: how far from the start mark does it end
   (x / y / heading)? Write it into the *Note* of the Tests tab.

Also note what you see: does it walk straight (sideways drift, heading)? Does it overshoot or stop
early? Different at another speed (0.1 vs 0.25 m/s)? Some ideas what to change:

| observation | try |
|---|---|
| every move short / long by the same % | that is the factor (step 7) |
| error depends on the speed | calibrate at the speed you will use, or slower moves |
| stops early / overshoots by a few cm or degrees | `web.goals.params.lag` / `w_lag` (s) up / down (the slow correction pass hides a short stop; see `corrections` in the results) |
| does not start, or "no progress" | `v_min` / `w_min` up: the policy steps in place for small commands |
| wanders sideways / turns while moving forward | the heading is held by the IMU; check *heading* in the results, `heading_gain` |
| *stance* in the Go tab is often not a diagonal pair | swing too low: `odometry.contact_band` down (e.g. 0.008) |
| legs much worse than `cmd` | `odometry.source: cmd`, then calibrate again |

All goal events are in the test log `~/act_tests/web_tests.jsonl` (`goal_start`, `goal` per step
with target / estimated / cmd_estimated / dx / dy / dyaw_deg / calibration, `goal_measured`,
`goal_end`, `odom_calibration`, `odom_reset`):

```bash
jq -c 'select(.event=="goal" or .event=="goal_measured") | [.time, .event, .label, .target, .estimated, .cmd_estimated, .measured, .calibration]' ~/act_tests/web_tests.jsonl
```

## Without the robot

```bash
mcdog-web --dummy                                  # Go tab against a simulated robot (perfect odometry)
python sim/mujoco/odometry_test.py                 # leg odometry vs MuJoCo ground truth (crawl gait)
pytest python/tests/test_odometry.py python/tests/test_goto.py python/tests/test_web_goals.py
```

Code: `python/mcdog/odometry.py` (estimator), `python/mcdog/goto.py` (closed-loop moves),
`python/mcdog/web/goals.py` (Go tab, results, calibration suggestions), `python/mcdog/web/static/go.js`,
`ros2/mcdog_control/mcdog_control/odometry_node.py`.

## Later

- foot contact from the servo load instead of the foot height
- fuse with a camera (visual odometry, ArUco markers at the dock) or a 2D LiDAR for SLAM; `/odom`
  and TF `odom -> base_link` are already what the ROS navigation stack expects
