# Web remote control

Drive the robot from a phone browser: two joysticks (move, turn), modes, emotes, video.
The robot serves the app itself, so there is no app store, no cloud, no internet needed.

<p><img src="media/real_emotes.gif" width="200" alt="the four emotes: bow, wiggle, sit, wave"> <img src="media/real_square_odometry.gif" width="400" alt="goal 1 m square next to the odometry log"></p>
<sub>Left: the four emotes (bow, wiggle, sit, wave), 2x. Right: the Go tab's "1 m square" goal next to the robot's odometry log, 4x.</sub>

```
phone browser  ──WebSocket (joystick 20 Hz, modes, emotes, poses, goals)──▶  web_node (on the Pi)
               ◀──status 5 Hz (mode, battery, joints, temperatures)──        │
               ──HTTP: app, /api/emotes, /api/model ─────────▶      │ /cmd_vel, policy_node/{stand,walk,sit,stop}
               ◀──video (MJPEG from mcdog-camera :8081)───        ▼ policy_node/{emote,pose}
                                                              policy_node → servo_bridge
```

## Start

On the robot it starts with the rest (`web:=false` turns it off):

```bash
pip3 install --break-system-packages -e "python[web,policy]"
ros2 launch mcdog_bringup robot.launch.py deploy:=$HOME/policies/flat/deploy.yaml
```

Open `http://<robot-ip>:8080` (or `http://mcdog.local:8080` with mDNS) on the phone, in the
same Wi-Fi or with the Pi as hotspot. "Add to home screen" installs it as a full-screen app.

Without robot and without ROS (develop the app, try emotes on a simulated state machine):

```bash
pip install -e "python[web]"
mcdog-web --dummy            # http://localhost:8080
```

## Using it

**Drive view**

| Control | Does |
|---|---|
| left stick | move: up = forward, sideways = sideways |
| turn slider | turn left / right: one axis, so a slider that springs back to the middle instead of a stick |
| speed slider | scales both sticks (full deflection = `web.ranges` in `config/robot.yaml`) |
| Stand / Walk / Sit | modes of the policy node (walk needs a policy, see deployment) |
| Get up | getting-up policy (`recovery_deploy`, Mcdog-Recovery-v0) from idle or fallen; Stand while lying tilted does the same |
| **STOP** | **E-STOP**: torque off at the servo driver (`servo_bridge/estop`), from every connected device (also in the side panel, space / Esc on a keyboard). Latched: a red banner stays until **Release**; after that the torque is still off until Stand. If the STOP does not get through (no connection, no answer within 4 s, refused) a dark red **E-STOP FAILED** banner says to hold the robot and pull the battery, with *STOP again* |
| behind the sticks | camera ([camera.md](camera.md)), map, or a 3D view of the robot's current pose, body tilted by the IMU (drag to rotate), arranged by the layout (below) |
| screen | the controls sit in a column left (modes, move stick) and right (STOP, speed, turn slider) of the stage, in portrait below it; nothing lies on the picture. The stage shows cards: |
| layout switch (header) | **camera** as large as the stage allows at its own aspect (at most 1.25 × its pixels: a 640 × 480 stream gets blurry when blown up) + small map · **split** camera and map side by side or one above the other · **map** over the stage + small camera · **3d** the robot (kinematics). A tap on the small corner view makes it the big one; `V` / `Shift+V` on a keyboard, R3 or the touchpad on the controller. Remembered per phone, `?layout=map` in the URL |
| header | mode, battery (V and ~% of a 3S LiPo at rest, yellow below `safety.low_voltage`, red below `min_voltage`), max servo temperature |

**Gamepad** (`static/gamepad.js`): a PS5 DualSense or any controller the browser sees with the
standard mapping (Bluetooth to the phone, USB to a laptop; Chrome shows it only after the first
button press). Nothing changes on the robot: the sticks send the same joystick messages as the
touch sticks, so deadman, lease and STOP work the same.

| DualSense | |
|---|---|
| left stick | move (radial dead zone 0.12) |
| right stick | turn |
| ✕ / ○ / □ | Stand / Walk / Sit |
| △, Options or L1 + R1 | **E-STOP** (as the STOP button, the controller rumbles) |
| Create | Stop goal (Go tab); moving a stick stops a goal too |
| D-pad ↑ / ↓ | speed slider +/- 10 % |
| L2 / R2 | emote bow / wave (from Stand, back to Stand) |
| D-pad ← / → | emote nod / sit |
| R3 / touchpad | next layout (camera, split, map, 3d) |

A 🎮 in the header shows that it is connected. Tap it for this list: pressed buttons light up, and
while it is open the robot ignores the controller (only E-STOP works). A message pops up when it
connects or disconnects. The controller drives only while the page is visible; when it
disconnects the sticks are zero at once. Touching a stick on screen overrides it.

The screen is kept on while the app is open (Wake Lock), so the screen lock does not trigger
the deadman in the middle of a walk. STOP vibrates the phone as a confirmation.

**Side panel** (header buttons):

| Tab | |
|---|---|
| Go | closed-loop moves on the leg odometry: 0.5 / 1 / 2 m forward, back, sideways, turn 90° / 180° / 360°, test patterns, Stop goal, path view, measured values and calibration factors ([odometry.md](odometry.md)) |
| Emotes | play, edit (opens it in the pose editor), delete saved ones |
| Pose | 3D preview + a slider per joint, mirror left = right / front = hind, keyframes, save as emote |
| Status | System (battery V and ~%, CPU temperature and load, undervoltage / throttling, Wi-Fi signal, uptime, **Power off robot**), joint angles and servo temperatures, connected devices |
| IMU | the IMU as a 3D box with its x/y/z axes, live in roll, pitch and yaw (20 Hz), with gyro, gravity direction and data age (STALE when it stops) |
| Tests | test settings: walking policy, PWM joint gains (presets or by hand), recording, notes, test log ([below](#test-settings)) |

**Pose editor:** the 3D view shows the edited pose (colored) over the robot's current pose
(grey). With **live on robot** (from Stand) the robot follows the sliders, rate limited to
1.5 rad/s and clamped to the joint limits; Stand or Sit ends it, STOP switches the torque off.
*Add keyframe* stores the slider pose with its duration / hold, *load* / *set* edit a keyframe,
*preview* animates the keyframes in the 3D view only, *Save* stores the emote on the robot.
Without "live" nothing moves: emotes can be built at the desk and tried later.

Safety built in:

- **Deadman:** no joystick message for `web.deadman` (0.3 s) → velocity 0. Locking the phone,
  losing Wi-Fi or closing the tab stops the robot.
- **One driver:** the device that moved its stick last drives, others see "another device
  drives" until it is idle for `web.lease` (1 s). STOP always works for everyone.
- The policy node additionally clips the command to the ranges the policy was trained with
  and has its own command timeout.
- Optional shared secret: `web.token` in `config/robot.yaml`, then open
  `http://<robot>:8080/?token=...`. Only meant against curious people in the same network.
  For anything more, put it behind a VPN.

## Test settings

The **Tests** tab is for trying policies and joint gains on the robot. Every test gets logged,
so it can be evaluated later with nothing else at hand.

> Use **kp ≤ 5.5**: kp 7 / kd 1.3 already starts an 8-9 Hz limit cycle on the HAA joints (gain
> sweep 2026-11-07, robot held in the air, docs/sim2real.md); raise kd together with kp. Each policy was trained with kp / kd ±20 % around the `stiffness` /
> `damping` in its deploy.yaml (before 2026-11-07: 3.64 / 0.64, since then 4.4 / 0.77). Outside that
> the robot may shake: keep the **STOP** at hand.

| Section | |
|---|---|
| Recording | **Start recording** runs `tools/actuator_test.py record --out ~/act_tests/web_<date_time> --seconds N` on the Pi (every PWM control cycle, joint_commands, cmd_vel, mode / policy / gain changes), **Stop** ends it with SIGINT and keeps the data. The text in *Note* goes with the start. A restart of the web app also stops it cleanly |
| Walking policy | every `~/policies/*/deploy.yaml` (except `current`, `recovery`, `fallback`), with its task, IMU or not, trained kp/kd and forward speed range. **load** switches it at runtime, **only in idle** (Sit first; web app and policy_node both refuse it otherwise). *keep after a restart* also points `~/policies/current` at it, otherwise the next start of mcdog uses the old one again |
| PWM joint gains | the gains in use (from `/servo_bridge/pwm_gains`) and which preset they are; preset buttons from `control.pwm.presets` in `config/robot.yaml`; kp / kd / back-EMF by hand (yellow: outside ±20 % of the `stiffness` / `damping` in the deploy.yaml of the policy in use, `actuator.stiffness` / `damping` if it has none; red: kp above 5.5; back-EMF below 1 = v1-like plain PD, also yellow; all ask before setting; the preset name matches on kp, kd and back-EMF). **default** = `control.pwm` kp / kd / backemf (4.4 / 0.77 / 1). Out-of-range values (kp 0.5-12, kd 0-2.5, back-EMF 0-1) are refused by servo_bridge, the reason shows up. Gains go back to the config values when mcdog restarts |
| Note | free text into the log, e.g. "shakes when walking backward" |
| Test log | the last 30 entries, newest first, refused requests in red |

Folders: `web.tests.policies_dir` (`~/policies`) and `web.tests.log_dir` (`~/act_tests`) in
`config/robot.yaml`.

**How it works:** the policy is switched with the `deploy` parameter of policy_node
(`ros2 param set /policy_node deploy ~/policies/s1_asym/deploy.yaml` does the same; policy.onnx next
to it; a different `control_dt` needs a restart), the latched topic `/policy_node/deploy` carries
the path in use. The gains are the servo_bridge parameters `pwm_kp`, `pwm_kd`, `pwm_backemf`, set
together (SetParametersAtomically). Changes made outside the app (`ros2 param set`) are logged too.

**Test log** `~/act_tests/web_tests.jsonl`, one JSON object per line. Every line carries the
context: time, `policy` (deploy.yaml), `gains`, `preset` (name, or null when set by hand), `mode`,
`recording` (the .npz running at that moment, or null), plus the event fields:

| event | fields | |
|---|---|---|
| `mode` / `policy` / `gains` | `from`, `to` | what changed (also from outside the app) |
| `set_policy` / `set_gains` | `name`, `keep` / `requested`, `requested_preset`; `ok`, `msg` | requests from the app, also the refused ones |
| `record_start` / `record_stop` | `file`, `seconds`, `text` / `how` (stopped / ended), `returncode`, `bytes` | recordings; the recorder output goes to the `.log` next to the `.npz` |
| `note` | `text` | your notes |
| `estop` | `on`, `ok`, `msg` | STOP / Release |

```bash
# on the Pi or after scp: the tests with their notes
jq -c 'select(.event=="note" or .event=="record_start") | [.time, .policy, .preset, .gains, .recording, .text]' ~/act_tests/web_tests.jsonl
python3 tools/actuator_test.py stats ~/act_tests/web_2026-11-07_21-57-35.npz
```

## Emotes

An emote is a list of keyframes (joint poses + duration), played from the stand pose and
back to it. Built-in ones: `config/emotes/*.yaml` (bow, circle, nod, pee, sit, wave). Saved ones:
`~/.local/share/mcdog/emotes/` on the robot (or `$MCDOG_EMOTES`).

```yaml
name: bow
description: Play bow - front down, hind up.
allow_contact: []              # bodies besides the feet that may touch the ground (sim check)
keyframes:
  - duration: 1.0              # s to reach the pose
    hold: 1.0                  # s to stay
    pose_deg:                  # degrees; missing joints keep the stand pose
      LF_HFE: 63               # full joint name ...
      KFE: -80                 # ... or a joint type for all four legs (full names win)
```

**Building emotes in the app:** Pose tab, set the sliders (or *from robot* after posing the legs
by hand with the torque off), *Add keyframe* for every pose, *preview*, name, *Save*. Emotes are
validated against the joint limits. *edit* on any emote loads it into the editor (built-in
ones are saved as a copy).

**Check new emotes in simulation first:**

```bash
python sim/mujoco/emote_test.py                  # all: tilt, support margin, clearance, torque, contacts
python sim/mujoco/emote_test.py wave --view
python sim/mujoco/emote_test.py --robust         # also on perturbed robots (CoM, payload, soft servos, slippery)
python sim/mujoco/emote_test.py pee --video out/ # out/pee.mp4 + contact sheet out/pee.png
# the same with the PWM servo model the policies are trained with (Isaac Lab env), + renders
python sim/isaaclab/scripts/emote_sim.py --headless --video out/
```

The **support margin** is the distance of the centre of mass, projected on the floor, to the edge
of the polygon of the feet on the ground (once the contacts settled for 0.1 s): the number that
says how close an emote on three legs is to tipping over. The real robot is not the nominal
model, so keep it >= 3-4 cm in `--robust` too.

MuJoCo (`emote_test.py --robust`, 2026-11-28):

| Emote | max tilt | support margin (worst variant) | lowest part | peak torque | ground contact |
|---|---|---|---|---|---|
| bow | 30° | 7.4 cm (5.8) | front shanks 2 cm | 68 % | feet only |
| circle | 8° | 5.6 cm (4.0) | hind shanks 1 cm | 41 % | feet only |
| nod | 12° | 9.1 cm (8.3) | 2.3 cm | 33 % | feet only |
| pee | 9° (body roll) | 4.5 cm (4.2) | 2.3 cm | 63 % | feet only |
| sit | 18° | 5.2 cm (3.9) | hind thighs 0.9 cm | 44 % | hind shanks (intended) |
| wave | 2° | 4.9 cm (3.6) | RH shank 0.9 cm | 76 % (lifting the paw) | feet only |

The old wave (until 2026-11) had a margin of -1 cm: the body moved only sideways and the paw
reached forward, so the centre of mass sat on the diagonal of the three standing feet and the
robot sometimes fell forward onto the paw.

Rules of thumb: keep the peak torque under ~75 % of stall, shift the body away from a leg
before lifting it (back and to the side for a front leg, forward and to the side for a hind
leg; ~3-4.5 cm), lift the foot straight up first and put it down where it took off (otherwise
the feet fight each other and slide), and move slowly (>= 0.3 s per keyframe, short keyframes
only for small motions). Poses that move the body over fixed feet come out of leg inverse
kinematics, not slider guesses: the comments in `wave.yaml`, `pee.yaml` and `circle.yaml` say
how they were made.

## Video

The drive view shows the camera of the camera service ([camera.md](camera.md)): MJPEG from
`mcdog-camera` on port 8081, configured in `config/robot.yaml`:

```yaml
web:
  video:
    url: ":8081/stream.mjpg"   # ":port/path" = the same host as the app; or a full URL
    kind: mjpeg                # or webrtc for an embedded page (e.g. MediaMTX)
```

The layout switch in the header picks camera, split, map or 3D robot. Without the camera service
the 3D robot stands in for the camera picture.

## Map (`static/map.js`, `static/layout.js`)

The robot from above: its path (green, older parts fainter), the camera's field of view, grid and
scale. North up = x forward at the last odometry reset, like the Go tab. Following the robot by
default; drag pans, pinch / wheel zooms, double tap or **center** follows again. After a reload
the path so far comes back from the newest track.

Where the pose comes from, the first that is there (the badge top left says which):

| | |
|---|---|
| `status.slam` | SLAM ([slam.md](slam.md)): once `aligned` to the leg odometry and `tracking`, its `x, y, yaw` in the odometry frame; until then the badge says `odometry · slam <state>`. Map points from `GET /api/slam/points` (`[[x, y, height], ...]`), every 2 s while a map is visible |
| `status.odometry` | the leg odometry |
| `?demo=1` | a made-up 7 × 5 m room: walls and furniture appear where the camera looks, to try the map without SLAM (`mcdog-web --dummy`, then `http://localhost:8080/?demo=1`) |

## API (for scripts or a future native app)

| | |
|---|---|
| `GET /api/config` | joystick ranges, video, joints, limits |
| `GET /api/model` | kinematic skeleton for 3D views (joint origins, axes, body box, stand pose) |
| `POST /api/mode/{stand,walk,sit,recover,stop}` | change mode |
| `POST /api/estop/{on,off}` | latched E-STOP / release |
| `GET /api/tests` | test settings: policies, policy in use / after restart, gains, presets, recording, log tail |
| `POST /api/tests/policy` `{"name", "keep"}` | load a walking policy (idle only) |
| `POST /api/tests/gains` `{"kp", "kd", "backemf"}` \| `{"preset"}` \| `{"reset": true}` | PWM gains |
| `POST /api/tests/record` `{"action": "start", "seconds", "note"}` \| `{"action": "stop"}` | recording |
| `POST /api/tests/note` `{"text"}` | note into the test log |
| `GET /api/goals` | Go tab: odometry, goal status, results, calibration, suggestions |
| `POST /api/goals/start` `{"steps": [{"move": [x, y]} \| {"turn": deg}], "speed", "turn_speed", "stand_after"}` | closed-loop moves (from Stand or Walk), [odometry.md](odometry.md) |
| `POST /api/goals/stop`, `POST /api/goals/measure` `{"id", "measured"}` | stop a goal; what the tape measure said for a step |
| `POST /api/odometry/reset`, `POST /api/odometry/calibration` `{"forward", "lateral", "yaw"}` | pose to 0; calibration factors |
| `GET /api/emotes`, `GET/PUT/DELETE /api/emotes/{name}`, `POST /api/emotes/{name}/play` | emotes |
| `GET /api/pose` | current joint angles (deg) |
| `WS /ws` | `{"t":"joy","x":..,"y":..,"r":..,"speed":..}`, `{"t":"mode","mode":..}`, `{"t":"estop","on":true|false}`, `{"t":"emote","name":..}`, `{"t":"pose","pose_deg":{..}}`, `{"t":"goal","steps":[..]}`, `{"t":"goal_stop"}`; status (mode, battery, joint angles, temperatures) pushed back |

Code: `python/mcdog/web/` (server and protocol, test settings in `testing.py`, Go tab in `goals.py` + `static/go.js`, app in `static/`), `python/mcdog/emotes.py`,
`ros2/mcdog_web/` (ROS 2 backend), `sim/mujoco/emote_test.py`, `sim/isaaclab/scripts/emote_sim.py`.

## Ideas for later

- tilt control with the phone's motion sensors
- plots of currents / temperatures over time
- sounds, LEDs, "follow me" with the camera
