# Web remote control

Drive the robot from a phone browser: two joysticks (move, turn), modes, emotes, video.
The robot serves the app itself, so there is no app store, no cloud, no internet needed.

```
phone browser  ──WebSocket (joystick 20 Hz, modes, emotes, poses)──▶  web_node (on the Pi)
               ◀──status 5 Hz (mode, battery, joints, temperatures)──        │
               ──HTTP: app, /api/emotes, /api/model ─────────▶      │ /cmd_vel, policy_node/{stand,walk,sit,stop}
               ◀──video (MediaMTX WebRTC / MJPEG, later)────        ▼ policy_node/{emote,pose}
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
| right stick | turn (left/right) |
| speed slider | scales both sticks (full deflection = `web.ranges` in `config/robot.yaml`) |
| Stand / Walk / Sit | modes of the policy node (walk needs a policy, see deployment) |
| Get up | getting-up policy (`recovery_deploy`, Mcdog-Recovery-v0) from idle or fallen; Stand while lying tilted does the same |
| **STOP** | **E-STOP**: torque off at the servo driver (`servo_bridge/estop`), from every connected device (also in the side panel, space / Esc on a keyboard). Latched: a red banner stays until **Release**; after that the torque is still off until Stand |
| center view | live video if configured, otherwise a 3D view of the robot's current pose, body tilted by the IMU (drag to rotate) |
| header | mode, battery (V and ~% of a 3S LiPo at rest, yellow below `safety.low_voltage`, red below `min_voltage`), max servo temperature |

**Gamepad:** any controller the browser sees (Bluetooth to the phone, USB to a laptop). Left stick
move, right stick turn, **A** stand, **B** walk, **X** sit, **Y** / **Start** STOP. A 🎮 in the header
shows that it is connected. Touching a stick on screen overrides it.

The screen is kept on while the app is open (Wake Lock), so the screen lock does not trigger
the deadman in the middle of a walk. STOP vibrates the phone as a confirmation.

**Side panel** (header buttons):

| Tab | |
|---|---|
| Emotes | play, edit (opens it in the pose editor), delete saved ones |
| Pose | 3D preview + a slider per joint, mirror left = right / front = hind, keyframes, save as emote |
| Status | System (battery V and ~%, CPU temperature and load, undervoltage / throttling, Wi-Fi signal, uptime, **Power off robot**), joint angles and servo temperatures, connected devices |
| IMU | the IMU as a 3D box with its x/y/z axes, live in roll, pitch and yaw (20 Hz), with gyro, gravity direction and data age (STALE when it stops) |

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

## Emotes

An emote is a list of keyframes (joint poses + duration), played from the stand pose and
back to it. Built-in ones: `config/emotes/*.yaml` (bow, nod, sit, wave). Saved ones:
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
python sim/mujoco/emote_test.py            # all: tilt, ground contacts, torque
python sim/mujoco/emote_test.py wave --view
```

| Emote | max tilt | peak torque | ground contact |
|---|---|---|---|
| bow | 17° | 44 % | feet only |
| nod | 13° | 34 % | feet only |
| sit | 19° | 40 % | hind shanks (intended) |
| wave (experimental) | 8° | 65 % (waving leg) | feet only |

Rules of thumb: keep the peak torque under ~70 % of stall, shift the body away from a leg
before lifting it, and move slowly (≥ 0.3 s per keyframe).

## Video (prepared)

The app shows the stream configured in `config/robot.yaml`:

```yaml
web:
  video:
    url: http://<robot-ip>:8889/cam     # MediaMTX WebRTC page
    kind: webrtc                         # or mjpeg for an MJPEG URL (<img>)
```

Recommendation: Raspberry Pi Camera Module 3 (or a USB camera) with
[MediaMTX](https://github.com/bluenviron/mediamtx). It reads the Pi camera directly
(`source: rpiCamera`) and serves WebRTC with ~200 ms latency, which works in every phone
browser. MJPEG (e.g. `ustreamer`) is simpler but has more latency and needs more bandwidth.

## API (for scripts or a future native app)

| | |
|---|---|
| `GET /api/config` | joystick ranges, video, joints, limits |
| `GET /api/model` | kinematic skeleton for 3D views (joint origins, axes, body box, stand pose) |
| `POST /api/mode/{stand,walk,sit,recover,stop}` | change mode |
| `POST /api/estop/{on,off}` | latched E-STOP / release |
| `GET /api/emotes`, `GET/PUT/DELETE /api/emotes/{name}`, `POST /api/emotes/{name}/play` | emotes |
| `GET /api/pose` | current joint angles (deg) |
| `WS /ws` | `{"t":"joy","x":..,"y":..,"r":..,"speed":..}`, `{"t":"mode","mode":..}`, `{"t":"estop","on":true|false}`, `{"t":"emote","name":..}`, `{"t":"pose","pose_deg":{..}}`; status (mode, battery, joint angles, temperatures) pushed back |

Code: `python/mcdog/web/` (server and protocol, app in `static/`), `python/mcdog/emotes.py`,
`ros2/mcdog_web/` (ROS 2 backend), `sim/mujoco/emote_test.py`.

## Ideas for later

- tilt control with the phone's motion sensors
- plots of currents / temperatures over time, recording runs from the app
- sounds, LEDs, "follow me" with the camera
