# Videos of the real robot (2026-11-26)

Recorded with an iPhone on the living-room floor, driven from the web app and a PS5 controller (logged runs: policy v7.8_1118_airvar).
All clips are cut to the same portrait format **2:3, 720x1080**, H.264, 30 fps, **no audio**
(ready for `<video autoplay muted loop playsinline>`), each with a poster `.jpg` (frame at 0.3 s).
The `_mit-track` clips are 960x720: the phone video on the left and the robot's own log
on the right, in sync.

| File | Shows | Length |
|---|---|---|
| `9371_quadrat-1m.mp4` | goal "1 m square": 1 m forward, turn left 90°, four times | 46 s |
| `9371_quadrat-1m_mit-track.mp4` | the same with the path from on-board odometry (closes within ~15 cm, yaw 366°) | 45 s |
| `9374_drehen-360-links-rechts.mp4` | goal "turn 360° left", then "turn 360° right" | 30 s |
| `9374_drehen-360-links-rechts_mit-track.mp4` | the same with the logged yaw angle as a dial | 30 s |
| `9373_emotes-verbeugen-wackeln-sitzen-winken.mp4` | the four emotes from the web app: bow, wiggle, sit, wave | 25 s |
| `9373_emote-winken.mp4` | wave only | 5 s |
| `9366_gehen-vorwaerts.mp4` | walking forward (free drive) | 13 s |
| `9370_seitlich-gehen.mp4` | walking sideways | 11 s |
| `9369_aufstehen-recovery-dann-gehen.mp4` | getting up from lying on its side (recovery mode), then walking | 8 s |
| `9360_gehen-und-drehen.mp4` | walking and turning | 17 s |
| `7987_ps5-vorwaerts-rueckwaerts.mp4` | forward and backward with the PS5 controller | 11 s |
| `7988_ps5-drehen.mp4` | turning with the PS5 controller | 19 s |
| `9355_stehen-1.mp4`, `9356_stehen-2.mp4` | standing (2 s Live Photo clips); stills in `../photo/` | 2 s |

`*.track.csv` (9371, 9374): the robot's log for the plain clip, `t_video` = seconds from the start of
the `.mp4`, `x`/`y` in m (odometry, reset at each goal), `yaw_deg` from the IMU, `track` = log id.
Video and log are aligned via the phone's `creation_time` and the Pi's NTP clock (about ±0.5 s).

Uncut originals, lossless cuts and 1080x1620 masters with sound are kept outside the repository.
