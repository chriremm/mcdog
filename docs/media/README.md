# Media for the project website / showcase

Ready-to-use figures (PNG, light and dark theme). Each entry says what it shows, where the data
comes from and how to regenerate it.

| File | Shows | Source |
|---|---|---|
| `servo_step_response_light.png`, `servo_step_response_dark.png` | How fast a Feetech STS3215 joint follows a 20° step: the servo's own position mode (~60 ms dead time, then a fixed acceleration ramp, 90 % after 366 ms) vs. PWM mode with the PD loop on the Raspberry Pi (90 % after 116 ms, 3x faster, no overshoot). Measured on the real robot, right hind knee, leg in the air. | 2026-11-07, `tools/gain_test.py step/pwm`, plotted with `tools/plot_gain_test.py --showcase`. Numbers and context: [sim2real.md](../sim2real.md#position-mode-vs-pwm-mode-measured-2026-11-07) |

Suggested caption: *"The servo firmware waits ~60 ms and then ramps with a fixed acceleration. Driving
the motor's PWM directly from the Raspberry Pi makes the same joint three times faster."*

## Real robot, 2026-11-26

Phone videos (iPhone, living-room parquet), cut to 2:3 portrait. GIFs for READMEs, the full clips (MP4,
720x1080, no audio, with poster and description) are in [`site/assets/video`](../../site/assets/video/README.md).

| GIF | Shows | Clip |
|---|---|---|
| <img src="real_walk.gif" width="150"> | walking forward (free drive), 1.5x speed | `9366_gehen-vorwaerts.mp4` |
| <img src="real_sideways.gif" width="150"> | walking sideways, 1.5x | `9370_seitlich-gehen.mp4` |
| <img src="real_getup.gif" width="150"> | getting up from lying on its side (recovery mode), then walking, 1.3x | `9369_aufstehen-recovery-dann-gehen.mp4` |
| <img src="real_wave.gif" width="150"> | the wave emote | `9373_emote-winken.mp4` |
| <img src="real_emotes.gif" width="150"> | all four emotes from the web app: bow, wiggle, sit, wave, 2x | `9373_emotes-verbeugen-wackeln-sitzen-winken.mp4` |
| <img src="real_ps5.gif" width="150"> | forward and backward with a PS5 controller, 1.5x | `7987_ps5-vorwaerts-rueckwaerts.mp4` |
| <img src="real_square_odometry.gif" width="300"> | goal "1 m square" from the web app's Go tab, next to the robot's own odometry log (closes within ~15 cm), 4x | `9371_quadrat-1m_mit-track.mp4` |
| <img src="real_turn360_odometry.gif" width="300"> | goals "turn 360° left" and "turn 360° right", with the logged IMU yaw, 3x | `9374_drehen-360-links-rechts_mit-track.mp4` |

Regenerate a GIF from a clip (10 fps, 64-colour palette, denoised so the parquet does not blow up the size):

```bash
ffmpeg -ss 1 -t 7 -i site/assets/video/9366_gehen-vorwaerts.mp4 -filter_complex \
  "setpts=PTS/1.5,fps=10,scale=200:-2:flags=lanczos,hqdn3d=4:3:6:6,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none" \
  -loop 0 docs/media/real_walk.gif
```
