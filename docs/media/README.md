# Media for the project website / showcase

Ready-to-use figures (PNG, light and dark theme). Each entry says what it shows, where the data
comes from and how to regenerate it.

| File | Shows | Source |
|---|---|---|
| `servo_step_response_light.png`, `servo_step_response_dark.png` | How fast a Feetech STS3215 joint follows a 20° step: the servo's own position mode (~60 ms dead time, then a fixed acceleration ramp, 90 % after 366 ms) vs. PWM mode with the PD loop on the Raspberry Pi (90 % after 116 ms, 3x faster, no overshoot). Measured on the real robot, right hind knee, leg in the air. | 2026-11-07, `tools/gain_test.py step/pwm`, plotted with `tools/plot_gain_test.py --showcase`. Numbers and context: [sim2real.md](../sim2real.md#position-mode-vs-pwm-mode-measured-2026-11-07) |

Suggested caption: *"The servo firmware waits ~60 ms and then ramps with a fixed acceleration. Driving
the motor's PWM directly from the Raspberry Pi makes the same joint three times faster."*
