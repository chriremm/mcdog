# vendor/: CAD of bought parts

Models of the parts in [`hardware/BOM.md`](../../hardware/BOM.md), for fitting them into
the SolidWorks assembly. Units are mm. Nothing in the simulation, ROS or the tests reads
these files.

## In the repository

| File | Part | Source | Kind |
|---|---|---|---|
| `raspberry_pi_5_reference_v1.1.obj` | Raspberry Pi 5 | official model from the [Raspberry Pi Product Information Portal](https://pip.raspberrypi.com/categories/892-raspberry-pi-5), **MIT**, see [License](#license) | vendor model |
| `waveshare_bus_servo_driver_hat_a.step.zip` | Waveshare Bus Servo Driver HAT (A), 64 MB unzipped | modeled for this project after the [Waveshare wiki](https://www.waveshare.com/wiki/Bus_Servo_Driver_HAT_(A)) | own model |
| `waveshare_bus_servo_adapter_a.step.zip` | Waveshare Bus Servo Adapter (A), 27 MB unzipped | modeled for this project after the [Waveshare wiki](https://www.waveshare.com/wiki/Bus_Servo_Adapter_(A)) | own model |
| `MR126ZZ_6x12x4.step` | ball bearing MR126ZZ | ISO 6 × 12 × 4 mm, origin at the center, axis z | envelope |
| `dfrobot_sen0374_bno055.step` (+ `.SLDASM`, `COMPOUND*.SLDPRT`) | DFRobot SEN0374 BNO055 IMU | [DFRobot wiki](https://wiki.dfrobot.com/BNO055_Intelligent_9_Axis_Sensor_Module_SKU_SEN0374) drawing: PCB 19 × 21 × 1.6, 2 × ⌀2 holes 16 mm apart, chip 5.2 × 3.8 mm; SolidWorks import of the envelope | envelope |
| `lipo_gensace_2200_3s_106x34x21.step` | Gens Ace G-Tech Soaring 2200 mAh 3S | shop data 106 × 34 × 21 mm, leads not modeled | envelope |
| `elko_1000uF_25V_d10x17.step` | electrolytic capacitor 1000 µF 25 V | shop data ⌀10 × 17 mm, leads not modeled | envelope |

**Envelope** = a simple solid made for this project from the datasheet dimensions, good
for space claims and hole positions, not for detail. Measure the real part before
relying on it. The two Waveshare models are stored zipped (too big for plain git): unzip
them in place, the unzipped `.step` files are in `.gitignore`.

## Download yourself

The servo model comes from the GrabCAD community library, whose terms of use do not allow
re-uploading it elsewhere, so it is not in the repository (and is in `.gitignore`).
Download it yourself and save it here under the given name. The list is also in
[`third_party.yaml`](third_party.yaml); `python tools/vendor_cad.py` shows which are missing.

| Save as | Part | Where |
|---|---|---|
| `sts3215.step` | Feetech STS3215 servo | community model "Servo-motor_STS3215 v10" on [GrabCAD](https://grabcad.com/library?query=sts3215), or Waveshare's [ST3215 model](https://www.waveshare.com/wiki/ST3215_Servo) → Resources → 3D Module |

No CAD yet for: the third-party Pi 5 heatsink, XT60 connectors, the inline fuse holder.

## License

The files here are not all under the repository license.

- Raspberry Pi 5 model: © Raspberry Pi Ltd, MIT license, from the
  [Raspberry Pi Product Information Portal](https://pip.raspberrypi.com/categories/892-raspberry-pi-5).
  The license text and disclaimer are in `raspberry_pi_5_LICENSE.txt` and must stay with the
  model. Raspberry Pi provides it for guidance only, without a guarantee of accuracy.
- Envelope and Waveshare board models: made for this project, under the repository hardware
  license (CERN-OHL-P-2.0).
- STS3215 servo model: not included (GrabCAD terms of use), see [Download yourself](#download-yourself).
