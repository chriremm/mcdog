# vendor/: CAD of bought parts

STEP files of the parts in [`hardware/BOM.md`](../../hardware/BOM.md), for fitting them into
the SolidWorks assembly. Units are mm.

The three large vendor models are stored zipped (78, 64 and 27 MB unzipped, too big for
plain git). Unzip them in place; the unzipped `.step` files are in `.gitignore`.

| File | Part | Source | Kind |
|---|---|---|---|
| `sts3215.step` | Feetech STS3215 servo | Feetech | vendor model |
| `raspberry_pi_5.step.zip` | Raspberry Pi 5 | [datasheets.raspberrypi.com](https://datasheets.raspberrypi.com/rpi5/RaspberryPi5-step.zip), MIT, see `raspberry_pi_5_LICENSE.txt` | vendor model, 78 MB |
| `waveshare_bus_servo_driver_hat_a.step.zip` | Waveshare Bus Servo Driver HAT (A) | [Waveshare wiki](https://www.waveshare.com/wiki/Bus_Servo_Driver_HAT_(A)) | vendor model, 64 MB |
| `waveshare_bus_servo_adapter_a.step.zip` | Waveshare Bus Servo Adapter (A) | [Waveshare wiki](https://www.waveshare.com/wiki/Bus_Servo_Adapter_(A)) | vendor model, 27 MB |
| `MR126ZZ_6x12x4.step` | ball bearing MR126ZZ | ISO 6 × 12 × 4 mm, origin at the center, axis z | envelope |
| `dfrobot_sen0374_bno055.step` | DFRobot SEN0374 BNO055 IMU | [DFRobot wiki](https://wiki.dfrobot.com/BNO055_Intelligent_9_Axis_Sensor_Module_SKU_SEN0374) drawing: PCB 19 × 21 × 1.6, 2 × ⌀2 holes 16 mm apart, chip 5.2 × 3.8 mm | envelope |
| `lipo_gensace_2200_3s_106x34x21.step` | Gens Ace G-Tech Soaring 2200 mAh 3S | shop data 106 × 34 × 21 mm, leads not modeled | envelope |
| `elko_1000uF_25V_d10x17.step` | electrolytic capacitor 1000 µF 25 V | shop data ⌀10 × 17 mm, leads not modeled | envelope |

**Envelope** = a simple solid from the datasheet dimensions, good for space claims and
hole positions, not for detail. Measure the real part before relying on it.

No CAD yet for: the third-party Pi 5 heatsink, XT60 connectors, the inline fuse holder.
