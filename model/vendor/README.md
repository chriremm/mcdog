# vendor/: CAD of bought parts

STEP files of the parts in [`hardware/BOM.md`](../../hardware/BOM.md), for fitting them into
the SolidWorks assembly. Units are mm.

The two large Waveshare models are stored zipped (64 and 27 MB unzipped, too big for
plain git). Unzip them in place; the unzipped `.step` files are in `.gitignore`.

| File | Part | Source | Kind |
|---|---|---|---|
| `sts3215.step` | Feetech STS3215 servo | Feetech | vendor model |
| `raspberry_pi_5_reference_v1.1.obj` | Raspberry Pi 5 | [Printables 637328](https://www.printables.com/model/637328-raspberry-pi-5-reference-model) "Raspberry Pi 5 Reference Model" V1.1, **CC BY-SA 4.0**, see [License](#license) | third-party model, mesh (OBJ), 85 × 56 mm board, 0.35 MB |
| `waveshare_bus_servo_driver_hat_a.step.zip` | Waveshare Bus Servo Driver HAT (A) | [Waveshare wiki](https://www.waveshare.com/wiki/Bus_Servo_Driver_HAT_(A)) | vendor model, 64 MB |
| `waveshare_bus_servo_adapter_a.step.zip` | Waveshare Bus Servo Adapter (A) | [Waveshare wiki](https://www.waveshare.com/wiki/Bus_Servo_Adapter_(A)) | vendor model, 27 MB |
| `MR126ZZ_6x12x4.step` | ball bearing MR126ZZ | ISO 6 × 12 × 4 mm, origin at the center, axis z | envelope |
| `dfrobot_sen0374_bno055.step` | DFRobot SEN0374 BNO055 IMU | [DFRobot wiki](https://wiki.dfrobot.com/BNO055_Intelligent_9_Axis_Sensor_Module_SKU_SEN0374) drawing: PCB 19 × 21 × 1.6, 2 × ⌀2 holes 16 mm apart, chip 5.2 × 3.8 mm | envelope |
| `lipo_gensace_2200_3s_106x34x21.step` | Gens Ace G-Tech Soaring 2200 mAh 3S | shop data 106 × 34 × 21 mm, leads not modeled | envelope |
| `elko_1000uF_25V_d10x17.step` | electrolytic capacitor 1000 µF 25 V | shop data ⌀10 × 17 mm, leads not modeled | envelope |

**Envelope** = a simple solid from the datasheet dimensions, good for space claims and
hole positions, not for detail. Measure the real part before relying on it.

No CAD yet for: the third-party Pi 5 heatsink, XT60 connectors, the inline fuse holder.

## License

The files here are not all under the repository license.

- `raspberry_pi_5_reference_v1.1.obj`: "Raspberry Pi 5 Reference Model" by Katastrophic (@Katastrophic_279072) on
  [Printables](https://www.printables.com/model/637328-raspberry-pi-5-reference-model),
  licensed under [Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/).
  Unchanged from the download, except for the file name. Its `.mtl` material file is not
  included. The author notes that it is a rough model and positions can be off by a
  couple of millimeters. Anyone sharing a modified version must credit the author and use
  the same license.
- Waveshare and Feetech models: from the vendors' download pages, see the table above.
- Envelope models: made for this project, under the repository license.
