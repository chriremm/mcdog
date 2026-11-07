# Wiring

Full schematic with reference designators: [`schematic.svg`](schematic.svg).

![Schematic](schematic.svg)

## Which board does what

| Board | Role | Where |
|---|---|---|
| **Waveshare Bus Servo Driver HAT (A)** | the only bus board in the robot. Takes 12 V, makes 5 V for the Pi through the 40-pin header, and drives the servo bus through its USB-C port | on the Pi header, inside the body |
| Waveshare Bus Servo Adapter (A) | **bench tool, not installed**: test single servos, set IDs, sysid without opening the robot. Spare if the HAT bus part fails, second bus if 7.4 V servos are ever added | in the toolbox |

How the HAT is wired (from its schematic):

- It has **two USB-C ports**, each with its own CH343 USB-UART. One goes straight to the
  servo bus (same circuit as the Bus Servo Adapter), the other is only for flashing the
  ESP32. Connect the **bus port** to a Pi USB-A port. It shows up as `/dev/ttyACM0`
  (USB ID `1a86`), which is what `config/robot.yaml → bus.port` expects. The ESP32 is not
  used.
- The Pi UART on GPIO14/15 goes to the ESP32, not to the bus. Do not use it for the bus or
  the IMU. The IMU uses the Pi 5's UART2 on GPIO4/5 instead (below).
- Power in: XT60 (H1) or DC jack. The same 12 V goes, unfused, over the PCB to its two
  servo headers (H2, H3). Two headers are not enough for a star to four legs, so **the
  servo current bypasses the HAT**: the legs are fed from the star point X1 / X2, and the
  HAT only takes its own supply from there. Only DATA and GND of H2 go to the star point.
- 5 V for the Pi: MP9447 buck with an 8 A inductor on the HAT, feeding the 5 V header pins.
  No buck converter needed. If the Pi reports undervoltage (`vcgencmd get_throttled`),
  add a 5 V / 5 A buck on the Pi USB-C instead.

Overview:

```mermaid
flowchart LR
    BAT[3S LiPo<br/>11.1-12.6 V] -->|XT60, 16 AWG| FUSE[15 A fuse]
    FUSE --> STAR[star point X1 / X2<br/>12 V + GND]
    STAR -->|XT60| HAT[Bus Servo Driver HAT A]
    HAT -->|40-pin header 5 V| PI[Raspberry Pi 5]
    PI -->|USB-A to USB-C bus port| HAT
    HAT -->|H2: DATA + GND| STAR
    STAR -->|leg LF| LF1[1 LF_HAA] --> LF2[2 LF_HFE] --> LF3[3 LF_KFE]
    STAR -->|leg RF| RF1[4 RF_HAA] --> RF2[5 RF_HFE] --> RF3[6 RF_KFE]
    STAR -->|leg LH| LH1[7 LH_HAA] --> LH2[8 LH_HFE] --> LH3[9 LH_KFE]
    STAR -->|leg RH| RH1[10 RH_HAA] --> RH2[11 RH_HFE] --> RH3[12 RH_KFE]
    PI ---|UART2| IMU[BNO055]
```

## Power

- **One branch per leg.** Each STS3215 has two bus connectors, so the three servos of
  a leg are daisy-chained. The four legs are wired in a star from X1 / X2, so one thin
  servo cable never carries the current of all 12 servos.
  Stall is ≈ 2.7 A per servo, and a landing can draw > 10 A in total.
- Star point X1 / X2: 16 AWG in, 16 AWG to the four leg connectors and to the HAT XT60.
  A short soldered bus with heat-shrink works with the parts in the BOM; two 5-way lever
  terminals (e.g. WAGO 221-415) or perfboard work as well, as long as each leg has its own
  pair. C1 / C2 (1000 µF) sit right at the star point. DATA of all legs and of HAT H2
  connected together.
- Leg connectors: each servo ships with one cable, 12 in total. 8 go between the servos of
  the legs. Cut the remaining 4 (body to leg) in half and use the halves with the 5264 plug:
  4 to the legs, 1 to HAT H2 (V+ wire left open, only DATA and GND).
- **Fuse first**, directly at the battery lead. Emergency power cut: unplug the battery
  XT60, or add an XT60 loop key later.
- Full 3S = 12.6 V. Check that this is within the C018 datasheet maximum. The
  `min_voltage` EEPROM setting (9.5 V) makes the servos shut down before the pack is
  damaged, and `servo_bridge` warns below 10.0 V.
- For setup and first tests use a **bench supply at 12 V with a 3 A current limit**
  instead of the LiPo, or test the servos one by one on the Bus Servo Adapter.

## Connection list

Every wire end at the star point. Names as in the [schematic](schematic.svg).

| Node | Connects | Wire |
|---|---|---|
| **X1 (+12V)** | F1 out (battery +, via J1 and F1) | 16 AWG |
| | J11-J14 V+ (one per leg) | servo cable, or 16 AWG if extended |
| | J2 + → U1 H1 VIN (HAT supply) | 16 AWG |
| | C1 +, C2 + | capacitor leads |
| **X2 (GND)** | battery − (via J1) | 16 AWG |
| | J11-J14 GND (one per leg) | servo cable, or 16 AWG if extended |
| | J2 − → U1 H1 GND (HAT supply) | 16 AWG |
| | U1 H2 GND (bus reference) | servo cable |
| | C1 −, C2 − | capacitor leads |
| **BUS_D** | J11-J14 D (one per leg) | servo cable, or a thin wire if extended |
| | U1 H2 D | servo cable |
| not connected | U1 H2 V+ | insulate the open end |

Between the HAT and the Pi there are no wires: the HAT sits on the 40-pin header (5 V
and GND), and the 0.3 m USB-A → USB-C cable goes from a Pi USB-A port to the HAT bus port.

## Raspberry Pi 5

| Pi pin | Signal | To |
|---|---|---|
| 2, 4 / GND | 5 V | Bus Servo Driver HAT (A) on the header |
| USB-A | USB | HAT bus USB-C port (servo bus) |
| 1 | 3V3 | BNO055 VIN, and **PS1** (UART mode, read at power-up) |
| 7 (GPIO4, UART2 TX) | sensor RX | BNO055 **SCL** pad (RX in UART mode) |
| 29 (GPIO5, UART2 RX) | sensor TX | BNO055 **SDA** pad (TX in UART mode) |
| 6 | GND | BNO055 GND |

The BNO055 runs over **UART** (115200 baud), on the Pi 5's UART2: add `dtoverlay=uart2-pi5` to
`/boot/firmware/config.txt` (on its own line: `config.txt` has no end-of-line comments), reboot,
`/dev/ttyAMA2` appears. PS2 and ADDR stay open (low). The driver reads all values in one burst,
~200 samples/s possible, in a background thread (`mcdog.bno055`).

Why not I2C: the BNO055 stretches the I2C clock, and the Pi's controller stalls for ~0.3 s now
and then, also at 50 kHz ([docs/imu-issue.md](../docs/imu-issue.md)). I2C still works as a
fallback (`imu.interface: i2c`, SDA pin 3, SCL pin 5, PS1 open).

## IMU mounting

Mount the BNO055 flat on the electronics plate, **x arrow forward, z up**, close to the
body center. Enter the position in `config/robot.yaml → imu.xyz`. If it has to be rotated,
enter that in `imu.rpy`. The policy only uses the gyro and the gravity direction.

## Serial port name

Give the HAT bus port a stable name with a udev rule, see [deployment](../docs/deployment.md#serial-port).
The HAT and the Bus Servo Adapter use the same CH343 chip (`1a86:55d3`), so match on the
serial number, not only on vendor and product ID, when both are plugged in.
