# Wiring

Full schematic with reference designators: [`schematic.svg`](schematic.svg).

![Schematic](schematic.svg)

Overview:

```mermaid
flowchart LR
    BAT[3S LiPo<br/>11.1-12.6 V] -->|XT60, 16 AWG| FUSE[15 A fuse]
    FUSE --> SW[main switch]
    SW --> PB[distribution board<br/>12 V + GND + DATA]
    SW --> HAT[Bus Servo Driver HAT A<br/>5 V buck]
    HAT -->|40-pin header 5 V| PI[Raspberry Pi 5]
    PI -->|USB| ADP[bus servo adapter]
    ADP -->|DATA + GND| PB
    PB -->|leg LF| LF1[1 LF_HAA] --> LF2[2 LF_HFE] --> LF3[3 LF_KFE]
    PB -->|leg RF| RF1[4 RF_HAA] --> RF2[5 RF_HFE] --> RF3[6 RF_KFE]
    PB -->|leg LH| LH1[7 LH_HAA] --> LH2[8 LH_HFE] --> LH3[9 LH_KFE]
    PB -->|leg RH| RH1[10 RH_HAA] --> RH2[11 RH_HFE] --> RH3[12 RH_KFE]
    PI ---|I2C| IMU[BNO055]
```

## Power

- **One branch per leg.** Each STS3215 has two bus connectors, so the three servos of
  a leg are daisy-chained. The four legs are wired in a star from the distribution
  board, so one thin servo cable never carries the current of all 12 servos.
  Stall is ≈ 2.7 A per servo, and a landing can draw > 10 A in total.
- Star point (X1 / X2 in the schematic): 16 AWG in, 16 AWG (or at least 22 AWG, short) to
  the four leg connectors. Perfboard, two 5-way lever terminals (e.g. WAGO 221-415) or a
  short soldered bus all work, as long as each leg has its own pair. DATA of all legs
  connected together, GND common with the Pi. For the leg connectors, cut the four
  body-to-leg servo cables and use the halves with the 5264 plug.
- **Fuse first**, directly at the battery lead. The switch doubles as emergency power cut.
- The bus adapter only provides DATA (and the common GND). Servo power does not go
  through its board. Check your adapter's manual: some need the DC input for their
  level shifter, then feed it from the distribution board.
- Full 3S = 12.6 V. Check that this is within the C018 datasheet maximum. The
  `min_voltage` EEPROM setting (9.5 V) makes the servos shut down before the pack is
  damaged, and `servo_bridge` warns below 10.0 V.
- For setup and first tests use a **bench supply at 12 V with a 3 A current limit**
  instead of the LiPo.

## Raspberry Pi 5

| Pi pin | Signal | To |
|---|---|---|
| 2, 4 / GND | 5 V | Bus Servo Driver HAT (A) on the header (or USB-C from a 5 V / 5 A buck) |
| USB-A | USB | bus servo adapter |
| 1 | 3V3 | BNO055 VIN |
| 3 (GPIO2) | SDA | BNO055 SDA |
| 5 (GPIO3) | SCL | BNO055 SCL |
| 6 | GND | BNO055 GND |

Enable I2C (`dtparam=i2c_arm=on` in `/boot/firmware/config.txt`). The BNO055 uses I2C
clock stretching, which some Raspberry Pi I2C controllers handle badly. If reads fail, try a
lower bus speed (`dtparam=i2c_arm_baudrate=50000`) or use UART: PS1 pin high on the breakout,
BNO055 TX/RX to Pi GPIO15/GPIO14 (RXD/TXD), `imu.interface: uart` in `config/robot.yaml`.

## IMU mounting

Mount the BNO055 flat on the electronics plate, **x arrow forward, z up**, close to the
body center. Enter the position in `config/robot.yaml → imu.xyz`. If it has to be rotated,
enter that in `imu.rpy`. The policy only uses the gyro and the gravity direction.

## Serial port name

Give the adapter a stable name with a udev rule, see [deployment](../docs/deployment.md#serial-port).
