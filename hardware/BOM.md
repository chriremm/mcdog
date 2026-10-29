# Bill of materials

Machine-readable version: [`bom.csv`](bom.csv). Prices are rough estimates in EUR
(2026, single quantities). Expect **≈ 560 €** for the robot itself, plus tools and
optional items. Links are examples, not endorsements.

## Actuation and electronics

| Qty | Part | Notes |
|---:|---|---|
| 12 (+1-2 spare) | **Feetech STS3215 C018** 12 V, 30 kg·cm, with horn, idler disc and cable | the **12 V** variant. The C001 is 7.4 V |
| 1 | USB bus servo adapter: Waveshare Bus Servo Adapter (A) or Feetech FE-URT-1 | half-duplex TTL, 1 Mbit/s |
| 1 | Raspberry Pi 5, 4 GB + Active Cooler | |
| 1 | microSD 32 GB A2 | Ubuntu 24.04 Server (arm64) |
| 1 | BNO055 IMU breakout (e.g. Adafruit 4646) + STEMMA QT cable | I2C 0x28 (or UART) |
| 2 | LiPo 3S 1300 mAh ≥ 50C, XT60, max 75 × 35 × 25 mm | one spare |
| 1 | 5 V / 5 A buck converter (e.g. Pololu D36V50F5) | Pi 5 power |
| 1 | blade fuse holder + 15 A fuse | right after the battery |
| 1 | main switch ≥ 20 A or XT60 loop key | emergency power cut |
| 3 | XT60 pairs | |
| — | silicone wire 16 AWG and 22 AWG, red/black | |
| 8 | 3-pin 5264 servo extension cables, 20-30 cm | body → legs |
| 1 | DIY distribution board (perfboard + 5 × 3-pin 5264 headers) | see [wiring](wiring.md) |

## Printed parts

See [`model/README.md`](../model/README.md#print) for the part list, quantities and orientation.

| Material | Amount | Settings |
|---|---|---|
| PLA | ≈ 0.9 kg | 0.4 mm nozzle, 0.2 mm layers, 4 perimeters, 5 top/bottom layers, 30 % gyroid |
| TPU 95A | ≈ 35 g | feet, 100 % infill |

## Fasteners

| Qty | Part | Used for |
|---:|---|---|
| 72 | M2×8 self-tapping | servo cases to the cradles |
| 48 | M2×8 machine screw | cradle covers to the cheeks |
| 52 | M2 heat-set insert | cradle covers (48), lid (4) |
| 4 | M2×6 machine screw | lid |
| 48 | M3×10 | horn discs |
| 48 | M3×18 | idler discs (through the 9.8 mm standoff) |
| 8 | M3×50 | thigh halves through the web |
| 4 | M3×30 + 4 M3 heat-set inserts | body forks to the tray |

Check all lengths against the final CAD before ordering.

## Tools and optional

| Qty | Part |
|---:|---|
| 1 | bench power supply 12 V ≥ 5 A with current limit, **for servo setup and first tests** |
| 1 | LiPo balance charger + LiPo safety bag |
| 1 | soldering iron with heat-set insert tip |
| 1 | gamepad (Xbox / 8BitDo), optional |
| 1 | LiPo voltage alarm, optional |
