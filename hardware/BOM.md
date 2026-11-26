# Bill of materials

Machine-readable version: [`bom.csv`](bom.csv). **Paid** is the price of the order from
2026-10-29, in the currency it was paid in (CHF at Bastelgarage / Digitec, EUR at Amazon.de).
**≈ EUR** is a rough estimate for parts not bought yet. Links are the shops the parts
were ordered from, not endorsements. CAD models of the bought parts are in
[`model/vendor/`](../model/vendor/README.md).

Status: ✅ ordered · 🟡 ordered, but differs from the design (see notes) · ⬜ still to buy · ➖ optional

## Actuation and electronics

| Qty | Part | Status | Shop | Paid | Notes |
|---:|---|:---:|---|---:|---|
| 12 (+1-2 spare) | **ST3215 / STS3215 C018** 12 V, 30 kg·cm, with horn, idler disc and cable | ✅ 12 | [Bastelgarage 425022](https://www.bastelgarage.ch/st3215-30kg-serial-bus-servo-1-5087) | CHF 21.90 | the **12 V** variant (DFRobot SER0070 = Waveshare ST3215 = Feetech C018). The C001 is 7.4 V. 8 on hand + 4 in this order |
| 1 | **Waveshare Bus Servo Driver HAT (A)** | ✅ | [Bastelgarage 423818](https://www.bastelgarage.ch/serial-bus-servo-driver-hat-1-3737) | CHF 23.90 | **the bus board in the robot**: 12 V in (XT60), 5 V to the Pi over the header, servo bus over its USB-C bus port (CH343, `/dev/ttyACM0`). See [wiring](wiring.md#which-board-does-what) |
| 1 | Waveshare Bus Servo Adapter (A) | ✅ | [Bastelgarage 423085](https://www.bastelgarage.ch/serial-bus-servo-driver-adapter-a-usb-uart-1-3063) | CHF 6.90 | **bench tool, not installed**: test servos, set IDs, sysid. Spare for the HAT bus part |
| 1 | USB cable A → C, 0.3 m | ✅ | [Bastelgarage 424250](https://www.bastelgarage.ch/0-3m-type-c-usb-2-0-cable-blue) | CHF 3.90 | Pi USB-A → HAT USB-C bus port |
| 2 | electrolytic capacitor 1000 µF 25 V, ⌀10 × 17 mm | ✅ | [Bastelgarage 420416](https://www.bastelgarage.ch/electrolytic-capacitor-1000-f-25-v) | CHF 0.95 | buffer at the star point (C1, C2) |
| 1 | Raspberry Pi 5 starter kit (PiiKit: Pi 5, 27 W PSU, case with fan) | ✅ | [Amazon.de PiiKit](https://www.amazon.de/s?k=PiiKit+Starter+Kit+Raspberry+Pi+5) | € 158.87 | check the RAM size of the variant you got (4 GB is enough). The PSU is for the bench only |
| 1 | Raspberry Pi 5 active heatsink with fan | ✅ | [Amazon.de](https://www.amazon.de/s?k=Aktiver+K%C3%BChlk%C3%B6rper+L%C3%BCfter+Raspberry+Pi+5) | € 7.71 | third-party (seller FenDouYa), not the official Active Cooler |
| 1 | microSD SanDisk Extreme 128 GB A2 | ✅ | [Amazon.de B09X7BK27V](https://www.amazon.de/dp/B09X7BK27V) | € 27.24 | Ubuntu 24.04 Server (arm64) |
| 1 | **BNO055** IMU, DFRobot Fermion SEN0374, 19 × 21 mm | ✅ | [Bastelgarage 424023](https://www.bastelgarage.ch/bno055-intelligent-9-axis-sensor) | CHF 19.90 | used over **UART** (PS1 high, Pi 5 UART2), I2C 0x28 only as a fallback; 3.3-5 V, driver `imu_bno055`. See [wiring](wiring.md#raspberry-pi-5) and [IMU dropouts](../docs/imu-issue.md) |
| 1 | jumper wires 120 pcs (40 m-f, 40 m-m, 40 f-f) | ✅ | [Amazon.de](https://www.amazon.de/s?k=120pin+Jumper+Wire+40x+10cm) | — | IMU to the Pi GPIO |
| 2 | LiPo **Gens Ace G-Tech Soaring 2200 mAh 3S 30C**, XT60, 106 × 34 × 21 mm, 168 g | 🟡 | [Digitec 45389796](https://www.digitec.ch/en/s1/product/gens-ace-g-tech-soaring-30c-3s1p-lipo-2200-mah-1110-v-rc-batteries-45389796) | CHF 17.90 | **longer and heavier than the battery the design was made for** (≤ 75 × 35 × 25 mm, 120 g, see `model/import.yaml → masses.extra`). Check the battery bay |
| 1 | 5 V / 5 A buck converter (e.g. Pololu D36V50F5) | ➖ | | ≈ 25 | not needed: the HAT powers the Pi. Only if the Pi reports undervoltage |
| 1 | inline blade fuse holder, 2-40 A | ✅ | [Digitec 17830380](https://www.digitec.ch/en/s1/product/swaytronic-fuse-holder-solar-energy-equipment-17830380) | CHF 5.40 | right after the battery |
| 2 | blade fuse 15 A (ATO) | ✅ | [Digitec 38725185](https://www.digitec.ch/en/s1/product/offgridtec-15a-car-flat-fuse-6-32v-solar-energy-equipment-38725185) | CHF 1.70 | one spare |
| 1 | main switch ≥ 20 A or XT60 loop key | ➖ | | ≈ 5 | emergency power cut. Without it: unplug J1 (XT60) |
| 2 | XT60 pairs | ✅ | [Bastelgarage 422219](https://www.bastelgarage.ch/xt60-connectors-male-and-female) | CHF 4.90 | J1 battery, J2 star point → HAT. A third one only for a loop key |
| 2 m | wire 1.5 mm² / 16 AWG, black, halogen-free | ✅ | [Bastelgarage 420746](https://www.bastelgarage.ch/strand-1-5mm-16awg-black-halogen-free) | CHF 1.30 /m | battery → fuse → switch → power board. Only black ordered: mark the + lead |
| — | wire 22 AWG red/black | ➖ | | ≈ 3 | star point → legs. The 16 AWG wire works as well |
| 4 | 3-pin 5264 servo extension cables, 20-30 cm | ➖ | | ≈ 0.80 | body → legs, only if the servo cables are too short |
| 1 | star point X1 / X2 | ✅ | | | soldered from the 16 AWG wire + heat-shrink, nothing to buy. Lever terminals (WAGO 221-415) or perfboard also work. One V+ / GND pair per leg, see [schematic](schematic.svg) |
| — | heat-shrink tubing assortment (Eventronic) | ✅ | [Amazon.de](https://www.amazon.de/s?k=Eventronic+Schrumpfschlauch+Set) | € 7.71 | |

## Mechanical parts

| Qty | Part | Status | Shop | Paid | Notes |
|---:|---|:---:|---|---:|---|
| 4 | ball bearing **MR126ZZ** 6 × 12 × 4 mm | ✅ 20 | [Amazon.de B0GWPWZ3C1](https://www.amazon.de/dp/B0GWPWZ3C1) | € 9.07 / 20 | hip, one per leg |
| 12 | STS3215 idler disc (rear horn) | | [ArmDojo](https://armdojo.com/products/feetech-sts3215-metal-servo-horns-25t) | | ships with every servo. Spare sets: CHF 20 for 6 main + 6 rear horns |

## Printed parts

See [`model/README.md`](../model/README.md#print) for the part list, quantities and orientation.

| Material | Amount | Settings |
|---|---|---|
| PLA | ≈ 0.6 kg in the robot, ≈ 0.3 kg more for the three calibration jigs (volumes of the 3MF plates; robot 1.55 kg weighed − 12 servos − battery − electronics) | 0.4 mm nozzle, 0.2 mm layers, 4 perimeters, 5 top/bottom layers, 30 % gyroid |
| TPU 95A | ≈ 13 g (4 feet of 2.6 cm³) | feet, 100 % infill |

## Fasteners

### Included with every servo (not to buy)

| Per servo | Part | Used for |
|---:|---|---|
| set | M3×5 self-tapping, pan washer head ⌀7 (PWA 3×5×7) | horn and idler disc to the printed part |
| set | M2×5 self-tapping | servo case to the printed part |

If they run out: M2×6 self-tapping, 250 pcs, [Amazon.de B0CH9ZXMSK](https://www.amazon.de/dp/B0CH9ZXMSK)
(ordered 2026-10-29 as spare), and PWA 3×5×7 (search term `PWA 3x5`).

### To buy or from stock

Ordered on 2026-10-29: M3×8 cap screws and the insert assortment. The rest is in stock.

| Qty | Part | Used for | Shop | Paid |
|---:|---|---|---|---:|
| 48 | M2×8 machine screw | cradle covers to the cheeks | stock | |
| 52 | M2 heat-set insert | cradle covers (48), lid (4) | [Amazon.de B0F2TGGBMC](https://www.amazon.de/dp/B0F2TGGBMC) (360 pcs M2-M6) | € 10.80 |
| 4 | M2×6 machine screw | lid | stock | |
| 8 | M3×50 | thigh halves through the web | stock | |
| 4 | M3×30 + 4 M3 heat-set inserts | body forks to the tray | stock + insert assortment | |
| 60 | M3×8 cap screw, black | general (no fixed place in the design yet) | [Amazon.de B0CYGVYBK3](https://www.amazon.de/dp/B0CYGVYBK3) | € 4.52 |

Check all lengths against the final CAD before ordering.

## Tools and optional

| Qty | Part | Status | Shop | Paid |
|---:|---|:---:|---|---:|
| 1 | bench power supply 12 V ≥ 5 A with current limit, **for servo setup and first tests** | ⬜ | | ≈ 30 |
| 1 | LiPo balance charger ToolkitRC C6, 50 W, 1-6S, AC | ✅ | [Digitec 37622139](https://www.digitec.ch/en/s1/product/toolkitrc-charger-c6-ac-50w-1-6s-rc-chargers-37622139) | CHF 33.50 |
| 1 | LiPo safety bag ToolkitRC small 230 × 180 mm | ✅ | [Digitec 47216726](https://www.digitec.ch/en/s1/product/toolkitrc-lipo-bag-small-230-x-180-mm-depth-230-rc-lipo-bag-47216726) | CHF 6.50 |
| 1 | soldering iron with heat-set insert tip | ✅ | | |
| 1 | gamepad (Xbox / 8BitDo), optional | ⬜ | | ≈ 30 |
| 1 | LiPo voltage alarm, optional | ⬜ | | ≈ 3 |
