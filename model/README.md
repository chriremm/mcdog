# Quadruped v1.1 – 12× Feetech STS3215 (12 V), 3 DoF pro Bein

Minimalistischer Roboterhund. Ziele: großer Bewegungsbereich, alle tragenden
Teile FDM in PLA, **jedes Servo beidseitig gelagert** (Horn + Idler-Scheibe →
Gabel/Clevis an jedem Gelenk). Die Servogeometrie stammt aus der offiziellen
`vendor/sts3215.step`.

## Eckdaten

| | |
|---|---|
| Masse gesamt | 2.05 kg (Servos 0.66 kg, PLA ≈ 0.9 kg, Akku 3S 1300 mAh 0.12 kg) |
| Außenmaße (Nullstellung) | 279 × 247 × 258 mm (L × B × H) |
| Beinlängen | Oberschenkel 100 mm, Unterschenkel 100 mm (Achse → Fußmitte) |
| Standhöhe (Stand-Pose) | 182 mm Körpermitte über Boden (MuJoCo) |
| Hüftabstand / Spurweite | 212 mm längs, Füße 182 mm quer |
| Bewegungsbereich (URDF) | HAA −84…+90°, HFE −129…+132°, KFE ±144° |
| Servo | STS3215 **C018, 12 V**, 30 kg·cm Stall |

Der Bewegungsbereich ist kollisionsfrei gegen das eigene Bein und den Körper
(1.5 mm Abstand, 5° Reserve), inklusive der Kabelstecker. Bein-gegen-Bein-
Kontakte hängen von der Gangart ab und werden im Simulator per Kollision
behandelt.

## Koordinatensysteme

* **base_link**: Ursprung in der Mitte der Körperwanne. **+x vorne, +y links, +z oben** (REP‑103).
* Alle Link-Frames sind in der Nullstellung parallel zu base_link → in jedem
  `<joint>` gilt `rpy="0 0 0"`.
* Jeder Link-Frame liegt **auf der Servowelle, in der Mittelebene des
  Servogehäuses** (Gehäusefronten bei ±15.9 mm).
* Nullstellung: alle Beine gerade nach unten.

| Gelenk | Achse | Ursprung im Eltern-Frame (LF) | + Richtung |
|---|---|---|---|
| `LF_HAA` | +x | (106.0, 52.0, 0) mm in base_link | Bein rollt gegen Uhrzeigersinn (von hinten gesehen) |
| `LF_HFE` | +y | (0, 39.2, −20) mm in LF_hip | Fuß schwingt nach hinten |
| `LF_KFE` | +y | (0, 0, −100) mm in LF_thigh | Unterschenkel schwingt nach hinten |
| `LF_foot_fixed` | – | (0, 0, −100) mm in LF_shank | Fußkugel-Mitte |

Für die anderen Beine wird gespiegelt: x-Vorzeichen für hinten, y-Vorzeichen
für rechts.

**Alle Hörner zeigen nach innen** (zum Körper bzw. zur Beinmitte), die
Kabelstecker nach außen. Servo-Vorzeichen: `q_servo = SIGN · q_urdf + Offset`
mit SIGN = −1 für HAA vorne, +1 für HAA hinten, −1 für HFE/KFE links, +1 für
HFE/KFE rechts (`params.SERVO_SIGN`).

## Gelenkaufbau

| Gelenk | Servogehäuse sitzt in | Horn (innen) | Idler (außen, 9.8 mm Distanzstück wegen der Stecker) |
|---|---|---|---|
| HAA | U-Rahmen des Hüftblocks | Wannen-Stirnwand | Gabelplatte mit Mittelsteg |
| HFE | Wiege im Hüftblock | Oberschenkel innen | Oberschenkel außen |
| KFE | Wiege im Unterschenkel | Oberschenkel innen | Oberschenkel außen |

**Wiege** = seitliche Wangen + Rückenpolster (2× M2 in die Rückseite) +
**Deckelleisten** auf der Hornseite (4× M2 in die Frontseite, 4× M2 in die
Wangen). Das Servo wird mit den Leisten verschraubt und dann von vorne in die
Wiege gesetzt. Nur so kommen die Stecker an der Rückseite vorbei.

Der Oberschenkel ist ein geschlossener Kasten aus zwei Hälften, die mit
2× M3 durch den Steg verbunden sind. Er trägt 4 Servoflansche.

## Druckteile (`cad_out/parts/`, jedes Teil in seinem Link-Frame)

Gewichte sind Schätzungen. Slicer: 0.4 mm Düse, 0.2 mm Schicht, 4 Perimeter,
5 Boden-/Deckschichten, 30 % Gyroid.

| Datei | Stk | Material | Druckorientierung | ≈ g/Stk |
|---|---|---|---|---|
| `body_tray` | 1 | PLA | Boden unten | 100 |
| `body_lid` | 1 | PLA | flach | 42 |
| `body_fork_front`, `body_fork_hind` | je 1 | PLA | auf der Außenfläche der Gabelplatte | 38 |
| `hip_block_LF/RF/LH/RH` | je 1 | PLA | kopfüber auf dem Deckbalken, Stützen in der Wiege | 64 |
| `cover_HAA_LF/RF/LH/RH` | je 1 (2 Leisten) | PLA | flach | 3 |
| `cover_servo` | 8 (je 2 Leisten) | PLA | flach | 2 |
| `thigh_half_horn` | 4 | PLA | flach auf der Arm-Außenseite | 20 |
| `thigh_half_idler` | 4 | PLA | flach auf der Arm-Außenseite | 26 |
| `shank` | 4 (identisch) | PLA | liegend auf einer Wange | 47 |
| `foot_TPU` | 4 | TPU 95A | Zapfen oben, 100 % | 8 |

**Schrauben (ca.):**

| Verwendung | Schrauben | Einsätze |
|---|---|---|
| Servo-Befestigung | 72× M2×8 (selbstschneidend) | – |
| Deckel an Wangen | 48× M2×8 | 48× M2-Einsätze |
| Horn | 48× M3×10 | – |
| Idler | 48× M3×18 | – |
| Oberschenkel-Steg | 8× M3×50 | – |
| Gabel an Wanne | 4× M3×30 | 4× M3-Einsätze |
| Deckel | 4× M2×6 | 4× M2-Einsätze |

Alle Längen in SolidWorks gegen die finale Geometrie prüfen.

**PLA-Regeln:** In PLA nur über Gewindeeinsätze schrauben. Die Servos großflächig
auflegen. PLA kriecht und wird ab etwa 55 °C weich, und die Servos werden warm.
Das schwächste Teil ist der Deckbalken des Hüftblocks (siehe `build/report.txt`).

## Prüfungen (reproduzierbar)

| Script | prüft |
|---|---|
| `analysis.py` | Massen, Trägheiten, Kollisions-Sweep → `build/limits.json`, Momente, Spannungen, URDF-FK (Fehler 1e‑16 m) |
| `tools_interference.py` | exakte Durchdringung echter Servo-Geometrie gegen Druckteile (OpenCascade) |
| `sim_check.py` | MuJoCo: steht stabil, keine Selbstkollision, Knie 13 % Stall |

**Momente (12 V, Stall 2.94 Nm), Knie als höchst belastetes Gelenk:**

| Lastfall | Moment | Anteil am Stall |
|---|---|---|
| Stand auf 4 Beinen | 0.32 Nm | 11 % |
| Trab auf 2 Beinen | 0.65 Nm | 22 % |
| Landung auf 1 Bein, 3 g | 1.29 Nm | 44 % |

Ein voller 3S-Akku hat 12.6 V: die zulässige Maximalspannung der C018 im Datenblatt prüfen.

## Workflow mit SolidWorks

1. `cad_out/assembly.step` öffnen. Es enthält alle Druckteile und 12× STS3215,
   pro URDF-Link eine Unterbaugruppe in Nullstellung.
2. Einzelteile in `cad_out/parts/` liegen im Link-Frame: Ursprung = Gelenkpunkt.
3. Details ergänzen: Verrundungen, Taschen zur Gewichtsreduktion,
   Kabelkanäle, Einsatz- und Kopftaschen, Stützgeometrie für den Druck.
4. **Nicht verändern:**
   * Teile-Ursprünge und Gelenkachsen
   * Servo-Sitze
   * Armflächen bei +21.0 mm (Horn) und −27.5 mm (Idler)
   * Freiraum um die Scheiben (r 11 mm) und die Stecker
5. Massen zurück ins URDF: Massen­eigenschaften pro Link (Koordinatensystem =
   Ursprung) an mich melden, oder den SolidWorks-to-URDF-Exporter verwenden.
6. Grundlegende Änderungen in `params.py` vornehmen und alles neu erzeugen.

```
pip install build123d mujoco numpy matplotlib
python analysis.py && python cad.py && python urdf_gen.py --limits build/limits.json \
  && cp cad_out/meshes/*.stl urdf/meshes/ \
  && python urdf_gen.py --meshes --limits build/limits.json -o urdf/quadruped_meshes.urdf \
  && python sim_check.py && python render.py && python tools_interference.py
```

## Dateien

```
params.py            alle Maße, Materialien, Frames, Grenzen (einzige Quelle)
model.py             Kinematik + Massenmodell, Wiegen/Gabeln als Primitive
cad.py               build123d → cad_out/ (Teile, Link-Meshes, Gesamtbaugruppe)
urdf_gen.py          → urdf/quadruped.urdf (Primitive) / quadruped_meshes.urdf (Meshes)
analysis.py          Bewegungsbereich, Momente, Spannungen, URDF-Check → build/
tools_interference.py exakte Durchdringungsprüfung
sim_check.py         MuJoCo-Stand-Test
render.py            Vorschaubilder → build/
vendor/sts3215.step  offizielles Servo-Modell
```

## Noch am Servo selbst prüfen

* Tiefe und Gewinde der M2-Löcher in der Gehäusefront und -rückseite. Im
  Hersteller-STEP sind sie nur 1.5 mm tief, vermutlich vereinfacht.
* Ob die Idler-Scheibe im Lieferumfang ist und welche Lochbohrung sie hat
  (STEP: 4× Ø2.5 auf Lochkreis 14 mm).
* Kabelverlauf: Die Stecker liegen außen. Für die Kabel zwischen Distanzstück
  und Arm sind etwa 6 mm Biegeraum vorgesehen.
* `<dynamics>` (Dämpfung und Reibung) im URDF sind Platzhalter.
