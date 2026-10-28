# Print files

- `3mf/`: ready-to-slice plates (PrusaSlicer / Bambu Studio / OrcaSlicer) including settings.
- `stl/`: single parts (optional). The generator writes them to `model/generator/cad_out/parts/`.

| Plate | Content (going by the file name, check in the slicer) |
|---|---|
| `base.3MF`, `base2.3MF` | body tray, lid, forks |
| `hip.3MF` | hip blocks |
| `quad_lateral.3MF`, `quad_medial.3MF` | thigh halves (idler / horn side) |
| `calves.3MF` | shanks |
| `feet.3MF` | TPU feet (print with TPU 95A, 100 % infill) |

Settings and part list: [`model/README.md`](../README.md#print).
