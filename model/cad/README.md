# Native CAD sources

Put the editable CAD files of the final design here.

```
cad/
├── mcdog.SLDASM              top-level assembly, zero pose (all legs straight down)
├── body/                     tray, lid, forks
├── leg/                      hip block, thigh halves, shank, foot, covers (one leg; mirror in the assembly)
├── jigs/                     calibration jig, assembly helpers
└── exports/                  STEP of the assembly for people without SolidWorks
```

Rules that keep the URDF pipeline working:

- Model each **URDF link as one sub-assembly** (`base_link`, `LF_hip`, `LF_thigh`, …)
  so the exporter can map it.
- Keep the **link origins on the joint axes** as in the generator (`model/generator/params.py`)
  and all frames parallel to `base_link` at the zero pose.
- Do not move the servo seats, the arm faces at +21.0 mm (horn) / −27.5 mm (idler) or
  the clearances around the discs and plugs (see `model/generator/README.md`).
- Assign real materials or measured masses, the export takes the mass properties from here.

Large binary files: consider [Git LFS](https://git-lfs.com/) (`git lfs track "*.SLDPRT" "*.SLDASM"`).
