# CAD → URDF export drop zone

Put the output of the CAD URDF exporter here, as exported:

```
export/
├── rename.yaml                 map exporter names -> mcdog names (copy rename.example.yaml)
└── mcdog/                      exporter package (SolidWorks to URDF Exporter layout)
    ├── urdf/mcdog.urdf
    ├── meshes/*.STL
    └── ...                     (package.xml, launch/, config/ from the exporter are ignored)
```

Then import:

```bash
python tools/import_urdf.py model/export/mcdog/urdf/mcdog.urdf \
    --rename model/export/rename.yaml \
    --collisions-from model/generator/urdf/quadruped.urdf
```

`--collisions-from` replaces the exporter's mesh collisions with the generator's simple
boxes and foot spheres. That is faster and more stable for RL. Drop it once the CAD
has its own simplified collision bodies.

See [docs/model-pipeline.md](../../docs/model-pipeline.md) for the exporter settings.
