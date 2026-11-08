# mcdog website

Static site, no build step: `index.html`, `style.css`, `js/main.js` (three.js from jsDelivr) and
generated data in `assets/`. The intro: black screen, the robot (white edges, X-ray look) walks in
from the left with a real gait from the simulation, stops, the camera pulls back, the page appears.

## Look at it locally

```bash
cd site && python3 -m http.server 8000      # http://localhost:8000
```

`fetch` needs http, opening `index.html` as a file does not work.

## Regenerate the data

| File | From | Command |
|---|---|---|
| `assets/mcdog_model.json`, `assets/mcdog_edges.bin` | the URDF meshes: fixed lines where the surface bends > 30°, plus the curved triangles of a decimated copy with smoothed corner normals (the shader draws the line inside each triangle where the surface turns away from the camera: one continuous outline of round parts that glides with the view), int16 positions / int8 normals per link, and the kinematic tree | `python tools/site_assets.py` (`--angle 25` more fixed lines, `--keep 0.5` finer outlines, bigger file; needs `pip install fast-simplification`) |
| `assets/gait.json` | a trained policy in Isaac Lab following a scripted command (stand, walk, stop, stand), 50 Hz root pose + joint angles | `python sim/isaaclab/scripts/record_motion.py --headless --script "0.6:0,1.0:0.35,5.0:0.35,0.8:0,2.5:0"` (Isaac Lab environment) |
| `assets/servo_step_response_dark.png` | `docs/media/` | copy |

Run both generators again after a new CAD import (`tools/import_urdf.py`) or a better policy.
The page starts the walk just outside the left edge, so the length of the recorded walk only has to be
long enough for the widest screen.

## Publish

- **Vercel** (works with the private repo): import the GitHub repo, set *Root Directory* to `site`,
  framework preset *Other*, no build command. Every push to `main` deploys.
- **GitHub Pages** (once the repo is public): Settings → Pages → *GitHub Actions*, upload `site/` as the
  artifact, or deploy from a `gh-pages` branch. `.nojekyll` is already there.

## Notes

- Phones: the camera framing follows the aspect ratio (portrait: the robot above the title), the pixel
  ratio is capped at 2, the lines are a bit brighter on touch screens.
- `prefers-reduced-motion`: no intro, the page starts in the final pose. `skip`, Esc or Space end the intro.
- Text and sections are placeholders where real content is still missing (videos, build guide, links).
