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
| `assets/gait_back.json`, `gait_side.json`, `gait_turn.json` | the same policy backwards, sideways (left), turning left on the spot, for the walk buttons (a button only shows when its file loads) | `record_motion.py --headless --hold_heading 2 --out site/assets/gait_back.json --script "0.6:0,1.0:-0.3,4.0:-0.3,0.8:0,1.5:0"` (without `--hold_heading` the policy turns ~100° walking backwards), side: `--hold_heading 2 --script "0.6:0:0,1.0:0:0.15,4.0:0:0.15,0.8:0:0,1.5:0:0"`, turn: `--script "0.6:0:0:0,1.0:0:0:0.6,4.2:0:0:0.6,0.8:0:0:0,1.5:0:0:0"` (phases `duration:vx[:vy[:wz]]`) |
| `assets/sim/v78_{forward,side,turn,back}.mp4/.jpg/.json` | the walk player's simulation side: Isaac Lab renderings with policy v7.8_1118_airvar (2:3, 30 fps), video frame k = JSON frame k | `python sim/isaaclab/scripts/record_motion.py --headless --video …` on the training PC |
| `assets/sim/v78_getup.mp4/.jpg/.json` | the get-up clip's simulation side: lying on the right side, recovery policy (mcdog_recovery r5, model_9900) from 1.5 s, then v7.8 walking forward, like the robot's controller | `python sim/isaaclab/scripts/record_getup.py --headless --enable_cameras --video …` on the training PC |
| `assets/sim/v78_swarm.mp4/.jpg` | 400 robots, the camera follows one for 3 s and pulls out (16:9) | Isaac Lab, script not in the repo yet |
| `assets/servo_step.json` | the step response in the Build section (drawn as SVG by `js/chart.js` in the page's colours): the three curves traced from `docs/media/servo_step_response_light.png` (1 ms per pixel column, resampled to 2 ms), the t90 values from the measured table in `docs/sim2real.md` | replace with the raw traces of `tools/gain_test.py` once they are on the laptop |

Run both generators again after a new CAD import (`tools/import_urdf.py`) or a better policy.
The page starts the walk just outside the left edge, so the length of the recorded walk only has to be
long enough for the widest screen.

## Publish

- **Vercel** (works with the private repo): import the GitHub repo, set *Root Directory* to `site`,
  framework preset *Other*, no build command. Every push to `main` deploys.
- **GitHub Pages** (once the repo is public): Settings → Pages → *GitHub Actions*, upload `site/` as the
  artifact, or deploy from a `gh-pages` branch. `.nojekyll` is already there.

Live at https://mcdog-robot.vercel.app, open to search engines: `robots.txt` with the sitemap
(`sitemap.xml`), a canonical link, Open Graph / Twitter tags (`assets/og.jpg`, 1200 × 630) and JSON-LD
in every page. `vercel.json` sends the old `mcdog-puce.vercel.app` there with a 301 and marks every
other host (preview deployments) `noindex`. A new page goes into `sitemap.xml` too.

## Notes

- Phones: the camera framing follows the aspect ratio (portrait: the robot above the title), the pixel
  ratio is capped at 2, the lines are a bit brighter on touch screens.
- Posing: after the intro a leg can be dragged in the hero view (hip, thigh or shank turns about its
  joint), `control joints` opens sliders for all 12 joints, `reset` goes back. Collisions are the links'
  bounding boxes (shrunk by 10 %), the legs stop at the first contact; the body stays put and the
  floor grid lies below the reach of the legs. Knees are limited to ±150°.
- `walk` opens the walk mode: the robot goes back to the stand, the floor grid comes up to its feet,
  posing is off and the buttons forward / back / sideways / turn / × replace the others. Each button
  plays its recording on the spot (greyed out until it is done), the floor slides and turns under the
  robot (its smoothed root path) and carries over from one recording to the next; `turn` turns the
  robot itself, it keeps the new heading. × (or Esc) ends the mode, the floor sinks away. The camera
  stays free to rotate and zoom.
- Theme: black all the way down. `LIGHT_BELOW_HERO` in `js/main.js` turns the page cream below the
  hero (the robot is then drawn in ink, `style.css` body.light).
- `prefers-reduced-motion`: no intro, the page starts in the final pose. `skip`, Esc or Space end the intro.
- Videos of the real robot (`assets/video/`, see its README): `js/videos.js` loads and plays each clip
  only while it is on screen (muted, looped, inline), a tap pauses it. The square and the 360° turn
  are drawn next to their clip from the robot's log (`*.track.csv`), in sync with the video: the
  odometry path from above and the heading as a dial. The emote clip has chapter buttons (times set
  by eye in `index.html`, `data-chapters`). With `prefers-reduced-motion` nothing autoplays, the clips
  get controls. A local preview needs a server with range requests to seek (`python3 -m http.server`
  plays the clips, but cannot jump in them).
- Text and sections are placeholders where real content is still missing (build guide, links).
