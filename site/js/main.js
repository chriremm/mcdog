// mcdog website: the robot as white edges on black, walking in from the side (real gait from
// simulation), stopping, then the camera pulls back and the page appears.
//
// Data (generated, see tools/site_assets.py and sim/isaaclab/scripts/record_motion.py):
//   assets/mcdog_model.json  kinematic tree (URDF joints) + per link: offset / count / bbox of its edges
//   assets/mcdog_edges.bin   int16 edge vertices per link, normalized to the link's bbox
//   assets/gait.json         50 Hz frames [x, y, z, qw, qx, qy, qz, joint angles...] (z-up, metres)
import * as THREE from "three";

const canvas = document.getElementById("stage");
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
const coarse = matchMedia("(pointer: coarse)").matches;

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setClearColor(0x000000, 1);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(28, 1, 0.01, 30);
const world = new THREE.Group();
world.rotation.x = -Math.PI / 2;           // URDF / Isaac are z-up, three.js is y-up
scene.add(world);
const body = new THREE.Group();             // root pose of the robot (base_link)
world.add(body);

// ------------------------------------------------------------------------------------ model
async function loadAssets() {
  const [model, edges, gait] = await Promise.all([
    fetch("assets/mcdog_model.json").then((r) => r.json()),
    fetch("assets/mcdog_edges.bin").then((r) => r.arrayBuffer()),
    fetch("assets/gait.json").then((r) => r.json()),
  ]);
  return { model, edges, gait };
}

function buildRobot(model, edges) {
  const material = new THREE.LineBasicMaterial({
    color: 0xffffff,
    transparent: true,
    opacity: coarse ? 0.32 : 0.24,        // phones: fewer pixels per line, a bit brighter
    blending: THREE.AdditiveBlending,      // overlapping edges glow: the X-ray look
    depthWrite: false,
    depthTest: false,
  });
  const links = {};
  for (const [name, info] of Object.entries(model.links)) {
    const g = new THREE.Group();
    g.name = name;
    if (info) {
      const arr = new Int16Array(edges, info.offset, info.segments * 6);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.Int16BufferAttribute(arr, 3, true));
      const lines = new THREE.LineSegments(geo, material);
      lines.position.fromArray(info.center);   // dequantize on the GPU: bbox centre and half size
      lines.scale.fromArray(info.half);
      lines.frustumCulled = false;
      g.add(lines);
    }
    links[name] = g;
  }
  const joints = {};
  for (const j of model.joints) {
    const frame = new THREE.Group();          // fixed joint origin in the parent link
    frame.position.fromArray(j.xyz);
    frame.quaternion.setFromEuler(new THREE.Euler(j.rpy[0], j.rpy[1], j.rpy[2], "ZYX"));
    const motion = new THREE.Group();         // rotates about the joint axis
    frame.add(motion);
    motion.add(links[j.child]);
    links[j.parent].add(frame);
    if (j.type === "revolute" || j.type === "continuous")
      joints[j.name] = { group: motion, axis: new THREE.Vector3().fromArray(j.axis).normalize() };
  }
  body.add(links[model.root]);
  return joints;
}

// ------------------------------------------------------------------------------------- gait
const tmpQ = new THREE.Quaternion();
const tmpQ2 = new THREE.Quaternion();

function makePlayer(gait, joints) {
  const F = gait.frames, n = F.length, dt = gait.dt;
  const nj = gait.joint_names.length;
  const map = gait.joint_names.map((name) => joints[name] || null);
  const x0 = F[0][0];
  let start = 0;                                     // first moving frame (the recording begins standing)
  while (start < n - 1 && F[start][0] - x0 < 0.002) start++;
  start = Math.max(0, start - 6);
  const xEnd = F[n - 1][0];
  let stop = n - 1;                                  // last frame where the base still moves
  while (stop > start && Math.abs(F[stop][0] - F[stop - 1][0]) < 0.00015) stop--;
  return {
    duration: (n - 1 - start) * dt,
    walkEnd: (stop - start) * dt,
    distance: xEnd - F[start][0],
    timeAtX(x) {                                     // first time the base passes x (relative to the end)
      for (let i = start; i < n; i++) if (F[i][0] - xEnd >= x) return (i - start) * dt;
      return 0;
    },
    set(t) {                                         // t in s from the first moving frame
      const s = Math.min(Math.max(t / dt + start, 0), n - 1);
      const i = Math.min(Math.floor(s), n - 2), a = s - i;
      const A = F[i], B = F[i + 1];
      body.position.set(A[0] + (B[0] - A[0]) * a - xEnd, A[1] + (B[1] - A[1]) * a, A[2] + (B[2] - A[2]) * a);
      tmpQ.set(A[4], A[5], A[6], A[3]);
      tmpQ2.set(B[4], B[5], B[6], B[3]);
      body.quaternion.copy(tmpQ).slerp(tmpQ2, a);
      for (let k = 0; k < nj; k++) {
        const j = map[k];
        if (j) j.group.quaternion.setFromAxisAngle(j.axis, A[7 + k] + (B[7 + k] - A[7 + k]) * a);
      }
    },
  };
}

// ------------------------------------------------------------------------------------ camera
// Two shots: "walk" (side view, tight, the robot enters from the left and stops in the middle)
// and "hero" (pulled back, three-quarter view from the front, the robot to one side of the text).
const target = new THREE.Vector3(0, 0.1, 0);        // three.js coords (y up); robot ends at x = 0
const ease = (u) => (u <= 0 ? 0 : u >= 1 ? 1 : u * u * (3 - 2 * u));
const lerp = (a, b, u) => a + (b - a) * u;

function shots() {
  const aspect = window.innerWidth / window.innerHeight;
  const portrait = aspect < 0.9;
  const tanH = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
  // walk: visible half-width at the robot. Portrait phones: the robot fills ~80 % of the width
  const halfW = portrait ? 0.2 : Math.min(0.42, 0.24 * aspect);
  const walkDist = halfW / (tanH * aspect);
  const heroDist = walkDist * (portrait ? 1.35 : 1.75);
  return {
    walk: { az: 0, el: THREE.MathUtils.degToRad(4), dist: walkDist, tx: 0, ox: 0, oy: 0 },
    hero: {
      az: THREE.MathUtils.degToRad(portrait ? 50 : 56),       // around to the front: it faces the viewer
      el: THREE.MathUtils.degToRad(portrait ? 16 : 14),
      dist: heroDist,
      tx: 0,
      ox: portrait ? 0 : -0.18,     // desktop: robot right of the text; phones: robot above it
      oy: portrait ? 0.13 : 0.06,
    },
  };
}

function placeCamera(s, idle = 0) {
  const az = s.az + idle;
  const x = target.x + s.tx + s.dist * Math.sin(az) * Math.cos(s.el);
  const y = target.y + s.dist * Math.sin(s.el);
  const z = target.z + s.dist * Math.cos(az) * Math.cos(s.el);
  camera.position.set(x, y, z);
  camera.lookAt(target.x + s.tx, target.y, target.z);
  const w = window.innerWidth, h = window.innerHeight;
  // setViewOffset moves the visible window: +x shows more to the right = robot moves left
  camera.setViewOffset(w, h, s.ox * w, s.oy * h, w, h);
}

// ---------------------------------------------------------------------------------- controls
// After the intro: drag to rotate, wheel / pinch to zoom, double click / tap to reset.
// The page still scrolls: on touch a vertical swipe scrolls (touch-action: pan-y), a horizontal
// one rotates; the wheel zooms only over the robot and only until a zoom limit, then it scrolls.
const ZOOM_MIN = 0.45, ZOOM_MAX = 2.0;
const EL_MIN = THREE.MathUtils.degToRad(-8), EL_MAX = THREE.MathUtils.degToRad(80);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

function setupControls(isActive) {
  const goal = { az: 0, el: 0, zoom: 1 };     // where the user dragged to
  const view = { az: 0, el: 0, zoom: 1 };     // eased towards goal every frame
  const pts = new Map();
  let pinch = null, lastTap = 0, used = false;
  const hint = document.getElementById("hint");
  if (hint && coarse) hint.textContent = "swipe sideways to rotate · pinch to zoom";
  const touched = () => {
    if (!used) { used = true; document.body.classList.add("touched"); }
  };
  const reset = () => { goal.az = 0; goal.el = 0; goal.zoom = 1; };
  const radPerPx = () => 5.5 / Math.max(window.innerWidth, 600);
  const two = () => {
    const [a, b] = [...pts.values()];
    return { d: Math.hypot(a.x - b.x, a.y - b.y) || 1, cy: (a.y + b.y) / 2, zoom: goal.zoom, el: goal.el };
  };

  canvas.addEventListener("pointerdown", (e) => {
    if (!isActive()) return;
    pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
    canvas.setPointerCapture(e.pointerId);
    canvas.classList.add("dragging");
    if (pts.size === 2) pinch = two();
    if (e.pointerType !== "mouse" && pts.size === 1) {
      const now = performance.now();
      if (now - lastTap < 320) reset();
      lastTap = now;
    }
  });
  canvas.addEventListener("pointermove", (e) => {
    const p = pts.get(e.pointerId);
    if (!p) return;
    const dx = e.clientX - p.x, dy = e.clientY - p.y;
    p.x = e.clientX;
    p.y = e.clientY;
    const k = radPerPx();
    if (pts.size === 1) {
      goal.az -= dx * k;                                   // drag right: the robot turns right
      if (e.pointerType === "mouse") goal.el += dy * k;   // touch: vertical swipes scroll the page
      if (Math.abs(dx) + Math.abs(dy) > 0) touched();
    } else if (pts.size === 2 && pinch) {
      const now = two();
      goal.zoom = clamp(pinch.zoom * (pinch.d / now.d), ZOOM_MIN, ZOOM_MAX);
      goal.el = pinch.el + (now.cy - pinch.cy) * k;
      touched();
    }
  });
  const end = (e) => {
    pts.delete(e.pointerId);
    pinch = pts.size === 2 ? two() : null;
    if (!pts.size) canvas.classList.remove("dragging");
  };
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);   // the browser took over (vertical scroll)
  canvas.addEventListener("dblclick", reset);

  const center = new THREE.Vector3();
  window.addEventListener("wheel", (e) => {
    if (!isActive() || window.scrollY > 4 || e.ctrlKey) return;
    // only over the robot: project its centre, accept a circle around it
    center.copy(target).project(camera);
    const sx = (center.x + 1) / 2 * window.innerWidth, sy = (1 - center.y) / 2 * window.innerHeight;
    const r = 0.36 * Math.min(window.innerWidth, window.innerHeight) / Math.sqrt(view.zoom);
    if (Math.hypot(e.clientX - sx, e.clientY - sy) > r) return;
    const z = clamp(goal.zoom * Math.exp(e.deltaY * 0.0015), ZOOM_MIN, ZOOM_MAX);
    if (Math.abs(z - goal.zoom) < 1e-4) return;          // at the limit: let the page scroll
    e.preventDefault();
    goal.zoom = z;
    touched();
  }, { passive: false });

  return {
    used: () => used,
    step() {                                             // ease, returns the eased offsets
      goal.el = clamp(goal.el, EL_MIN - 0.3, EL_MAX);
      for (const key of ["az", "el", "zoom"]) view[key] += (goal[key] - view[key]) * 0.16;
      return view;
    },
  };
}

function blend(a, b, u) {
  const e = ease(u);
  const out = {};
  for (const k of Object.keys(a)) out[k] = lerp(a[k], b[k], e);
  return out;
}

function resize() {
  const w = window.innerWidth, h = window.innerHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}

// ------------------------------------------------------------------------------------- intro
const PAUSE = 0.5;        // s of black before the robot appears at the left edge
const HOLD = 0.6;         // s standing after it stopped, before the camera moves
const PULL = 2.2;         // s camera move to the hero shot

async function main() {
  resize();
  window.addEventListener("resize", resize);
  let assets;
  try {
    assets = await loadAssets();
  } catch (e) {
    console.error("mcdog: assets failed to load", e);
    document.body.classList.remove("intro");
    return;
  }
  const joints = buildRobot(assets.model, assets.edges);
  const player = makePlayer(assets.gait, joints);
  // aim at the middle of the whole robot (legs included) in its final standing pose
  player.set(player.duration);
  scene.updateMatrixWorld(true);
  new THREE.Box3().setFromObject(body).getCenter(target);
  // begin the walk just outside the left edge of the walk shot (robot ~0.3 m long)
  const sh0 = shots();
  const halfW = sh0.walk.dist * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * camera.aspect;
  const skipTo = player.timeAtX(-(halfW + 0.22));
  const walkEnd = PAUSE + player.walkEnd - skipTo;
  const pullStart = walkEnd + HOLD;
  const introEnd = pullStart + PULL;
  let t0 = performance.now() / 1000;
  let skipped = reduceMotion;
  const controls = setupControls(() => skipped);
  const finish = () => {
    skipped = true;
    document.body.classList.remove("intro");
  };
  document.getElementById("skip").addEventListener("click", finish);
  window.addEventListener("keydown", (e) => { if (e.key === "Escape" || e.key === " ") finish(); }, { once: true });
  if (reduceMotion) finish();

  function frame() {
    const t = performance.now() / 1000 - t0;
    const sh = shots();
    let cam, tw;
    if (skipped) {
      tw = player.duration;                          // standing, last frame
      cam = sh.hero;
    } else {
      tw = skipTo + Math.max(0, t - PAUSE);
      const u = (t - pullStart) / PULL;
      cam = u <= 0 ? sh.walk : blend(sh.walk, sh.hero, u);
      if (t >= introEnd - 0.6 && document.body.classList.contains("intro")) document.body.classList.remove("intro");
      if (t >= introEnd) skipped = true;
    }
    player.set(Math.min(tw, player.duration));
    // after the intro: the user's rotation / zoom, a slow sway until they touch it, and the
    // robot fades while the page scrolls
    const v = controls.step();
    const idle = skipped && !reduceMotion && !controls.used() ? 0.06 * Math.sin(performance.now() / 1000 / 6) : 0;
    if (skipped) {
      cam = { ...cam, az: cam.az + v.az, el: clamp(cam.el + v.el, EL_MIN, EL_MAX), dist: cam.dist * v.zoom };
    }
    placeCamera(cam, idle);
    const fade = Math.min(1, window.scrollY / (window.innerHeight * 0.9));
    canvas.style.opacity = String(1 - 0.75 * fade);
    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  }
  t0 = performance.now() / 1000;
  requestAnimationFrame(frame);
}

main();
