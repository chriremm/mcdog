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
  // contour of round parts: one line segment per curved triangle, found in the vertex shader.
  // g = n·v at the three corners (smoothed normal, view direction); the outline runs where g
  // changes sign, linearly interpolated along the triangle's edges. Both vertices of the segment
  // get the same triangle (instanced) and pick the first / second crossing; triangles without a
  // crossing collapse to a point. Neighbouring triangles share their crossings, so the outline is
  // one continuous line that glides over the surface while the view turns, no popping edges.
  // Normals live in the unscaled link frame; the object's scale is the int16 bbox, so they are
  // scaled by `half` first and the normal matrix (which contains 1/half) brings them back.
  const contourVS = `
    attribute vec3 p0; attribute vec3 p1; attribute vec3 p2;
    attribute vec3 m0; attribute vec3 m1; attribute vec3 m2;
    uniform vec3 uHalf;
    float g(vec3 m, vec3 mv) { return dot(normalize(normalMatrix * (m * uHalf)), normalize(-mv)); }
    void main() {
      vec3 a = (modelViewMatrix * vec4(p0, 1.0)).xyz;
      vec3 b = (modelViewMatrix * vec4(p1, 1.0)).xyz;
      vec3 c = (modelViewMatrix * vec4(p2, 1.0)).xyz;
      float ga = g(m0, a), gb = g(m1, b), gc = g(m2, c);
      bool sa = ga >= 0.0, sb = gb >= 0.0, sc = gc >= 0.0;
      vec3 ab = mix(a, b, ga / (ga - gb));
      vec3 bc = mix(b, c, gb / (gb - gc));
      vec3 ca = mix(c, a, gc / (gc - ga));
      vec3 q;
      bool second = position.x > 0.5;
      if (sa == sb && sb == sc) q = a;                     // no outline here: collapse
      else if (sa == sb) q = second ? ca : bc;
      else if (sb == sc) q = second ? ca : ab;
      else q = second ? bc : ab;
      gl_Position = projectionMatrix * vec4(q, 1.0);
    }`;
  const contourFS = `
    uniform float uOpacity;
    void main() { gl_FragColor = vec4(vec3(1.0), uOpacity); }`;
  const contourMaterial = (half) => new THREE.ShaderMaterial({
    uniforms: { uHalf: { value: new THREE.Vector3().fromArray(half) },
                uOpacity: { value: coarse ? 0.5 : 0.42 } },
    vertexShader: contourVS,
    fragmentShader: contourFS,
    transparent: true,
    blending: THREE.AdditiveBlending,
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
      const ct = info.contour;
      if (ct && ct.triangles) {
        const cg = new THREE.InstancedBufferGeometry();
        cg.setAttribute("position", new THREE.Float32BufferAttribute([0, 0, 0, 1, 0, 0], 3));
        const pos = new THREE.InstancedInterleavedBuffer(new Int16Array(edges, ct.pos, ct.triangles * 9), 9);
        const nrm = new THREE.InstancedInterleavedBuffer(new Int8Array(edges, ct.nrm, ct.triangles * 9), 9);
        for (let k = 0; k < 3; k++) {
          cg.setAttribute(`p${k}`, new THREE.InterleavedBufferAttribute(pos, 3, 3 * k, true));
          cg.setAttribute(`m${k}`, new THREE.InterleavedBufferAttribute(nrm, 3, 3 * k, true));
        }
        cg.instanceCount = ct.triangles;
        const outline = new THREE.LineSegments(cg, contourMaterial(info.half));
        outline.position.fromArray(info.center);
        outline.scale.fromArray(info.half);
        outline.frustumCulled = false;
        g.add(outline);
      }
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

const zAxis = new THREE.Vector3(0, 0, 1);

function makePlayer(gait, joints, settle) {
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
  // after the walk the robot settles into a clean, symmetric stand: hips (HAA) at 0, the same
  // HFE / KFE on all legs (the mean of the standing frame before the walk), the body level.
  // It starts the moment the walk stops and lasts `settle` s (the intro passes the camera
  // pull time, so straightening up and zooming out are one motion with the same easing)
  const S = F[start], stand = new Array(nj).fill(0);
  for (const kind of ["HFE", "KFE"]) {
    const ks = gait.joint_names.map((nm, k) => (nm.endsWith(kind) ? k : -1)).filter((k) => k >= 0);
    const mean = ks.reduce((acc, k) => acc + S[7 + k], 0) / ks.length;
    for (const k of ks) stand[k] = mean;
  }
  const zStand = S[2], settleAt = (stop - start) * dt;
  return {
    duration: Math.max((n - 1 - start) * dt, settleAt + settle),
    walkEnd: settleAt,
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
      const w = ease((t - settleAt) / settle);
      if (w > 0) {                                   // level the body, keep its heading (z-up)
        const q = body.quaternion;
        const yaw = Math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z));
        tmpQ.setFromAxisAngle(zAxis, yaw);
        body.quaternion.slerp(tmpQ, w);
        body.position.z += (zStand - body.position.z) * w;
      }
      for (let k = 0; k < nj; k++) {
        const j = map[k];
        const q = A[7 + k] + (B[7 + k] - A[7 + k]) * a;
        if (j) j.group.quaternion.setFromAxisAngle(j.axis, q + (stand[k] - q) * w);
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
    absorb(daz) { goal.az += daz; view.az += daz; },   // take over an offset without a jump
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
const PULL = 2.2;         // s camera move to the hero shot, starting when the walk stops;
                          // the robot settles into its stand over the same time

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
  const player = makePlayer(assets.gait, joints, PULL);
  // aim at the middle of the whole robot (legs included) in its final standing pose
  player.set(player.duration);
  scene.updateMatrixWorld(true);
  new THREE.Box3().setFromObject(body).getCenter(target);
  // begin the walk just outside the left edge of the walk shot (robot ~0.3 m long)
  const sh0 = shots();
  const halfW = sh0.walk.dist * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * camera.aspect;
  const skipTo = player.timeAtX(-(halfW + 0.22));
  const walkEnd = PAUSE + player.walkEnd - skipTo;
  const pullStart = walkEnd;                        // settle and camera pull together
  const introEnd = pullStart + PULL;
  let t0 = performance.now() / 1000;
  let skipped = reduceMotion;
  let swayT0 = null;                                 // intro time when the idle sway began
  let sway = 0;                                      // last idle sway offset (rad)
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
    // the sway starts at 0 when the intro ends and fades in, so the hero shot does not jump
    if (skipped && swayT0 === null) swayT0 = t;
    const ts = swayT0 === null ? 0 : t - swayT0;
    // the first touch stops it: the controls take over its current offset, so nothing jumps
    if (sway && controls.used()) { controls.absorb(sway); sway = 0; }
    const v = controls.step();
    const idle = skipped && !reduceMotion && !controls.used() ? 0.06 * Math.sin(ts / 6) * ease(ts / 3) : 0;
    sway = idle;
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
