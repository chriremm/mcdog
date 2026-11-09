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

// with LIGHT_BELOW_HERO the page turns cream once scrolled past the middle of the hero
// (style.css body.light, the robot then in ink); off: black all the way down
const LIGHT_BELOW_HERO = false;
const themeMeta = document.querySelector('meta[name="theme-color"]');
function updateTheme() {
  const light = LIGHT_BELOW_HERO && window.scrollY > window.innerHeight * 0.55;
  if (light === document.body.classList.contains("light")) return;
  document.body.classList.toggle("light", light);
  if (themeMeta) themeMeta.content = light ? "#f3eee3" : "#000000";
}
window.addEventListener("scroll", updateTheme, { passive: true });
updateTheme();

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setClearColor(0x000000, 1);

// Theme of the 3D view, shared by every line material: uLight 0 = white lines added onto black
// (they glow where they overlap), 1 = ink lines drawn over cream (the light page, style.css).
// One blend for both: out = c*a + dst*(1 - a*uLight) with premultiplied c*a, so it fades smoothly
// from additive to normal blending.
const INK = new THREE.Color(0x1d1a16), CREAM = new THREE.Color(0xf3eee3), BLACK = new THREE.Color(0x000000);
const themeU = { uLight: { value: 0 }, uInk: { value: INK } };
const LINE_BLEND = {
  transparent: true, depthWrite: false, depthTest: false,
  blending: THREE.CustomBlending, blendEquation: THREE.AddEquation,
  blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
};
// fragment helper: the tint (white, or the green / red highlights) in the current theme
const INK_GLSL = `
  uniform float uLight; uniform vec3 uInk;
  vec4 themed(vec3 tint, float a) {
    float sat = max(tint.r, max(tint.g, tint.b)) - min(tint.r, min(tint.g, tint.b));
    vec3 c = mix(tint, mix(uInk, tint * 0.7, sat), uLight);
    a *= 1.0 + 0.5 * uLight;                     // ink on cream needs a little more
    return vec4(c * a, a * uLight);
  }`;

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
  // the fixed edges; overlapping edges glow in the dark theme: the X-ray look
  const edgeMaterial = () => new THREE.ShaderMaterial({
    uniforms: { uColor: { value: new THREE.Color(0xffffff) },
                uOpacity: { value: coarse ? 0.32 : 0.24 },   // phones: fewer pixels per line, brighter
                ...themeU },
    vertexShader: "void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
    fragmentShader: `${INK_GLSL}
      uniform vec3 uColor; uniform float uOpacity;
      void main() { gl_FragColor = themed(uColor, uOpacity); }`,
    ...LINE_BLEND,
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
  const contourFS = `${INK_GLSL}
    uniform vec3 uColor; uniform float uOpacity;
    void main() { gl_FragColor = themed(uColor, uOpacity); }`;
  const contourMaterial = (half) => new THREE.ShaderMaterial({
    uniforms: { uHalf: { value: new THREE.Vector3().fromArray(half) },
                uColor: { value: new THREE.Color(0xffffff) },
                uOpacity: { value: coarse ? 0.5 : 0.42 },
                ...themeU },
    vertexShader: contourVS,
    fragmentShader: contourFS,
    ...LINE_BLEND,
  });
  const links = {};
  for (const [name, info] of Object.entries(model.links)) {
    const g = new THREE.Group();
    g.name = name;
    g.userData.mats = [];                     // own materials: a leg can light up on its own
    if (info) {
      const arr = new Int16Array(edges, info.offset, info.segments * 6);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.Int16BufferAttribute(arr, 3, true));
      const lm = edgeMaterial();
      g.userData.mats.push({ mat: lm, base: lm.uniforms.uOpacity.value });
      const lines = new THREE.LineSegments(geo, lm);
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
        const cm = contourMaterial(info.half);
        g.userData.mats.push({ mat: cm, base: cm.uniforms.uOpacity.value });
        const outline = new THREE.LineSegments(cg, cm);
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
      joints[j.name] = { name: j.name, group: motion, frame, child: j.child, limit: j.limit,
                         axis: new THREE.Vector3().fromArray(j.axis).normalize() };
  }
  body.add(links[model.root]);
  return { joints, links };
}

// ------------------------------------------------------------------------------------- gait
const tmpQ = new THREE.Quaternion();
const tmpColor = new THREE.Color();
const tmpQ2 = new THREE.Quaternion();

const zAxis = new THREE.Vector3(0, 0, 1);
const START_BLEND = 0.4;          // s from the symmetric stand into the recorded first frame

// ref: {stand, zStand} of another player, so every recording ends in the very same stand
function makePlayer(gait, joints, settle, ref = null) {
  const F = gait.frames, n = F.length, dt = gait.dt;
  const nj = gait.joint_names.length;
  const map = gait.joint_names.map((name) => joints[name] || null);
  const yawOf = (f) => Math.atan2(2 * (f[3] * f[6] + f[4] * f[5]), 1 - 2 * (f[5] * f[5] + f[6] * f[6]));
  const Y = [yawOf(F[0])];                           // heading, unwrapped (turning clips pass +-pi)
  for (let i = 1; i < n; i++) {
    const d = yawOf(F[i]) - yawOf(F[i - 1]);
    Y.push(Y[i - 1] + d - 2 * Math.PI * Math.round(d / (2 * Math.PI)));
  }
  // base motion between two frames: metres, a turn counts 5 cm per rad
  const moved = (i, j) => Math.hypot(F[i][0] - F[j][0], F[i][1] - F[j][1]) + 0.05 * Math.abs(Y[i] - Y[j]);
  let start = 0;                                     // first moving frame (the recording begins standing)
  while (start < n - 1 && moved(start, 0) < 0.002) start++;
  start = Math.max(0, start - 6);
  const xEnd = F[n - 1][0];
  let stop = n - 1;                                  // last frame where the base still moves
  while (stop > start && moved(stop, stop - 1) < 0.00015) stop--;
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
  if (ref) gait.joint_names.forEach((nm, k) => { if (nm in ref.stand) stand[k] = ref.stand[nm]; });
  const zStand = ref ? ref.zStand : S[2], settleAt = (stop - start) * dt;
  // the root path smoothed over ~0.5 s (x relative to the end, y, heading): the walk button keeps
  // the robot in place and moves the floor by this; the sway of every step stays on the robot
  const W = Math.round(0.25 / dt), path = [];
  for (let i = 0; i < n; i++) {
    let x = 0, y = 0, h = 0, m = 0;
    for (let k = Math.max(0, i - W); k <= Math.min(n - 1, i + W); k++, m++) {
      x += F[k][0] - xEnd; y += F[k][1]; h += Y[k];
    }
    path.push([x / m, y / m, h / m]);
  }
  return {
    duration: Math.max((n - 1 - start) * dt, settleAt + settle),
    walkEnd: settleAt,
    ref: { stand: Object.fromEntries(gait.joint_names.map((nm, k) => [nm, stand[k]])), zStand },
    distance: xEnd - F[start][0],
    timeAtX(x) {                                     // first time the base passes x (relative to the end)
      for (let i = start; i < n; i++) if (F[i][0] - xEnd >= x) return (i - start) * dt;
      return 0;
    },
    rootAt(t) {                                      // smoothed {x, y, yaw} at player time t
      const s = Math.min(Math.max(t / dt + start, 0), n - 1);
      const i = Math.min(Math.floor(s), n - 2), a = s - i;
      const A = path[i], B = path[i + 1];
      return { x: lerp(A[0], B[0], a), y: lerp(A[1], B[1], a), yaw: lerp(A[2], B[2], a) };
    },
    set(t) {                                         // t in s from the first moving frame
      const s = Math.min(Math.max(t / dt + start, 0), n - 1);
      const i = Math.min(Math.floor(s), n - 2), a = s - i;
      const A = F[i], B = F[i + 1];
      body.position.set(A[0] + (B[0] - A[0]) * a - xEnd, A[1] + (B[1] - A[1]) * a, A[2] + (B[2] - A[2]) * a);
      tmpQ.set(A[4], A[5], A[6], A[3]);
      tmpQ2.set(B[4], B[5], B[6], B[3]);
      body.quaternion.copy(tmpQ).slerp(tmpQ2, a);
      // the same stand blends in at the very start, so a walk can begin from it (walk button)
      const w = Math.max(ease((t - settleAt) / settle), 1 - ease(t / START_BLEND));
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
  const aspect = canvas.clientWidth / canvas.clientHeight;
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
  const w = canvas.clientWidth, h = canvas.clientHeight;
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

function setupControls(isActive, claim) {   // claim(e): a leg took this pointer
  const goal = { az: 0, el: 0, zoom: 1 };     // where the user dragged to
  const view = { az: 0, el: 0, zoom: 1 };     // eased towards goal every frame
  const pts = new Map();
  let pinch = null, lastTap = 0, used = false;
  const hint = document.getElementById("hint");
  if (hint && coarse) hint.textContent = "drag a leg to move it · swipe over the robot to turn it · pinch to zoom";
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
    if (!isActive() || (!pts.size && claim && claim(e))) return;
    // touch: up / down only when the finger started on the robot (elsewhere it scrolls the page)
    pts.set(e.pointerId, { x: e.clientX, y: e.clientY, tilt: e.pointerType === "mouse" || overRobot(e.clientX, e.clientY) });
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
      if (p.tilt) goal.el += dy * k;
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
  function overRobot(x, y) {                         // a circle around the robot's projected centre
    if (window.scrollY > 4) return false;
    const rc = canvas.getBoundingClientRect();
    center.copy(target).project(camera);
    const sx = rc.left + (center.x + 1) / 2 * rc.width, sy = rc.top + (1 - center.y) / 2 * rc.height;
    const r = 0.36 * Math.min(window.innerWidth, window.innerHeight) / Math.sqrt(view.zoom);
    return Math.hypot(x - sx, y - sy) <= r;
  }
  // a finger that starts on the robot turns it in every direction, the page must not scroll then
  canvas.addEventListener("touchstart", (e) => {
    if (isActive() && e.touches.length === 1 && overRobot(e.touches[0].clientX, e.touches[0].clientY)) e.preventDefault();
  }, { passive: false });
  window.addEventListener("wheel", (e) => {
    if (!isActive() || e.ctrlKey || !overRobot(e.clientX, e.clientY)) return;
    const z = clamp(goal.zoom * Math.exp(e.deltaY * 0.0015), ZOOM_MIN, ZOOM_MAX);
    if (Math.abs(z - goal.zoom) < 1e-4) return;          // at the limit: let the page scroll
    e.preventDefault();
    goal.zoom = z;
    touched();
  }, { passive: false });

  return {
    used: () => used,
    touch: touched,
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

// ----------------------------------------------------------------------------------- posing
// After the intro the legs can be posed right in the hero view: drag a leg (the part under the
// pointer turns about the joint that moves it: hip HAA, thigh HFE, shank KFE) or use the sliders.
// Collisions, simple: every link is its bounding box (a bit shrunk), tested between the legs,
// legs against the body and hip against shank; a move stops at the first contact (overlaps the
// stand already has may stay). The body stays where it stood; the floor grid lies below the
// reach of the legs, so it never gets in the way. Knees: +-150 deg (the URDF allows 175).
const ACCENT = new THREE.Color(0x4ccf7e), HIT = new THREE.Color(0xff5a46), WHITE = new THREE.Color(0xffffff);
const LEGS = { LF: "front left", RF: "front right", LH: "rear left", RH: "rear right" };
const PARTS = { HAA: "hip", HFE: "thigh", KFE: "knee" };
const KNEE_MAX = THREE.MathUtils.degToRad(150);
const SHRINK = 0.9;                 // collision boxes: the bounding box is loose around round parts
const STEP = 0.035;                 // rad, a move is checked in steps this small

function obbOverlap(A, B, t0) {     // separating axis test of two oriented boxes
  t0.subVectors(B.c, A.c);
  const t = [t0.dot(A.u[0]), t0.dot(A.u[1]), t0.dot(A.u[2])];
  const R = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], AR = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
    R[i][j] = A.u[i].dot(B.u[j]);
    AR[i][j] = Math.abs(R[i][j]) + 1e-6;
  }
  const a = A.e, b = B.e;
  for (let i = 0; i < 3; i++)
    if (Math.abs(t[i]) > a[i] + b[0] * AR[i][0] + b[1] * AR[i][1] + b[2] * AR[i][2]) return false;
  for (let j = 0; j < 3; j++)
    if (Math.abs(t[0] * R[0][j] + t[1] * R[1][j] + t[2] * R[2][j]) > a[0] * AR[0][j] + a[1] * AR[1][j] + a[2] * AR[2][j] + b[j]) return false;
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
    const i1 = (i + 1) % 3, i2 = (i + 2) % 3, j1 = (j + 1) % 3, j2 = (j + 2) % 3;
    const ra = a[i1] * AR[i2][j] + a[i2] * AR[i1][j];
    const rb = b[j1] * AR[i][j2] + b[j2] * AR[i][j1];
    if (Math.abs(t[i2] * R[i1][j] - t[i1] * R[i2][j]) > ra + rb) return false;
  }
  return true;
}

function setupPose(joints, links, model, controls, isActive) {
  const angleOf = (j) => {                           // the joint angle back from its quaternion
    const q = j.group.quaternion;
    return 2 * Math.atan2(q.x * j.axis.x + q.y * j.axis.y + q.z * j.axis.z, q.w);
  };
  const setAngle = (j, v) => j.group.quaternion.setFromAxisAngle(j.axis, v);
  const legs = Object.keys(LEGS).filter((l) => joints[`${l}_HAA`]);
  const q = {}, stand = {};
  let ready = false, engaged = false;

  // collision shapes
  const box = (name) => {
    const info = model.links[name];
    return { g: links[name], lc: new THREE.Vector3().fromArray(info.center), lh: info.half.map((h) => h * SHRINK),
             c: new THREE.Vector3(), u: [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()], e: [0, 0, 0] };
  };
  const boxes = { base: box(model.root) };
  for (const l of legs) for (const p of ["hip", "thigh", "shank"]) boxes[`${l}_${p}`] = box(`${l}_${p}`);
  const pairs = [];
  for (const l of legs) {
    pairs.push(["base", `${l}_thigh`], ["base", `${l}_shank`], [`${l}_hip`, `${l}_shank`]);
  }
  for (let a = 0; a < legs.length; a++) for (let b = a + 1; b < legs.length; b++)
    for (const pa of ["hip", "thigh", "shank"]) for (const pb of ["hip", "thigh", "shank"])
      pairs.push([`${legs[a]}_${pa}`, `${legs[b]}_${pb}`]);
  for (const l of legs) {
    const j = joints[`${l}_KFE`];
    if (j) j.limit = [Math.max(-KNEE_MAX, j.limit ? j.limit[0] : -KNEE_MAX), Math.min(KNEE_MAX, j.limit ? j.limit[1] : KNEE_MAX)];
  }
  const tv = new THREE.Vector3(), tv2 = new THREE.Vector3();
  const place = (b) => {
    const m = b.g.matrixWorld;
    b.c.copy(b.lc).applyMatrix4(m);
    m.extractBasis(b.u[0], b.u[1], b.u[2]);
    for (let k = 0; k < 3; k++) b.e[k] = b.lh[k];
  };
  function evaluate() {                              // which pairs overlap
    body.updateMatrixWorld(true);
    for (const b of Object.values(boxes)) place(b);
    const hit = pairs.map(([a, b]) => obbOverlap(boxes[a], boxes[b], tv));
    return { hit };
  }
  const allowed = (s, base) => s.hit.every((h, i) => !h || base.hit[i]);
  // floor: below the lowest point any foot can reach (thigh pivot - thigh - shank to the sole)
  const floorY = () => {
    body.updateMatrixWorld(true);
    let y = Infinity;
    for (const l of legs) {
      const sh = model.links[`${l}_shank`];
      const reach = links[`${l}_shank`].parent.parent.position.length() - (sh.center[2] - sh.half[2]);
      y = Math.min(y, joints[`${l}_HFE`].frame.getWorldPosition(tv2).y - reach);
    }
    return y - 0.01;
  };
  const soleY = () => {                              // the feet in the stand: floor of the walk
    body.updateMatrixWorld(true);
    let y = Infinity;
    for (const l of legs) {
      const sh = model.links[`${l}_shank`];
      const r = links[`${l}_foot`].parent.parent.position.z - (sh.center[2] - sh.half[2]);
      y = Math.min(y, links[`${l}_foot`].getWorldPosition(tv2).y - r);
    }
    return y;
  };
  const levels = { deep: 0, sole: 0 };

  // highlight per link: sel (hover / drag, green) and hit (contact, red), eased each frame
  const glow = {};
  for (const name of Object.keys(links)) glow[name] = { sel: 0, selGoal: 0, hit: 0 };
  const flash = (s, base) => {
    s.hit.forEach((h, i) => { if (h && !base.hit[i]) for (const n of pairs[i]) glow[n === "base" ? model.root : n].hit = 1; });
  };
  const subtree = (j) => {
    const out = [];
    links[j.child].traverse((o) => { if (links[o.name] === o) out.push(o.name); });
    return out;
  };

  function init() {                                  // the stand after the intro is the reference
    if (ready) return;
    ready = true;
    for (const [name, j] of Object.entries(joints)) stand[name] = q[name] = angleOf(j);
    levels.deep = floorY();
    levels.sole = soleY();
  }
  const engage = () => {
    init();
    if (!engaged) { engaged = true; document.body.classList.add("posed"); }
    controls.touch();
  };

  function move(name, goal) {                        // as far towards goal as the contacts allow
    const j = joints[name];
    if (j.limit) goal = clamp(goal, j.limit[0], j.limit[1]);
    const q0 = q[name], d = goal - q0;
    if (Math.abs(d) < 1e-6) return;
    const base = evaluate();
    const n = Math.max(1, Math.ceil(Math.abs(d) / STEP));
    let ok = q0;
    for (let k = 1; k <= n; k++) {
      const v = q0 + (d * k) / n;
      setAngle(j, v);
      const s = evaluate();
      if (!allowed(s, base)) {
        let lo = ok, hi = v;                         // the contact lies in this step: bisect
        for (let it = 0; it < 7; it++) {
          const mid = (lo + hi) / 2;
          setAngle(j, mid);
          if (allowed(evaluate(), base)) lo = mid; else hi = mid;
        }
        setAngle(j, hi);
        flash(evaluate(), base);
        ok = lo;
        break;
      }
      ok = v;
    }
    setAngle(j, ok);
    q[name] = ok;
  }

  let gridVis = 0;                                   // posing: joint dots and the floor grid
  // a dot at every joint
  const dotMat = new THREE.PointsMaterial({ color: ACCENT, size: 6, sizeAttenuation: false, transparent: true,
                                           opacity: 0, depthTest: false, depthWrite: false });
  const dotOn = dotMat.clone();
  dotOn.size = 10;
  const dots = {};
  for (const [name, j] of Object.entries(joints)) {
    const geo = new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute([0, 0, 0], 3));
    const p = new THREE.Points(geo, dotMat);
    p.renderOrder = 2;
    j.frame.add(p);
    dots[name] = p;
  }

  // picking: the ray against the (slightly enlarged) bounding boxes of the moving parts
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  const pickable = [];
  for (const l of legs) for (const [p, jn] of [["hip", "HAA"], ["thigh", "HFE"], ["shank", "KFE"]]) {
    const info = model.links[`${l}_${p}`];
    const c = new THREE.Vector3().fromArray(info.center), h = new THREE.Vector3().fromArray(info.half).multiplyScalar(1.15);
    pickable.push({ g: links[`${l}_${p}`], joint: `${l}_${jn}`, box: new THREE.Box3(c.clone().sub(h), c.clone().add(h)) });
  }
  const inv = new THREE.Matrix4(), lray = new THREE.Ray(), hitP = new THREE.Vector3();
  const setRay = (x, y) => {
    const r = canvas.getBoundingClientRect();
    ndc.set(((x - r.left) / r.width) * 2 - 1, -((y - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
  };
  function pick(x, y) {
    if (window.scrollY > window.innerHeight * 0.4) return null;
    setRay(x, y);
    let best = null;
    for (const p of pickable) {
      inv.copy(p.g.matrixWorld).invert();
      lray.copy(ray.ray).applyMatrix4(inv);
      if (!lray.intersectBox(p.box, hitP)) continue;
      const local = hitP.clone();
      const d = hitP.applyMatrix4(p.g.matrixWorld).distanceTo(ray.ray.origin);
      if (!best || d < best.d) best = { ...p, d, local };
    }
    return best;
  }

  let drag = null, hover = null;
  const O = new THREE.Vector3(), A = new THREE.Vector3(), P = new THREE.Vector3(), X = new THREE.Vector3();
  const plane = new THREE.Plane(), wq = new THREE.Quaternion();
  function claim(e) {                                // pointerdown from the camera controls
    if (!isActive()) return false;
    const p = pick(e.clientX, e.clientY);
    if (!p) return false;
    engage();
    drag = { id: e.pointerId, joint: p.joint, g: p.g, local: p.local, x: e.clientX, y: e.clientY, goal: q[p.joint] };
    canvas.setPointerCapture(e.pointerId);
    canvas.classList.add("dragging");
    return true;
  }
  canvas.addEventListener("pointermove", (e) => {
    if (!drag) {
      if (e.pointerType !== "mouse" || e.buttons || !isActive()) return;
      const p = pick(e.clientX, e.clientY);
      hover = p ? p.joint : null;
      canvas.classList.toggle("on-leg", !!p);
      if (p) init();
      return;
    }
    if (e.pointerId !== drag.id) return;
    const j = joints[drag.joint];
    j.frame.getWorldPosition(O);
    A.copy(j.axis).applyQuaternion(j.frame.getWorldQuaternion(wq));
    P.copy(drag.local).applyMatrix4(drag.g.matrixWorld);
    setRay(e.clientX, e.clientY);
    if (Math.abs(ray.ray.direction.dot(A)) > 0.3) {
      // the grabbed point follows the pointer in its plane of rotation
      plane.setFromNormalAndCoplanarPoint(A, P);
      if (ray.ray.intersectPlane(plane, X)) {
        const r0 = P.sub(O), r1 = X.sub(O);
        const dth = Math.atan2(A.dot(tv.crossVectors(r0, r1)), r0.dot(r1));
        drag.goal = q[drag.joint] + dth;
        move(drag.joint, drag.goal);
      }
    } else {
      // the axis lies nearly in the screen: pointer motion along the point's projected path
      const t = tv.crossVectors(A, tv2.subVectors(P, O)).multiplyScalar(0.01).add(P);
      const r = canvas.getBoundingClientRect();
      const sp = P.clone().project(camera), st = t.project(camera);
      const sx = ((st.x - sp.x) / 2) * r.width / 0.01, sy = (-(st.y - sp.y) / 2) * r.height / 0.01;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag.goal += (dx * sx + dy * sy) / Math.max(sx * sx + sy * sy, 900);
      move(drag.joint, drag.goal);
    }
    drag.x = e.clientX;
    drag.y = e.clientY;
  });
  const release = (e) => {
    if (!drag || e.pointerId !== drag.id) return;
    drag = null;
    canvas.classList.remove("dragging");
  };
  canvas.addEventListener("pointerup", release);
  canvas.addEventListener("pointercancel", release);
  canvas.addEventListener("pointerleave", () => { hover = null; canvas.classList.remove("on-leg"); });
  // touch: a finger on a leg must not scroll the page (the canvas allows vertical panning)
  canvas.addEventListener("touchstart", (e) => {
    if (!isActive() || e.touches.length !== 1) return;
    if (pick(e.touches[0].clientX, e.touches[0].clientY)) e.preventDefault();
  }, { passive: false });

  // back to the stand, eased
  let anim = null;
  const toStand = (release = false) => {             // release: hand the legs back to the gait
    if (!ready) return;
    anim = { from: { ...q }, t: 0, dur: 0.7, release };
  };

  // sliders
  const panel = document.getElementById("joints");
  const grid2 = panel.querySelector(".joints-grid");
  const inputs = {};
  for (const l of ["LF", "RF", "LH", "RH"].filter((x) => legs.includes(x))) {
    const fs = document.createElement("fieldset");
    const lg = document.createElement("legend");
    lg.textContent = LEGS[l];
    fs.append(lg);
    for (const part of Object.keys(PARTS)) {
      const name = `${l}_${part}`, j = joints[name];
      if (!j) continue;
      const row = document.createElement("label");
      const span = document.createElement("span");
      span.textContent = PARTS[part];
      const input = document.createElement("input");
      input.type = "range";
      input.step = "0.5";
      const lim = j.limit || [-Math.PI, Math.PI];
      input.min = String(Math.round(THREE.MathUtils.radToDeg(lim[0])));
      input.max = String(Math.round(THREE.MathUtils.radToDeg(lim[1])));
      input.setAttribute("aria-label", `${LEGS[l]} ${PARTS[part]}`);
      const out = document.createElement("output");
      input.addEventListener("input", () => {
        engage();
        anim = null;
        move(name, THREE.MathUtils.degToRad(Number(input.value)));
        input.value = String(THREE.MathUtils.radToDeg(q[name]));   // stops at a contact
      });
      row.append(span, input, out);
      fs.append(row);
      inputs[name] = { input, out, shown: NaN };
    }
    grid2.append(fs);
  }
  const open = (on) => {
    if (on) init();
    panel.hidden = !on;
    document.body.classList.toggle("joints-open", on);
  };
  document.getElementById("joints-open").addEventListener("click", () => open(true));
  document.getElementById("joints-close").addEventListener("click", () => open(false));
  for (const b of document.querySelectorAll(".pose-stand")) b.addEventListener("click", () => toStand());
  window.addEventListener("keydown", (e) => { if (e.key === "Escape" && !panel.hidden) open(false); });
  window.addEventListener("scroll", () => { if (!panel.hidden && window.scrollY > window.innerHeight * 0.4) open(false); }, { passive: true });

  const tint = new THREE.Color();
  return {
    claim,
    engaged: () => engaged,
    levels: () => (init(), levels),                  // floor heights: below the reach, at the soles
    wantsFloor: () => !!(drag || hover || !panel.hidden || anim),
    prepareWalk() {                                  // s until the robot stands in the gait's stand
      open(false);
      hover = null;
      drag = null;
      canvas.classList.remove("on-leg", "dragging");
      init();
      if (!engaged) return 0;
      toStand(true);
      return anim.dur;
    },
    step(dt) {
      if (anim) {
        anim.t += dt;
        const w = ease(anim.t / anim.dur);
        for (const [name, j] of Object.entries(joints)) {
          q[name] = lerp(anim.from[name], stand[name], w);
          setAngle(j, q[name]);
        }
        if (anim.t >= anim.dur) {
          if (anim.release) { engaged = false; document.body.classList.remove("posed"); }
          anim = null;
        }
      }
      const active = drag ? drag.joint : hover;
      const sel = new Set(active ? subtree(joints[active]) : []);
      const k = 1 - Math.exp(-dt * 14), kh = Math.exp(-dt * 3);
      for (const [name, g] of Object.entries(glow)) {
        g.sel += ((sel.has(name) ? (drag ? 1 : 0.6) : 0) - g.sel) * k;
        g.hit *= kh;
        if (g.sel < 0.002 && g.hit < 0.002 && !g.dirty) continue;
        g.dirty = g.sel >= 0.002 || g.hit >= 0.002;
        tint.copy(WHITE).lerp(ACCENT, g.sel * 0.85).lerp(HIT, g.hit);
        const f = 1 + 1.2 * g.sel + 1.5 * g.hit;
        for (const { mat, base } of links[name].userData.mats) {
          mat.uniforms.uColor.value.copy(tint);
          mat.uniforms.uOpacity.value = base * f;
        }
      }
      // joint dots while posing (the floor grid follows wantsFloor())
      const showing = drag || hover || !panel.hidden || anim;
      gridVis += ((showing ? 1 : 0) - gridVis) * (1 - Math.exp(-dt * 5));
      dotMat.opacity = 0.8 * gridVis;
      dotOn.opacity = Math.max(0.9, dotMat.opacity);
      for (const [name, d] of Object.entries(dots)) d.material = name === active ? dotOn : dotMat;
      if (!panel.hidden) {
        for (const [name, s] of Object.entries(inputs)) {
          const deg = THREE.MathUtils.radToDeg(ready ? q[name] : angleOf(joints[name]));
          if (Math.abs(deg - s.shown) < 0.05) continue;
          s.shown = deg;
          s.input.value = String(deg);
          s.out.textContent = `${Math.round(deg)}°`;
        }
      }
    },
  };
}

// ------------------------------------------------------------------------------------- floor
// A grid on the floor that fades out towards its rim (z-up, in the world group). For the walk it
// stays under the robot and slides / turns the other way (a treadmill); while posing it lies
// below the reach of the legs.
function makeFloor() {
  const R = 1.1, CELL = 0.06, N = Math.ceil(R / CELL) + 1, L = N * CELL;
  const v = [];
  for (let k = -N; k <= N; k++) v.push(-L, k * CELL, 0, L, k * CELL, 0, k * CELL, -L, 0, k * CELL, L, 0);
  const geo = new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(v, 3));
  const mat = new THREE.ShaderMaterial({
    uniforms: { uShift: { value: new THREE.Vector2() }, uCell: { value: CELL }, uR: { value: R },
                uOpacity: { value: 0 }, ...themeU },
    vertexShader: `
      uniform vec2 uShift; uniform float uCell; varying vec2 vP;
      void main() {
        vP = position.xy + mod(uShift, uCell);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(vP, 0.0, 1.0);
      }`,
    fragmentShader: `${INK_GLSL}
      uniform float uR; uniform float uOpacity; varying vec2 vP;
      void main() { gl_FragColor = themed(vec3(1.0), uOpacity * (1.0 - smoothstep(0.3 * uR, uR, length(vP)))); }`,
    ...LINE_BLEND,
  });
  const lines = new THREE.LineSegments(geo, mat);
  lines.frustumCulled = false;
  lines.visible = false;
  world.add(lines);
  return {
    lines,
    shift(x, y) { mat.uniforms.uShift.value.set(x, y); },
    opacity(o) { mat.uniforms.uOpacity.value = o; lines.visible = o > 0.002; },
  };
}

// The canvas is as tall as the largest viewport (100lvh): the phone's address bar showing or
// hiding does not change its size, so the robot never stretches while the drawing buffer catches up
function resize() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}

// ------------------------------------------------------------------------------------- intro
const PAUSE = 0.5;        // s of black before the robot appears at the left edge
const RISE = 0.9;         // walk mode: s for the floor to come up to the feet
const CLIP_SETTLE = 1.0;  // s the extra recordings take to settle into the stand
// walk mode: the robot stands on the floor and plays one recording per button (the forward one
// is gait.json, the others record_motion.py --script with vy / wz; a button only shows when its
// file loads). turn: the robot itself turns and keeps its new heading, the others walk on the
// spot over the sliding floor
const CLIPS = {
  back: { url: "assets/gait_back.json" },
  side: { url: "assets/gait_side.json" },
  turn: { url: "assets/gait_turn.json", spin: true },
};
const PULL_LEAD = 0.45;   // s the camera starts before the detected stop: the last small steps
                          // still count as walking there, to the eye the robot stands already
const PULL = 2.2;         // s camera move to the hero shot, starting when the walk stops;
                          // the robot settles into its stand over the same time

async function main() {
  resize();
  window.addEventListener("resize", resize);
  new ResizeObserver(resize).observe(canvas);
  let assets;
  try {
    assets = await loadAssets();
  } catch (e) {
    console.error("mcdog: assets failed to load", e);
    document.body.classList.remove("intro");
    return;
  }
  const { joints, links } = buildRobot(assets.model, assets.edges);
  const player = makePlayer(assets.gait, joints, PULL);
  // aim at the middle of the whole robot (legs included) in its final standing pose
  player.set(player.duration);
  scene.updateMatrixWorld(true);
  new THREE.Box3().setFromObject(body).getCenter(target);
  const end = player.rootAt(player.duration);      // the walk button keeps the robot here
  const floor = makeFloor();
  floor.lines.position.set(end.x, end.y, 0);
  let floorVis = 0, floorZ = null;
  let walkMode = false, walkReady = 0;              // walk mode on; intro time when its buttons work
  let walk = null;                                   // the recording playing: { P, spin, r0, a, b, t }
  // the floor in the display: rotation + shift (grid coords), carried over from one recording to
  // the next so it never jumps while it stays visible
  const floorState = { rot: 0, sx: 0, sy: 0 };
  let heading = 0;                                   // rad the robot was turned by the turn button
  // show the current pose turned by phi about the smoothed root r, with r on the end point
  const placeAt = (phi, r) => {
    const c = Math.cos(phi), sn = Math.sin(phi);
    body.quaternion.premultiply(tmpQ.setFromAxisAngle(zAxis, phi));
    const dx = body.position.x - r.x, dy = body.position.y - r.y;
    body.position.x = end.x + c * dx - sn * dy;
    body.position.y = end.y + sn * dx + c * dy;
  };
  const players = { forward: { P: makePlayer(assets.gait, joints, CLIP_SETTLE, player.ref), spin: false } };
  for (const [name, clip] of Object.entries(CLIPS)) {
    fetch(clip.url)
      .then((r) => (r.ok ? r.json() : null))
      .then((g) => {
        if (!g) return;
        players[name] = { P: makePlayer(g, joints, CLIP_SETTLE, player.ref), spin: !!clip.spin };
        const b = document.querySelector(`[data-walk="${name}"]`);
        if (b) b.hidden = false;
      })
      .catch(() => {});
  }
  // begin the walk just outside the left edge of the walk shot (robot ~0.3 m long)
  const sh0 = shots();
  const halfW = sh0.walk.dist * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * camera.aspect;
  const skipTo = player.timeAtX(-(halfW + 0.22));
  const walkEnd = PAUSE + player.walkEnd - skipTo;
  const pullStart = walkEnd - PULL_LEAD;            // settle and camera pull together
  const introEnd = walkEnd + PULL;                   // the settle ends here, the camera a bit earlier
  let t0 = performance.now() / 1000;
  let skipped = reduceMotion;
  let swayT0 = null;                                 // intro time when the idle sway began
  let sway = 0;                                      // last idle sway offset (rad)
  let tPrev = 0;
  const controls = setupControls(() => skipped, (e) => pose.claim(e));
  const pose = setupPose(joints, links, assets.model, controls, () => skipped && !walkMode);
  const walkBtns = [...document.querySelectorAll(".walk-actions .pill")];
  const busy = (on) => {                             // grey the walk buttons while something runs
    document.body.classList.toggle("walking", on);
    for (const x of walkBtns) x.disabled = on;
  };
  let tNow = 0;
  document.getElementById("walk-open").addEventListener("click", () => {
    if (!skipped || walkMode) return;
    walkMode = true;
    walkReady = tNow + pose.prepareWalk() + RISE;    // back to the stand, then the floor comes up
    document.body.classList.add("walk-mode");
    busy(true);
  });
  const closeWalk = () => {
    if (!walkMode || walk) return;
    walkMode = false;
    document.body.classList.remove("walk-mode");
    busy(false);
  };
  document.getElementById("walk-close").addEventListener("click", closeWalk);
  window.addEventListener("keydown", (e) => { if (e.key === "Escape" && walkMode && tNow >= walkReady) closeWalk(); });
  for (const b of document.querySelectorAll("[data-walk]")) b.addEventListener("click", () => {
    const clip = players[b.dataset.walk];
    if (!walkMode || walk || tNow < walkReady || !clip) return;
    const P = clip.P, r0 = P.rootAt(0);
    // line the recording's floor up with the floor as it lies now (see the frame loop)
    const phi0 = heading + end.yaw - r0.yaw, a = floorState.rot - phi0;
    const ca = Math.cos(a), sa = Math.sin(a);
    const b0 = { x: r0.x + ca * floorState.sx - sa * floorState.sy, y: r0.y + sa * floorState.sx + ca * floorState.sy };
    walk = { P, spin: clip.spin, r0, a, b: b0, t: 0 };
    busy(true);
  });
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
    const dt = Math.min(0.1, t - tPrev);
    tPrev = t;
    let floorGoal = pose.wantsFloor() ? 0.07 : 0, zGoal = null;
    tNow = t;
    if (walkMode) {
      floorGoal = 0.1;
      zGoal = "sole";
      if (!walk && t >= walkReady && document.body.classList.contains("walking")) busy(false);
    }
    if (walk) {
      // the recording plays on the spot: the robot's smoothed root stays on the end point, the
      // floor slides (and turns) the other way; turning, the robot turns itself. The floor of the
      // recording is lined up with the current one (rotation a, offset b), shown as rot / shift
      const P = walk.P;
      walk.t += dt;
      const tg = Math.min(walk.t, P.duration);
      P.set(tg);
      const r = P.rootAt(tg), phi = heading + end.yaw - (walk.spin ? walk.r0.yaw : r.yaw);
      placeAt(phi, r);
      const ca = Math.cos(walk.a), sa = Math.sin(walk.a), ux = walk.b.x - r.x, uy = walk.b.y - r.y;
      floorState.rot = phi + walk.a;
      floorState.sx = ca * ux + sa * uy;
      floorState.sy = -sa * ux + ca * uy;
      if (walk.t > P.duration + 0.3) {
        if (walk.spin) heading = (heading + P.rootAt(P.duration).yaw - walk.r0.yaw) % (2 * Math.PI);
        walk = null;
        busy(false);
      }
    } else if (!pose.engaged()) {                    // posed: the user's legs
      player.set(Math.min(tw, player.duration));
      if (heading) placeAt(heading, end);
    }
    floor.lines.rotation.z = floorState.rot;
    floor.shift(floorState.sx, floorState.sy);
    pose.step(dt);
    // floor: fades in / out and moves between below the reach of the legs and the soles
    const lv = skipped ? pose.levels() : null;
    if (lv) {
      const zt = zGoal === "sole" ? lv.sole : lv.deep;
      if (floorZ === null) floorZ = lv.deep;
      floorZ += (zt - floorZ) * (1 - Math.exp(-dt * 5));
      floor.lines.position.z = floorZ;
    }
    floorVis += (floorGoal - floorVis) * (1 - Math.exp(-dt * 5));
    floor.opacity(floorVis);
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
    // theme: follow the page (body.light) as fast as its CSS transition
    const lightGoal = document.body.classList.contains("light") ? 1 : 0;
    themeU.uLight.value += (lightGoal - themeU.uLight.value) * (1 - Math.exp(-dt * 7));
    renderer.setClearColor(tmpColor.copy(BLACK).lerp(CREAM, themeU.uLight.value), 1);
    const fade = Math.min(1, window.scrollY / (window.innerHeight * 0.9));
    // dark: a ghost of the robot stays behind the panels; light: it fades out (no lines behind text)
    canvas.style.opacity = String(1 - (0.75 + 0.25 * themeU.uLight.value) * fade);
    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  }
  t0 = performance.now() / 1000;
  requestAnimationFrame(frame);
}

main();
