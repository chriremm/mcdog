// A small simulation view next to a real video: the robot as a line drawing (robot.js) playing a
// recording from Isaac Lab (assets/gait*.json: 50 Hz root pose + joint angles), driven by the
// video's clock. The steady part of the walk is looped seamlessly: the loop end is the frame whose
// joint angles come closest to the loop start, and every pass carries the base on by the distance
// (and turn) of one loop. The camera follows the base, over a floor grid that fades out around it.
import * as THREE from "three";
import { themeU, LINE_BLEND, INK_GLSL, buildRobot } from "./robot.js";

const assets = Promise.all([
  fetch("assets/mcdog_model.json").then((r) => r.json()),
  fetch("assets/mcdog_edges.bin").then((r) => r.arrayBuffer()),
]);
const gaits = new Map();                                // url -> promise of the prepared recording
const zAxis = new THREE.Vector3(0, 0, 1);
const lerp = (a, b, u) => a + (b - a) * u;
const yawOf = (f) => Math.atan2(2 * (f[3] * f[6] + f[4] * f[5]), 1 - 2 * (f[5] * f[5] + f[6] * f[6]));

// planar poses [x, y, yaw]: a ∘ b, and a⁻¹
const compose = (a, b) => [a[0] + Math.cos(a[2]) * b[0] - Math.sin(a[2]) * b[1],
                           a[1] + Math.sin(a[2]) * b[0] + Math.cos(a[2]) * b[1], a[2] + b[2]];
const invert = (a) => [-Math.cos(a[2]) * a[0] - Math.sin(a[2]) * a[1],
                       Math.sin(a[2]) * a[0] - Math.cos(a[2]) * a[1], -a[2]];

function prepare(g) {
  const F = g.frames, n = F.length, dt = g.dt, nj = g.joint_names.length;
  const Y = [yawOf(F[0])];                              // heading, unwrapped
  for (let i = 1; i < n; i++) {
    const d = yawOf(F[i]) - yawOf(F[i - 1]);
    Y.push(Y[i - 1] + d - 2 * Math.PI * Math.round(d / (2 * Math.PI)));
  }
  // the moving part: where the base moves faster than 3 cm/s or turns faster than 0.15 rad/s
  const moving = (i) => Math.hypot(F[i + 1][0] - F[i][0], F[i + 1][1] - F[i][1]) / dt > 0.03
    || Math.abs(Y[i + 1] - Y[i]) / dt > 0.15;
  let s = 0, e = n - 2;
  while (s < e && !moving(s)) s++;
  while (e > s && !moving(e)) e--;
  // the loop: from 35 % into the walk (past the start-up) to the best matching frame >= 1.5 s later
  const a = Math.round(s + 0.35 * (e - s));
  const pose = (i) => [...F[i].slice(7, 7 + nj), F[i][2] * 4];
  const pa = pose(a);
  let b = -1, best = Infinity;
  for (let i = a + Math.round(1.5 / dt); i <= e - Math.round(0.3 / dt); i++) {
    const p = pose(i);
    let d = 0;
    for (let k = 0; k < p.length; k++) d += (p[k] - pa[k]) ** 2;
    const v = pose(i + 1), va = pose(a + 1);            // and moving the same way
    for (let k = 0; k < p.length; k++) d += 0.5 * ((v[k] - p[k]) - (va[k] - pa[k])) ** 2;
    if (d < best * 0.98) { best = d; b = i; }
  }
  if (b < 0) b = e;
  const P = (i) => [F[i][0], F[i][1], Y[i]];
  const step = compose(P(b), invert(P(a)));             // what one loop moves the base by (world)
  // ... expressed so it can be applied after any number of passes: base_k = Dk ∘ base, with
  // Dk = (P(b) P(a)⁻¹)^k; done incrementally below
  return { F, Y, dt, nj, a, b, step, names: g.joint_names, policy: g.policy || "" };
}

function loadGait(url) {
  if (!gaits.has(url)) gaits.set(url, fetch(url).then((r) => r.json()).then(prepare));
  return gaits.get(url);
}

function makeGrid(world) {
  const CELL = 0.1, N = 14, L = N * CELL, v = [];
  for (let k = -N; k <= N; k++) v.push(-L, k * CELL, 0, L, k * CELL, 0, k * CELL, -L, 0, k * CELL, L, 0);
  const geo = new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(v, 3));
  const mat = new THREE.ShaderMaterial({
    uniforms: { uCenter: { value: new THREE.Vector2() }, uR: { value: 0.9 }, ...themeU },
    vertexShader: `
      varying vec2 vP;
      void main() { vP = (modelMatrix * vec4(position, 1.0)).xz; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
    fragmentShader: `${INK_GLSL}
      uniform vec2 uCenter; uniform float uR; varying vec2 vP;
      void main() { gl_FragColor = themed(vec3(1.0), 0.16 * (1.0 - smoothstep(0.25 * uR, uR, length(vP - uCenter)))); }`,
    ...LINE_BLEND,
  });
  const lines = new THREE.LineSegments(geo, mat);
  lines.frustumCulled = false;
  world.add(lines);
  return {
    follow(x, y) {                                       // snap to the cells: the grid stays put on the floor
      lines.position.set(Math.round(x / CELL) * CELL, Math.round(y / CELL) * CELL, 0);
      mat.uniforms.uCenter.value.set(x, -y);             // world (z-up) -> three (x, -z) after the rotation
    },
  };
}

export function createSimView(canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(0x000000, 0);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(30, 2 / 3, 0.01, 20);
  const world = new THREE.Group();
  world.rotation.x = -Math.PI / 2;                       // z-up recordings in three.js' y-up
  scene.add(world);
  const body = new THREE.Group();
  world.add(body);
  const grid = makeGrid(world);
  let joints = null, gait = null, view = { az: 30, el: 38, dist: 1.55 }, cam = null;
  const ready = assets.then(([model, edges]) => { joints = buildRobot(model, edges, body).joints; });

  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(canvas);

  const tmpQ = new THREE.Quaternion(), tmpQ2 = new THREE.Quaternion(), yawQ = new THREE.Quaternion();
  const target = new THREE.Vector3();

  function draw(t) {
    if (!gait || !joints) return;
    const { F, dt, nj, a, b, step, names } = gait;
    const L = (b - a) * dt;
    let k = Math.floor(t / L);
    const s = a + (t - k * L) / dt;
    const i = Math.min(Math.floor(s), b - 1), u = s - i;
    // the offset after k passes: D = step^k (applied in world, left)
    let D = [0, 0, 0];
    for (; k > 0; k--) D = compose(step, D);
    const A = F[i], B = F[i + 1];
    const p = compose(D, [lerp(A[0], B[0], u), lerp(A[1], B[1], u), 0]);
    body.position.set(p[0], p[1], lerp(A[2], B[2], u));
    tmpQ.set(A[4], A[5], A[6], A[3]);
    tmpQ2.set(B[4], B[5], B[6], B[3]);
    body.quaternion.copy(tmpQ).slerp(tmpQ2, u).premultiply(yawQ.setFromAxisAngle(zAxis, D[2]));
    for (let j = 0; j < nj; j++) {
      const jt = joints[names[j]];
      if (jt) jt.group.quaternion.setFromAxisAngle(jt.axis, lerp(A[7 + j], B[7 + j], u));
    }
    // camera: follows the base smoothly (the sway of each step stays visible), fixed direction
    const goal = new THREE.Vector3(p[0], body.position.z * 0.55, -p[1]);   // three coords
    if (!cam || goal.distanceTo(cam) > 0.5) cam = goal.clone();
    cam.lerp(goal, 0.12);
    const az = THREE.MathUtils.degToRad(view.az), el = THREE.MathUtils.degToRad(view.el);
    target.copy(cam);
    camera.position.set(target.x + view.dist * Math.cos(el) * Math.cos(az),
                        target.y + view.dist * Math.sin(el),
                        target.z - view.dist * Math.cos(el) * Math.sin(az));
    camera.lookAt(target);
    grid.follow(cam.x, -cam.z);
    renderer.render(scene, camera);
  }

  return {
    // url of the recording, camera {az (deg, 0 = in front of the robot, + = to its left), el, dist}
    async show(url, camView) {
      view = { ...view, ...camView };
      cam = null;
      const g = await loadGait(url);
      await ready;
      gait = g;
      resize();
      draw(0);
      return g;
    },
    draw,
    clear() { gait = null; renderer.clear(); },
  };
}
