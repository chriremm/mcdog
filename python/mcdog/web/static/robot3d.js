// The robot in 3D: the real CAD parts as a white, solid model on black (static/robot/, made by
// tools/app_mesh.py), posed with the joint angles, the body tilted by the IMU, standing on a faint
// grid that slides under it while it walks. preview.js (the stick figure) stays as the fallback.
//
//   const v = new RobotView(canvas, { framing: "drive" | "pose" | "thumb" });
//   v.show([{ pose_deg, base_rpy }, { pose_deg, ghost: true }]);   // same layers as Preview.show
//   v.tint("stop" | "go" | null);                                  // E-STOP red, goal running green
//   v.ground({ x, y, yaw, vx, vy, wz });                           // odometry: the floor slides
//   v.image(layers, w, h)                                          // a still picture (data URL)
//
// Drag to turn the view, pinch / wheel to zoom, double tap to reset. Draws only when something
// changed (status 5 Hz, IMU 20 Hz, a drag, the floor sliding), not every frame.
import * as THREE from "three";

let assets = null;
function loadAssets() {
  const get = (f, kind) => fetch(`/static/robot/${f}`).then((r) => { if (!r.ok) throw new Error(`${f}: ${r.status}`); return r[kind](); });
  assets = assets || get("mcdog_mesh.json", "json").then((model) => get(model.data, "arrayBuffer").then((data) => ({ model, data })));
  return assets;
}

const D2R = Math.PI / 180;
const LEGS = ["LF", "RF", "LH", "RH"];
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const tv = new THREE.Vector3();
const differs = (a = {}, b = {}) => Math.max(0, ...Object.keys({ ...a, ...b }).map((k) => Math.abs((a[k] ?? 0) - (b[k] ?? 0))));

// camera: azimuth / elevation (rad), distance (m), where the robot sits on screen (oy > 0: higher)
const FRAMES = {
  drive: { az: 0.62, el: 0.26, dist: 1.75, oy: 0.12, ox: 0 },
  pose: { az: 0.75, el: 0.32, dist: 1.22, oy: -0.02, ox: 0 },
  thumb: { az: 1.05, el: 0.24, dist: 0.8, oy: -0.17, ox: 0 },
};
const COLORS = { base: 0xf4f4f2, stop: 0xff6a60, go: 0xd9ffe6 };

// one geometry per link, shared by every view and robot (built once from the int16 / int8 data)
let geometries = null;
function linkGeometries({ model, data }) {
  if (geometries) return geometries;
  geometries = {};
  for (const [name, info] of Object.entries(model.links)) {
    if (!info) continue;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Int16BufferAttribute(new Int16Array(data, info.pos, info.vertices * 3), 3, true));
    geo.setAttribute("normal", new THREE.Int8BufferAttribute(new Int8Array(data, info.nrm, info.vertices * 3), 3, true));
    const Idx = info.wide ? Uint32Array : Uint16Array;
    geo.setIndex(new THREE.BufferAttribute(new Idx(data, info.idx, info.triangles * 3), 1));
    geometries[name] = geo;
  }
  return geometries;
}

class RobotView {
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    this.frame = { ...FRAMES[opts.framing || "drive"], ...(opts.frame || {}) };
    this.view = { az: 0, el: 0, zoom: 1 };
    this.layers = [];
    this.ready = false;
    this.dirty = true;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false, powerPreference: "low-power",
                                              preserveDrawingBuffer: opts.framing === "thumb" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(opts.background ?? 0x000000, 1);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(26, 1, 0.02, 20);
    this.world = new THREE.Group();
    this.world.rotation.x = -Math.PI / 2;      // URDF is z-up, three.js y-up
    this.scene.add(this.world);
    this.lights();
    this.floor = this.makeFloor();
    this.floor.visible = opts.floor !== false;
    this.shadow.visible = opts.floor !== false;
    this.controls();
    new ResizeObserver(() => { this.dirty = true; this.kick(); }).observe(canvas);
    this.loaded = loadAssets().then((a) => {
      this.model = a.model;
      const geos = linkGeometries(a);
      // both sides: the decimated CAD has small holes, the inside must not show black
      this.material = new THREE.MeshStandardMaterial({ color: COLORS.base, roughness: 0.48, metalness: 0.0, side: THREE.DoubleSide });
      // the robot now (pose editor): green glass, pushed back so it only shows where it differs
      this.ghostMaterial = new THREE.MeshStandardMaterial({ color: 0x4ccf7e, roughness: 0.6, transparent: true, opacity: 0.35,
                                                            depthWrite: false, polygonOffset: true,
                                                            polygonOffsetFactor: 6, polygonOffsetUnits: 6 });
      this.main = this.robot(a.model, geos, this.material, true);
      this.ghost = this.robot(a.model, geos, this.ghostMaterial, false);
      this.ghost.body.visible = false;
      this.ready = true;
      this.dirty = true;
      this.kick();
    });
  }

  // studio light on black: a key from the front left (casts the shadow), a cool fill, a rim from behind
  lights() {
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x1a1a1a, 1.1));
    const key = new THREE.DirectionalLight(0xffffff, 2.4);
    key.position.set(0.6, 1.4, 0.9);
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    Object.assign(key.shadow.camera, { left: -0.4, right: 0.4, top: 0.4, bottom: -0.4, near: 0.1, far: 4 });
    key.shadow.radius = 6;
    key.shadow.bias = -0.0005;
    this.scene.add(key);
    const fill = new THREE.DirectionalLight(0xdfe8ff, 0.7);
    fill.position.set(-1.0, 0.5, 0.4);
    this.scene.add(fill);
    const rim = new THREE.DirectionalLight(0xffffff, 1.6);
    rim.position.set(-0.4, 0.8, -1.4);
    this.scene.add(rim);
  }

  robot(model, geos, material, shadows) {
    const body = new THREE.Group();
    this.world.add(body);
    const links = {}, joints = {};
    for (const name of Object.keys(model.links)) {
      const g = new THREE.Group();
      const geo = geos[name], info = model.links[name];
      if (geo) {
        const m = new THREE.Mesh(geo, material);
        m.position.fromArray(info.center);         // dequantize on the GPU: bbox centre and half size
        m.scale.fromArray(info.half);
        m.castShadow = shadows;
        m.frustumCulled = false;
        g.add(m);
      }
      links[name] = g;
    }
    for (const j of model.joints) {
      const frame = new THREE.Group();            // fixed joint origin in the parent link
      frame.position.fromArray(j.xyz);
      frame.quaternion.setFromEuler(new THREE.Euler(j.rpy[0], j.rpy[1], j.rpy[2], "ZYX"));
      const motion = new THREE.Group();           // turns about the joint axis
      frame.add(motion);
      motion.add(links[j.child]);
      links[j.parent].add(frame);
      if (j.type === "revolute" || j.type === "continuous")
        joints[j.name] = { group: motion, axis: new THREE.Vector3().fromArray(j.axis).normalize() };
    }
    body.add(links[model.root]);
    return { body, joints, links };
  }

  // E-STOP: the robot turns red; a goal running: a green hint; null: white
  tint(kind) {
    if (this.tintKind === kind) return;
    this.tintKind = kind;
    if (!this.ready) return this.loaded.then(() => { const k = kind; this.tintKind = undefined; this.tint(k); });
    this.material.color.setHex(COLORS[kind] || COLORS.base);
    this.material.emissive.setHex(kind === "stop" ? 0x3a0000 : kind === "go" ? 0x06240f : 0x000000);
    this.dirty = true;
    this.kick();
  }

  pose(r, poseDeg, rpy) {
    for (const [name, j] of Object.entries(r.joints)) {
      const v = poseDeg && typeof poseDeg[name] === "number" ? poseDeg[name] : 0;
      j.group.quaternion.setFromAxisAngle(j.axis, v * D2R);
    }
    r.body.rotation.set(rpy ? rpy[0] : 0, rpy ? rpy[1] : 0, 0, "ZYX");   // yaw left out: no spinning
    r.body.position.set(0, 0, 0);
    r.body.updateMatrixWorld(true);
    // stand it on the floor: the lowest sole (foot link minus the foot's radius) at z = 0
    let low = Infinity;
    for (const l of LEGS) {
      const sh = this.model.links[`${l}_shank`], foot = r.links[`${l}_foot`];
      if (!foot || !sh) continue;
      const rad = Math.max(0, foot.parent.parent.position.z - (sh.center[2] - sh.half[2]));
      this.world.worldToLocal(foot.getWorldPosition(tv));
      low = Math.min(low, tv.z - rad);
    }
    if (Number.isFinite(low)) r.body.position.z = -low;
  }

  show(layers) {
    this.layers = layers || [];
    this.dirty = true;
    this.kick();
  }

  draw() { this.dirty = true; this.kick(); }

  kick() {
    if (this.raf) return;
    this.raf = requestAnimationFrame(() => { this.raf = null; this.render(); });
  }

  render() {
    const c = this.canvas, w = c.clientWidth, h = c.clientHeight;
    if (!w || !h) return;
    const size = this.renderer.getSize(new THREE.Vector2());
    if (size.x !== w || size.y !== h) {
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h;
    }
    const easing = this.easeView();
    const sliding = this.slideFloor();
    if (!this.dirty && !easing && !sliding) return;
    this.dirty = false;
    if (this.ready) {
      const main = this.layers.find((l) => !l.ghost && l.alpha === undefined) || this.layers[0];
      let ghost = this.layers.find((l) => l !== main && (l.ghost || l.alpha !== undefined));
      if (ghost && main && differs(ghost.pose_deg, main.pose_deg) < 1.5) ghost = null;   // same pose: one robot
      this.pose(this.main, main && main.pose_deg, main && main.base_rpy);
      this.ghost.body.visible = !!ghost;
      if (ghost) {
        this.pose(this.ghost, ghost.pose_deg, ghost.base_rpy);
        this.ghost.body.position.z = this.main.body.position.z;   // same floor: the difference is the pose
      }
    }
    this.placeCamera();
    this.renderer.render(this.scene, this.camera);
    if (easing || sliding) this.kick();
  }

  placeCamera() {
    const f = this.frame, v = this.view;
    const aspect = this.camera.aspect;
    const fit = aspect < 1 ? 0.8 / aspect : 1;    // portrait: fit the width
    const dist = f.dist * fit / v.zoom;
    const az = f.az + v.az, el = clamp(f.el + v.el, -0.1, 1.45);
    const target = new THREE.Vector3(0, 0.075, 0);
    this.camera.position.set(target.x + dist * Math.sin(az) * Math.cos(el), target.y + dist * Math.sin(el),
                             target.z + dist * Math.cos(az) * Math.cos(el));
    this.camera.lookAt(target);
    this.camera.updateProjectionMatrix();
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    this.camera.setViewOffset(w, h, f.ox * w, f.oy * h, w, h);
  }

  // the floor: a grid fading out towards its rim around the robot, and a soft shadow under it
  makeFloor() {
    const R = 0.55, CELL = 0.05, N = Math.ceil(R / CELL) + 1, L = N * CELL, v = [];
    for (let k = -N; k <= N; k++) v.push(-L, k * CELL, 0, L, k * CELL, 0, k * CELL, -L, 0, k * CELL, L, 0);
    const geo = new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(v, 3));
    // uShift: minus the robot's position; the grid is drawn around the robot, shifted by it modulo a cell
    const mat = new THREE.ShaderMaterial({
      uniforms: { uR: { value: R }, uShift: { value: new THREE.Vector2() }, uCell: { value: CELL } },
      vertexShader: `uniform vec2 uShift; uniform float uCell; varying vec2 vP;
        void main() { vP = position.xy + mod(uShift, uCell); gl_Position = projectionMatrix * modelViewMatrix * vec4(vP, 0.0, 1.0); }`,
      fragmentShader: `uniform float uR; varying vec2 vP;
        void main() { float a = 0.13 * (1.0 - smoothstep(0.15 * uR, uR, length(vP))); gl_FragColor = vec4(vec3(1.0), a); }`,
      transparent: true, depthWrite: false,
    });
    const lines = new THREE.LineSegments(geo, mat);
    lines.frustumCulled = false;
    lines.renderOrder = -1;
    this.world.add(lines);
    const shadow = new THREE.Mesh(new THREE.PlaneGeometry(1.2, 1.2), new THREE.ShadowMaterial({ opacity: 0.55 }));
    shadow.receiveShadow = true;
    shadow.position.z = -0.0005;
    this.world.add(shadow);
    this.shadow = shadow;
    return lines;
  }

  // odometry at 5 Hz, in between carried on with its velocity (at most 0.4 s): the floor moves and
  // turns under the robot the other way, the robot stays in the middle
  ground(o) {
    if (!o) return;
    this.odom = { ...o, t: performance.now() };
    this.kick();
  }

  slideFloor() {
    const o = this.odom;
    if (!o) return false;
    const dt = Math.min(0.4, (performance.now() - o.t) / 1000);
    const moving = Math.abs(o.vx || 0) + Math.abs(o.vy || 0) + Math.abs(o.wz || 0) > 1e-3 && dt < 0.4;
    const yaw = o.yaw + (o.wz || 0) * dt, c = Math.cos(o.yaw), s = Math.sin(o.yaw);
    const x = o.x + ((o.vx || 0) * c - (o.vy || 0) * s) * dt, y = o.y + ((o.vx || 0) * s + (o.vy || 0) * c) * dt;
    this.floor.rotation.z = -yaw;
    this.floor.material.uniforms.uShift.value.set(-x, -y);
    return moving;
  }

  // a still picture of a pose (the emote cards): drawn once, read back as a data URL
  image(layers, w, h) {
    if (!this.ready) return null;
    const c = this.canvas;
    c.style.width = `${w}px`; c.style.height = `${h}px`;
    this.layers = layers;
    this.dirty = true;
    this.render();
    return c.toDataURL("image/png");
  }

  // drag: turn, pinch / wheel: zoom, double tap: back to the default view (eased)
  controls() {
    const c = this.canvas, pts = new Map();
    let pinch = null, lastTap = 0;
    this.goal = { az: 0, el: 0, zoom: 1 };
    c.addEventListener("pointerdown", (e) => {
      c.setPointerCapture(e.pointerId);
      pts.set(e.pointerId, [e.clientX, e.clientY]);
      if (pts.size === 2) { const [a, b] = [...pts.values()]; pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]), z: this.goal.zoom }; }
      const now = performance.now();
      if (pts.size === 1 && now - lastTap < 300) Object.assign(this.goal, { az: 0, el: 0, zoom: 1 });
      lastTap = now;
      this.kick();
    });
    c.addEventListener("pointermove", (e) => {
      const p = pts.get(e.pointerId);
      if (!p) return;
      if (pts.size === 1) {
        this.goal.az -= (e.clientX - p[0]) * 0.008;
        this.goal.el = clamp(this.goal.el + (e.clientY - p[1]) * 0.006, -0.4, 1.1);
      }
      pts.set(e.pointerId, [e.clientX, e.clientY]);
      if (pts.size === 2 && pinch) {
        const [a, b] = [...pts.values()];
        this.goal.zoom = clamp(pinch.z * Math.hypot(a[0] - b[0], a[1] - b[1]) / pinch.d, 0.6, 2.5);
      }
      this.kick();
    });
    const up = (e) => { pts.delete(e.pointerId); if (pts.size < 2) pinch = null; };
    c.addEventListener("pointerup", up);
    c.addEventListener("pointercancel", up);
    c.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.goal.zoom = clamp(this.goal.zoom * Math.exp(-e.deltaY * 0.0015), 0.6, 2.5);
      this.kick();
    }, { passive: false });
  }

  easeView() {
    const v = this.view, g = this.goal;
    let moving = false;
    for (const k of ["az", "el", "zoom"]) {
      const d = g[k] - v[k];
      if (Math.abs(d) > 1e-4) { v[k] += d * 0.3; moving = true; } else v[k] = g[k];
    }
    return moving;
  }
}

// WebGL missing (old phone, disabled) or the model not there: the stick figure of preview.js stays
function webglOk() {
  try { const c = document.createElement("canvas"); return !!(c.getContext("webgl2") || c.getContext("webgl")); } catch (_) { return false; }
}
if (webglOk()) {
  loadAssets().then(() => { window.RobotView = RobotView; }).catch((e) => console.warn("3D robot not available:", e))
    .finally(() => window.dispatchEvent(new Event("robot3d-ready")));
} else window.dispatchEvent(new Event("robot3d-ready"));
