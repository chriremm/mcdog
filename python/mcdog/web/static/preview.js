// Fallback 3D stick figure (no WebGL, or no robot assets; normally robot3d.js draws the robot): forward kinematics from /api/model, drawn on a canvas.
// Drag to orbit. No dependencies.
"use strict";

const LEG_COLORS = { LF: "#f2f2f2", LH: "#f2f2f2", RF: "#b8b8b8", RH: "#b8b8b8" };   // the app's white; the 3D view is robot3d.js

function rpyMatrix([r, p, y]) {
  const [cr, sr, cp, sp, cy, sy] = [Math.cos(r), Math.sin(r), Math.cos(p), Math.sin(p), Math.cos(y), Math.sin(y)];
  return [
    [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
    [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
    [-sp, cp * sr, cp * cr],
  ];
}

function axisAngle(a, q) {
  const n = Math.hypot(...a) || 1;
  const [x, y, z] = a.map((v) => v / n);
  const c = Math.cos(q), s = Math.sin(q), t = 1 - c;
  return [
    [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
    [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
    [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
  ];
}

const mul = (A, B) => A.map((row) => [0, 1, 2].map((j) => row[0] * B[0][j] + row[1] * B[1][j] + row[2] * B[2][j]));
const apply = (R, v) => R.map((row) => row[0] * v[0] + row[1] * v[1] + row[2] * v[2]);
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];

class Preview {
  constructor(canvas, model) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.model = model;
    this.yaw = -0.9;
    this.pitch = 0.35;
    this.poses = [];            // [{pose_deg, color, alpha, base_rpy}]
    this.R = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];   // base orientation of the layer being drawn
    let drag = null;
    canvas.addEventListener("pointerdown", (e) => { drag = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener("pointermove", (e) => {
      if (!drag) return;
      this.yaw += (e.clientX - drag[0]) * 0.01;
      this.pitch = Math.max(-0.2, Math.min(1.4, this.pitch + (e.clientY - drag[1]) * 0.01));
      drag = [e.clientX, e.clientY];
      this.draw();
    });
    canvas.addEventListener("pointerup", () => (drag = null));
  }

  // joint positions of every leg (base frame) for a pose in degrees
  legPoints(poseDeg) {
    const out = {};
    for (const [leg, chain] of Object.entries(this.model.legs)) {
      let R = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
      let p = [0, 0, 0];
      const pts = [];
      for (const j of chain) {
        p = add(p, apply(R, j.xyz));
        R = mul(R, rpyMatrix(j.rpy));
        pts.push(p);
        if (j.type === "revolute") R = mul(R, axisAngle(j.axis, ((poseDeg[j.joint] ?? 0) * Math.PI) / 180));
      }
      out[leg] = pts;
    }
    return out;
  }

  project(p) {
    const [x, y, z] = apply(this.R, p);
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const xr = cy * x - sy * y, yr = sy * x + cy * y;          // yaw about z
    const u = yr, v = z * cp - xr * sp;                        // pitch, then screen (u right, v up)
    const s = this.scale;
    return [this.canvas.width / 2 - u * s, this.canvas.height * 0.42 - v * s];
  }

  draw() {
    const c = this.canvas, ctx = this.ctx;
    const dpr = window.devicePixelRatio || 1;
    const w = c.clientWidth * dpr, h = c.clientHeight * dpr;
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    this.scale = Math.min(w, h) * 2.2;
    ctx.clearRect(0, 0, w, h);
    if (!this.model) return;
    const I = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    // base tilt from the IMU (roll, pitch; yaw left out so the view does not spin)
    const tilt = (layer) => (layer && layer.base_rpy ? rpyMatrix([layer.base_rpy[0], layer.base_rpy[1], 0]) : I);
    // ground grid at the lowest foot of the first pose
    const first = this.poses[0] ? this.legPoints(this.poses[0].pose_deg) : null;
    const R0 = tilt(this.poses[0]);
    const gz = first ? Math.min(...Object.values(first).map((pts) => apply(R0, pts[pts.length - 1])[2])) - 0.01 : -0.17;
    this.R = I;
    ctx.strokeStyle = "#1c1c1c";
    ctx.lineWidth = dpr;
    for (let k = -3; k <= 3; k++) {
      this.line([k * 0.05, -0.15, gz], [k * 0.05, 0.15, gz]);
      this.line([-0.15, k * 0.05, gz], [0.15, k * 0.05, gz]);
    }
    for (const layer of this.poses) {
      const { pose_deg, color, alpha } = layer;
      this.R = tilt(layer);
      ctx.globalAlpha = alpha ?? 1;
      this.body(color);
      const legs = this.legPoints(pose_deg);
      for (const [leg, pts] of Object.entries(legs)) {
        ctx.strokeStyle = color || LEG_COLORS[leg];
        ctx.lineWidth = 4 * dpr;
        ctx.lineCap = "round";
        ctx.beginPath();
        pts.forEach((p, i) => { const [x, y] = this.project(p); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
        ctx.stroke();
        const [fx, fy] = this.project(pts[pts.length - 1]);
        ctx.fillStyle = ctx.strokeStyle;
        ctx.beginPath();
        ctx.arc(fx, fy, 4 * dpr, 0, 2 * Math.PI);
        ctx.fill();
      }
    }
    ctx.globalAlpha = 1;
    this.R = I;
  }

  line(a, b) {
    const [x1, y1] = this.project(a), [x2, y2] = this.project(b);
    this.ctx.beginPath();
    this.ctx.moveTo(x1, y1);
    this.ctx.lineTo(x2, y2);
    this.ctx.stroke();
  }

  body(color) {
    const { center: c, size: s } = this.model.body;
    const corners = [];
    for (const dx of [-1, 1]) for (const dy of [-1, 1]) for (const dz of [-1, 1])
      corners.push([c[0] + dx * s[0] / 2, c[1] + dy * s[1] / 2, c[2] + dz * s[2] / 2]);
    this.ctx.strokeStyle = color || "#8a8a8a";
    this.ctx.lineWidth = 2 * (window.devicePixelRatio || 1);
    const edges = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
    for (const [a, b] of edges) this.line(corners[a], corners[b]);
    // nose: a short line forward so the heading is visible
    this.line([c[0] + s[0] / 2, c[1], c[2]], [c[0] + s[0] / 2 + 0.03, c[1], c[2]]);
  }

  show(poses) {
    this.poses = poses;
    this.draw();
  }
}

window.Preview = Preview;
