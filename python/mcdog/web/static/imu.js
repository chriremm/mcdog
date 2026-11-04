// IMU view: the sensor as a box with its x/y/z axes, rotated live by the full orientation
// (roll, pitch, yaw) over a fixed world frame. Drag to orbit. Uses rpyMatrix from preview.js.
"use strict";

class ImuView {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.yaw = -0.8;
    this.pitch = 0.45;
    this.rpy = null;
    let drag = null;
    canvas.addEventListener("pointerdown", (e) => { drag = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener("pointermove", (e) => {
      if (!drag) return;
      this.yaw += (e.clientX - drag[0]) * 0.01;
      this.pitch = Math.max(-1.4, Math.min(1.4, this.pitch + (e.clientY - drag[1]) * 0.01));
      drag = [e.clientX, e.clientY];
      this.draw();
    });
    canvas.addEventListener("pointerup", () => (drag = null));
  }

  project([x, y, z]) {
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const xr = cy * x - sy * y, yr = sy * x + cy * y;
    const u = yr, v = z * cp - xr * sp;
    return [this.canvas.width / 2 - u * this.scale, this.canvas.height / 2 - v * this.scale];
  }

  line(a, b, color, width) {
    const [x1, y1] = this.project(a), [x2, y2] = this.project(b);
    const ctx = this.ctx;
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  }

  label(p, text, color) {
    const [x, y] = this.project(p);
    this.ctx.fillStyle = color;
    this.ctx.fillText(text, x + 4, y - 4);
  }

  draw() {
    const c = this.canvas, ctx = this.ctx, dpr = window.devicePixelRatio || 1;
    const w = c.clientWidth * dpr, h = c.clientHeight * dpr;
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    this.scale = Math.min(w, h) * 3.2;
    ctx.clearRect(0, 0, w, h);
    ctx.font = `${12 * dpr}px system-ui, sans-serif`;
    // world: ground grid and faint axes (x forward, y left, z up)
    for (let k = -2; k <= 2; k++) {
      this.line([k * 0.03, -0.06, -0.05], [k * 0.03, 0.06, -0.05], "#2c333d", dpr);
      this.line([-0.06, k * 0.03, -0.05], [0.06, k * 0.03, -0.05], "#2c333d", dpr);
    }
    const W = { x: "#5a2a2a", y: "#2a4a2a", z: "#2a3a5a" };
    this.line([0, 0, 0], [0.09, 0, 0], W.x, dpr);
    this.line([0, 0, 0], [0, 0.09, 0], W.y, dpr);
    this.line([0, 0, 0], [0, 0, 0.09], W.z, dpr);
    if (!this.rpy) {
      ctx.fillStyle = "#8a96a6";
      ctx.fillText("no IMU data", 10 * dpr, 20 * dpr);
      return;
    }
    const R = rpyMatrix(this.rpy);
    const T = (p) => R.map((row) => row[0] * p[0] + row[1] * p[1] + row[2] * p[2]);
    // the sensor board as a flat box
    const s = [0.05, 0.035, 0.008], corners = [];
    for (const dx of [-1, 1]) for (const dy of [-1, 1]) for (const dz of [-1, 1])
      corners.push(T([dx * s[0] / 2, dy * s[1] / 2, dz * s[2] / 2]));
    const edges = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
    for (const [a, b] of edges) this.line(corners[a], corners[b], "#c8d0da", 2 * dpr);
    // body axes: x red (forward), y green (left), z blue (up)
    const axes = [[[0.075, 0, 0], "#ff6b6b", "x"], [[0, 0.075, 0], "#4fc3a1", "y"], [[0, 0, 0.075], "#6aa9ff", "z"]];
    for (const [v, color, name] of axes) {
      const e = T(v);
      this.line([0, 0, 0], e, color, 3 * dpr);
      this.label(e, name, color);
    }
  }

  show(rpy) {
    this.rpy = rpy;
    this.draw();
  }
}

window.ImuView = ImuView;
