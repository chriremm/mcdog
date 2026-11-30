// IMU in the system page: an attitude indicator. The horizon tilts with the roll and moves with the
// pitch (nose down: the horizon rises), a tick per 10°. Drawn on a canvas, no dependencies.
"use strict";

class ImuView {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.rpy = null;
    this.stale = false;
  }

  draw() {
    const c = this.canvas, g = this.ctx, dpr = window.devicePixelRatio || 1;
    const w = c.clientWidth, h = c.clientHeight;
    if (!w || !h) return;
    if (c.width !== Math.round(w * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    const R = Math.min(w, h) / 2 - 2, cx = w / 2, cy = h / 2;
    g.lineWidth = 1;
    g.strokeStyle = "#333";
    g.beginPath(); g.arc(cx, cy, R, 0, 2 * Math.PI); g.stroke();
    if (!this.rpy) {
      g.fillStyle = "#8a8a8a"; g.font = "12px Helvetica Neue, Helvetica, Arial, sans-serif"; g.textAlign = "center";
      g.fillText("no IMU data", cx, cy + 4);
      return;
    }
    const [roll, pitch] = this.rpy, k = R / (Math.PI / 4);      // 45° pitch = the rim
    g.save();
    g.beginPath(); g.arc(cx, cy, R - 1, 0, 2 * Math.PI); g.clip();
    g.translate(cx, cy);
    g.rotate(-roll);                                             // left side down (roll < 0): horizon turns
    g.translate(0, -pitch * k);                                  // nose down (pitch > 0): horizon rises
    g.fillStyle = "rgba(76, 207, 126, 0.10)";                    // ground
    g.fillRect(-2 * R, 0, 4 * R, 2 * R);
    g.strokeStyle = this.stale ? "#f0b429" : "#4ccf7e";
    g.lineWidth = 1.5;
    g.beginPath(); g.moveTo(-2 * R, 0); g.lineTo(2 * R, 0); g.stroke();
    g.strokeStyle = "rgba(255,255,255,0.22)"; g.lineWidth = 1;
    for (const d of [-30, -20, -10, 10, 20, 30]) {
      const y = -d * (Math.PI / 180) * k, l = d % 20 === 0 ? 18 : 10;
      g.beginPath(); g.moveTo(-l, y); g.lineTo(l, y); g.stroke();
    }
    g.restore();
    // the robot: fixed wings and a dot in the middle
    g.strokeStyle = "#f2f2f2"; g.lineWidth = 2; g.lineCap = "round";
    g.beginPath(); g.moveTo(cx - R * 0.55, cy); g.lineTo(cx - R * 0.18, cy); g.moveTo(cx + R * 0.18, cy); g.lineTo(cx + R * 0.55, cy); g.stroke();
    g.fillStyle = "#f2f2f2"; g.beginPath(); g.arc(cx, cy, 2.5, 0, 2 * Math.PI); g.fill();
  }

  show(rpy, stale = false) {
    this.rpy = rpy;
    this.stale = stale;
    this.draw();
  }
}

window.ImuView = ImuView;
