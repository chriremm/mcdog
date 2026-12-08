// Map of the drive view: the robot from above, where it walked, and what SLAM has seen.
// Uses $, api, status from app.js; layout.js decides where it sits (full, split, small corner).
//
// Where the pose comes from, the first that is there:
//   status.slam      SLAM (docs/slam.md, web/slam.py): once aligned to the leg odometry and tracking,
//                    {x, y, yaw} in the odometry's frame; the map points from GET /api/slam/points
//                    -> {"aligned", "points": [[x, y, height], ...]} (every 2 s)
//   status.odometry  {x, y, yaw, distance, active, age}  the leg odometry (odometry_node)
//   ?demo=1          a made-up room around the odometry: walls and furniture show up where the
//                    camera looks, to see the map without SLAM
// World frame like the Go tab: x forward at the start = up, y left = left.
"use strict";

const MAP_TRAIL_MAX = 6000;
const MAP_FOV = (110 * Math.PI) / 180;     // what the camera sees, drawn as a cone (fisheye ~130°, cropped)
const MAP_GREEN = "#4ccf7e";

const mapData = {
  pose: null,            // {x, y, yaw, t} newest
  source: "",            // "slam" | "odometry" | "demo" | ""
  state: "",             // SLAM: tracking / lost / init
  stale: false,
  active: false,         // walking
  distance: 0,
  trail: [],             // [x, y] since the last odometry reset
  points: [],            // [x, y] map points (SLAM, demo)
  views: new Set(),
};
const mapDemo = new URLSearchParams(location.search).has("demo");

// called by app.js with every status (5 Hz)
function mapStatus(s) {
  mapData.slam = s.slam || null;
  const slam = s.slam && s.slam.aligned && typeof s.slam.x === "number" && s.slam.state === "tracking" ? s.slam : null;
  const o = s.odometry;
  const src = slam || o;
  if (!src) { mapData.pose = null; mapData.source = ""; return mapRedraw(); }
  const p = { x: src.x, y: src.y, yaw: src.yaw, t: performance.now() };
  const last = mapData.trail[mapData.trail.length - 1];
  // odometry reset (back to 0, walked distance down) or a jump: a new path
  if (last && ((o && o.distance + 0.05 < mapData.distance) || Math.hypot(p.x - last[0], p.y - last[1]) > 1.5)) {
    mapData.trail = [];
    if (mapDemo) mapData.points = [];
  }
  if (!mapData.trail.length || Math.hypot(p.x - last[0], p.y - last[1]) > 0.02 || !last)
    mapData.trail.push([p.x, p.y]);
  if (mapData.trail.length > MAP_TRAIL_MAX) mapData.trail.splice(0, MAP_TRAIL_MAX / 4);
  mapData.pose = p;
  mapData.source = slam ? "slam" : mapDemo ? "demo" : "odometry";
  mapData.state = s.slam ? (s.slam.aligned ? s.slam.state : "aligning") : "";
  mapData.stale = (src.age || 0) > 0.5;
  mapData.active = !!(o && o.active);
  mapData.distance = o && typeof o.distance === "number" ? o.distance : mapData.distance;
  if (mapDemo && !s.slam) demoSee(p);
  mapRedraw();
}
function mapRedraw() { for (const v of mapData.views) v.draw(); }

// SLAM map points: only while a map is on screen and SLAM runs
setInterval(async () => {
  if (!mapData.slam || ![...mapData.views].some((v) => v.visible())) return;
  try {
    const r = await fetch(withToken("/api/slam/points"));
    if (!r.ok) return;
    const m = await r.json();
    if (m.aligned && Array.isArray(m.points)) { mapData.points = m.points; mapRedraw(); }
  } catch (_) {}
}, 2000);

// after a reload: the path so far from the newest track (tracks.py records every walk), when it ends
// where the robot is now (no odometry reset since)
async function mapLoadHistory() {
  try {
    const list = (await api("/api/tracks")).tracks || [];
    if (!list.length) return;
    const tr = await api(`/api/tracks/${list[0].id}.json`), sm = tr && tr.samples;
    if (!sm || !sm.x || !sm.x.length) return;
    const pts = sm.x.map((x, i) => [x, sm.y[i]]).filter((_, i) => i % 3 === 0);
    const end = pts[pts.length - 1], now = mapData.trail[0] || (mapData.pose && [mapData.pose.x, mapData.pose.y]);
    if (now && Math.hypot(end[0] - now[0], end[1] - now[1]) > 0.3) return;
    mapData.trail = pts.concat(mapData.trail).slice(-MAP_TRAIL_MAX);
    if (mapDemo) pts.forEach(([x, y], i) => i % 4 || demoSee({ x, y, yaw: sm.yaw_deg[i * 3] * Math.PI / 180 }));
    mapRedraw();
  } catch (_) {}
}

// ------------------------------------------------------------------ demo room
// a 7 x 5 m room around the start, a sofa, a table, a shelf; a point counts as seen when it is in
// the camera cone within 3.5 m
let demoRoom = null;
const demoSeen = new Set();
function demoMakeRoom() {
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const pts = [];
  const line = (x0, y0, x1, y1, step = 0.07, jit = 0.025) => {
    const n = Math.max(1, Math.round(Math.hypot(x1 - x0, y1 - y0) / step));
    for (let i = 0; i <= n; i++) {
      if (rnd() < 0.18) continue;                     // texture: not every bit of wall has features
      pts.push([x0 + ((x1 - x0) * i) / n + (rnd() - 0.5) * jit, y0 + ((y1 - y0) * i) / n + (rnd() - 0.5) * jit]);
    }
  };
  const box = (x, y, w, h) => { line(x, y, x + w, y); line(x + w, y, x + w, y + h); line(x + w, y + h, x, y + h); line(x, y + h, x, y); };
  line(-1.5, 2.5, 5.5, 2.5); line(5.5, 2.5, 5.5, -2.5); line(5.5, -2.5, -1.5, -2.5); line(-1.5, -2.5, -1.5, 2.5);
  line(1.5, 2.5, 1.5, 1.3); line(3.5, -2.5, 3.5, -1.6);             // a door frame, a pillar
  box(3.6, 1.2, 1.6, 0.9); box(1.0, -1.4, 0.8, 0.8); box(-1.3, -2.3, 0.4, 1.4);
  for (let i = 0; i < 40; i++) pts.push([-1.4 + rnd() * 6.8, -2.4 + rnd() * 4.8]);   // clutter on the floor
  return pts;
}
function demoSee(p) {
  demoRoom = demoRoom || demoMakeRoom();
  demoRoom.forEach(([x, y], i) => {
    if (demoSeen.has(i)) return;
    const dx = x - p.x, dy = y - p.y, d = Math.hypot(dx, dy);
    let a = Math.atan2(dy, dx) - p.yaw;
    a = Math.atan2(Math.sin(a), Math.cos(a));
    if (d < 3.5 && Math.abs(a) < MAP_FOV / 2) demoSeen.add(i);
  });
  mapData.points = [...demoSeen].map((i) => demoRoom[i]);
}

// ------------------------------------------------------------------ the view
// big: drag pans, pinch / wheel zooms, double tap or "center" follows the robot again.
// mini: always follows, no gestures (a tap goes to layout.js)
class MapView {
  constructor(canvas, opts = {}) {
    this.c = canvas;
    this.mini = !!opts.mini;
    this.scale = 52;                 // px per m
    this.follow = true;
    this.center = { x: 0, y: 0 };    // world point in the middle while not following
    this.shown = null;               // eased pose on screen
    this.onFollow = opts.onFollow || (() => {});
    this.raf = null;
    mapData.views.add(this);
    this.gestures();
  }
  visible() { return this.c.offsetParent !== null && this.c.clientWidth > 0; }
  setMini(m) { this.mini = m; if (m) this.setFollow(true); this.draw(); }
  setFollow(f) { if (this.follow !== f) { this.follow = f; this.onFollow(f); } this.draw(); }
  draw() { if (!this.raf) this.raf = requestAnimationFrame(() => { this.raf = null; this.render(); }); }

  // the pose eases towards the newest one between the 5 Hz updates
  ease() {
    const p = mapData.pose;
    if (!p) { this.shown = null; return false; }
    if (!this.shown) { this.shown = { ...p }; return false; }
    const s = this.shown;
    let dyaw = Math.atan2(Math.sin(p.yaw - s.yaw), Math.cos(p.yaw - s.yaw));
    const dx = p.x - s.x, dy = p.y - s.y;
    if (Math.hypot(dx, dy) > 1.0) { Object.assign(s, p); return false; }
    s.x += dx * 0.22; s.y += dy * 0.22; s.yaw += dyaw * 0.22;
    return Math.abs(dx) + Math.abs(dy) > 1e-3 || Math.abs(dyaw) > 1e-3;
  }

  render() {
    const c = this.c, w = c.clientWidth, h = c.clientHeight, dpr = Math.min(2, window.devicePixelRatio || 1);
    if (!w || !h) return;
    if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
    const g = c.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = "#000";
    g.fillRect(0, 0, w, h);
    const moving = this.ease();
    const r = this.shown;
    const k = this.mini ? Math.max(this.scale, 55) * 0.8 : this.scale;
    const mid = this.follow && r ? r : this.center;
    if (this.follow && r) this.center = { x: r.x, y: r.y };
    // following, the robot sits where the sticks and buttons leave it free: a bit above the middle on
    // the big map, a bit below it in the corner (more map ahead)
    // (style.css --map-focus: the height of the robot on the pane, 0 top .. 1 bottom)
    const focus = parseFloat(getComputedStyle(c.parentElement).getPropertyValue("--map-focus")) || (this.mini ? 0.62 : 0.4);
    const cy = this.follow && r ? h * focus : h / 2;
    const P = (x, y) => [w / 2 - (y - mid.y) * k, cy - (x - mid.x) * k];
    this.P = P; this.k = k; this.cy = cy;

    this.grid(g, w, h, k, mid, cy);
    // map points
    if (mapData.points.length) {
      g.fillStyle = "rgba(242,242,242,0.62)";
      const d = this.mini ? 1.6 : Math.max(1.6, Math.min(3, k / 40));
      for (const [x, y] of mapData.points) {
        const [sx, sy] = P(x, y);
        if (sx > -4 && sy > -4 && sx < w + 4 && sy < h + 4) g.fillRect(sx - d / 2, sy - d / 2, d, d);
      }
    }
    // start
    const [ox, oy] = P(0, 0);
    g.strokeStyle = "rgba(255,255,255,0.5)"; g.lineWidth = 1.2;
    g.beginPath(); g.arc(ox, oy, this.mini ? 3.5 : 5.5, 0, 2 * Math.PI); g.stroke();
    if (!this.mini) {
      g.font = "600 10px Helvetica Neue, Helvetica, Arial, sans-serif";
      g.fillStyle = "rgba(255,255,255,0.45)"; g.textAlign = "left";
      g.fillText("START", ox + 9, oy + 3.5);
    }
    this.path(g);
    if (r) this.robot(g, r);
    if (!this.mini && this.onRender) this.onRender(k);
    if (moving || mapData.active) this.draw();
  }

  grid(g, w, h, k, mid, cy) {
    // a step of 0.5 / 1 / 2 / 5 m that stays at least ~28 px apart, every 2nd (5th) brighter
    const steps = [0.25, 0.5, 1, 2, 5, 10];
    const step = steps.find((s) => s * k >= 28) || 10, major = step >= 1 ? (step === 2 ? 10 : 5) * step : 1;
    const xs = (cy / k) + 1, ys = (w / 2 / k) + 1;
    g.lineWidth = 1;
    const isMajor = (v) => Math.abs(v / major - Math.round(v / major)) < 1e-6;
    for (let v = Math.floor((mid.x - (h - cy) / k - 1) / step) * step; v <= mid.x + xs; v += step) {
      const sy = Math.round(cy - (v - mid.x) * k) + 0.5;
      g.strokeStyle = isMajor(v) ? "rgba(255,255,255,0.12)" : "rgba(255,255,255,0.045)";
      g.beginPath(); g.moveTo(0, sy); g.lineTo(w, sy); g.stroke();
    }
    for (let v = Math.floor((mid.y - ys) / step) * step; v <= mid.y + ys; v += step) {
      const sx = Math.round(w / 2 - (v - mid.y) * k) + 0.5;
      g.strokeStyle = isMajor(v) ? "rgba(255,255,255,0.12)" : "rgba(255,255,255,0.045)";
      g.beginPath(); g.moveTo(sx, 0); g.lineTo(sx, h); g.stroke();
    }
  }

  // the path: green, older parts fainter
  path(g) {
    const t = mapData.trail, n = t.length;
    if (n < 2) return;
    const P = this.P, CH = 24;
    g.save();
    g.lineJoin = g.lineCap = "round";
    g.strokeStyle = MAP_GREEN;
    g.lineWidth = this.mini ? 2 : 2.4;
    if (!this.mini) { g.shadowColor = "rgba(76,207,126,0.55)"; g.shadowBlur = 10; }
    for (let i = 0; i < n - 1; i += CH) {
      g.globalAlpha = 0.35 + 0.65 * Math.pow((i + CH) / n, 1.5);
      g.beginPath();
      const [sx, sy] = P(...t[i]); g.moveTo(sx, sy);
      for (let j = i + 1; j <= Math.min(n - 1, i + CH); j++) g.lineTo(...P(...t[j]));
      if (i + CH >= n - 1 && this.shown) g.lineTo(...P(this.shown.x, this.shown.y));
      g.stroke();
    }
    g.restore();
  }

  // the camera cone, a pulse while walking, the body (about 0.36 x 0.2 m) with its nose
  robot(g, r) {
    const P = this.P, k = this.k;
    const [sx, sy] = P(r.x, r.y);
    const a = -r.yaw - Math.PI / 2;               // world yaw -> screen angle (x up, y left)
    const stale = mapData.stale;
    const col = stale ? "#f0b429" : MAP_GREEN;
    const L = this.mini ? 46 : Math.max(70, Math.min(1.4 * k, 220));
    const cone = g.createRadialGradient(sx, sy, 0, sx, sy, L);
    cone.addColorStop(0, stale ? "rgba(240,180,41,0.30)" : "rgba(76,207,126,0.30)");
    cone.addColorStop(1, "rgba(76,207,126,0)");
    g.fillStyle = cone;
    g.beginPath(); g.moveTo(sx, sy); g.arc(sx, sy, L, a - MAP_FOV / 2, a + MAP_FOV / 2); g.closePath(); g.fill();
    if (mapData.active && !this.mini) {
      const ph = (performance.now() % 1600) / 1600;
      g.strokeStyle = `rgba(76,207,126,${0.45 * (1 - ph)})`; g.lineWidth = 1.5;
      g.beginPath(); g.arc(sx, sy, 10 + ph * 26, 0, 2 * Math.PI); g.stroke();
    }
    const s = Math.max(this.mini ? 0.75 : 1, k * 0.36 / 26);    // at least 26 px long
    g.save();
    g.translate(sx, sy); g.rotate(a); g.scale(s, s);
    g.shadowColor = "rgba(0,0,0,0.8)"; g.shadowBlur = 8;
    g.fillStyle = "#f2f2f2";
    g.beginPath(); g.roundRect(-13, -7.5, 24, 15, 5); g.fill();
    g.shadowBlur = 0;
    g.fillStyle = col;
    g.beginPath(); g.moveTo(17, 0); g.lineTo(9, -5.5); g.lineTo(9, 5.5); g.closePath(); g.fill();
    g.fillStyle = "#000";
    g.beginPath(); g.arc(-1, 0, 2.2, 0, 2 * Math.PI); g.fill();
    g.restore();
  }

  zoomAt(f, cx, cy) {
    const old = this.scale;
    this.scale = Math.max(12, Math.min(400, this.scale * f));
    if (!this.follow && this.P) {        // keep the point under the fingers
      const w = this.c.clientWidth;
      const wx = this.center.x + (this.cy - cy) / old, wy = this.center.y + (w / 2 - cx) / old;
      this.center = { x: wx - (this.cy - cy) / this.scale, y: wy - (w / 2 - cx) / this.scale };
    }
    this.draw();
  }

  gestures() {
    const c = this.c, pts = new Map();
    let pinch = null, lastTap = 0;
    c.addEventListener("pointerdown", (e) => {
      if (this.mini) return;
      c.setPointerCapture(e.pointerId);
      pts.set(e.pointerId, [e.clientX, e.clientY]);
      if (pts.size === 2) { const [p, q] = [...pts.values()]; pinch = { d: Math.hypot(p[0] - q[0], p[1] - q[1]), s: this.scale }; }
      const now = performance.now();
      if (pts.size === 1 && now - lastTap < 300) this.setFollow(true);
      lastTap = now;
    });
    c.addEventListener("pointermove", (e) => {
      const p = pts.get(e.pointerId);
      if (!p || this.mini) return;
      const dx = e.clientX - p[0], dy = e.clientY - p[1];
      pts.set(e.pointerId, [e.clientX, e.clientY]);
      if (pts.size === 1 && Math.abs(dx) + Math.abs(dy) > 0) {
        if (this.follow) {                // the screen middle (the robot sits below it) stays put
          this.center = { x: this.center.x + (this.cy - this.c.clientHeight / 2) / this.k, y: this.center.y };
          this.setFollow(false);
        }
        this.center = { x: this.center.x + dy / this.scale, y: this.center.y + dx / this.scale };
        this.draw();
      } else if (pts.size === 2 && pinch) {
        const [a, b] = [...pts.values()], r = c.getBoundingClientRect();
        const want = pinch.s * Math.hypot(a[0] - b[0], a[1] - b[1]) / pinch.d;
        this.zoomAt(want / this.scale, (a[0] + b[0]) / 2 - r.left, (a[1] + b[1]) / 2 - r.top);
      }
    });
    const up = (e) => { pts.delete(e.pointerId); if (pts.size < 2) pinch = null; };
    c.addEventListener("pointerup", up);
    c.addEventListener("pointercancel", up);
    c.addEventListener("wheel", (e) => {
      if (this.mini) return;
      e.preventDefault();
      const r = c.getBoundingClientRect();
      this.zoomAt(Math.exp(-e.deltaY * 0.0015), e.clientX - r.left, e.clientY - r.top);
    }, { passive: false });
  }
}
