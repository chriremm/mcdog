// Videos of the real robot: load and play only while on screen (muted, looped, inline), pause
// when scrolled away. Two clips are paired with the robot's own log (assets/video/*.track.csv:
// t_video, x, y, yaw_deg, track) and draw it in sync with the video: the odometry path seen from
// above, or the logged heading as a dial. The emote clip gets chapter marks under it.
const NS = "http://www.w3.org/2000/svg";
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

const el = (name, attrs = {}, parent = null) => {
  const n = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (parent) parent.append(n);
  return n;
};

// ------------------------------------------------------------------------- load / play on screen
const videos = [...document.querySelectorAll("video[data-src]")];
function load(v) {
  if (v.src) return;
  v.preload = "auto";
  v.src = v.dataset.src;
}
function play(v) {
  load(v);
  if (reduceMotion || v.dataset.userPaused) return;
  v.play().catch(() => { v.controls = true; });       // autoplay refused: let the visitor start it
}
const io = new IntersectionObserver((entries) => {
  for (const e of entries) {
    if (e.isIntersecting) play(e.target);
    else if (!e.target.paused) e.target.pause();
  }
}, { rootMargin: "120px 0px", threshold: 0.2 });
for (const v of videos) {
  if (reduceMotion) v.controls = true;
  io.observe(v);
  v.addEventListener("click", () => {                  // tap / click: pause and play
    if (v.controls) return;
    if (v.paused) { delete v.dataset.userPaused; play(v); }
    else { v.dataset.userPaused = "1"; v.pause(); }
  });
  v.addEventListener("play", () => v.closest("figure")?.classList.remove("paused"));
  v.addEventListener("pause", () => v.closest("figure")?.classList.add("paused"));
}

// per video: callbacks that run every frame while it plays (and once after a seek)
function onTime(v, fn) {
  let raf = 0;
  const tick = () => { fn(v.currentTime); raf = v.paused ? 0 : requestAnimationFrame(tick); };
  v.addEventListener("play", () => { if (!raf) raf = requestAnimationFrame(tick); });
  v.addEventListener("seeked", () => fn(v.currentTime));
  v.addEventListener("loadeddata", () => fn(v.currentTime));
  fn(0);
}

// -------------------------------------------------------------------------------- emote chapters
for (const fig of document.querySelectorAll("figure[data-chapters]")) {
  const v = fig.querySelector("video");
  const marks = fig.dataset.chapters.split("|").map((c) => {
    const [t, name] = c.split(":");
    return { t: +t, name };
  });
  const ol = document.createElement("ol");
  ol.className = "chapters";
  const items = marks.map((m) => {
    const li = document.createElement("li");
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = m.name;
    b.addEventListener("click", () => { load(v); v.currentTime = m.t + 0.05; delete v.dataset.userPaused; play(v); });
    li.append(b);
    ol.append(li);
    return li;
  });
  fig.querySelector("figcaption").before(ol);
  let cur = -1;
  onTime(v, (t) => {
    let i = 0;
    while (i + 1 < marks.length && t >= marks[i + 1].t) i++;
    if (i === cur) return;
    cur = i;
    items.forEach((li, k) => li.classList.toggle("on", k === i));
  });
}

// ------------------------------------------------------------------------------ the logged tracks
function parseTrack(text) {
  const lines = text.trim().split(/\r?\n/);
  const head = lines.shift().split(",");
  const col = (n) => head.indexOf(n);
  const [ct, cx, cy, cyaw, ctr] = ["t_video", "x", "y", "yaw_deg", "track"].map(col);
  return lines.map((l) => {
    const f = l.split(",");
    return { t: +f[ct], x: +f[cx], y: +f[cy], yaw: +f[cyaw], track: f[ctr] };
  });
}

function sampleAt(rows, t) {                          // linear interpolation, clamped at both ends
  if (t <= rows[0].t) return { i: 0, ...rows[0] };
  const n = rows.length;
  if (t >= rows[n - 1].t) return { i: n - 1, ...rows[n - 1] };
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (rows[m].t <= t) lo = m; else hi = m; }
  const a = rows[lo], b = rows[hi];
  if (a.track !== b.track) return { i: lo, ...a };
  const u = (t - a.t) / (b.t - a.t);
  const mix = (k) => a[k] + (b[k] - a[k]) * u;
  return { i: lo, t, x: mix("x"), y: mix("y"), yaw: mix("yaw"), track: a.track };
}

const fmt = (v, d = 2) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(d);

// the path, seen from above: the robot starts facing up, its left is the screen's left
// (screen x = -y, screen y = -x, in metres)
function pathView(box, rows, v) {
  const P = (r) => [-r.y, -r.x];
  const xs = rows.map((r) => -r.y), ys = rows.map((r) => -r.x);
  const pad = 0.22;
  let x0 = Math.min(...xs) - pad, x1 = Math.max(...xs) + pad;
  let y0 = Math.min(...ys) - pad, y1 = Math.max(...ys) + pad;
  const w = x1 - x0, h = y1 - y0;
  const svg = el("svg", { class: "track-svg", viewBox: `${x0} ${y0} ${w} ${h}`, role: "img",
    "aria-label": "odometry path seen from above" }, box);
  const g = el("g", { class: "grid" }, svg);
  for (let gx = Math.ceil(x0 / 0.5) * 0.5; gx <= x1; gx += 0.5) el("line", { x1: gx, y1: y0, x2: gx, y2: y1 }, g);
  for (let gy = Math.ceil(y0 / 0.5) * 0.5; gy <= y1; gy += 0.5) el("line", { x1: x0, y1: gy, x2: x1, y2: gy }, g);
  // the goal: a 1 m square, forward then left
  el("path", { class: "goal", d: "M0 0 V-1 H-1 V0 Z" }, svg);
  const d = rows.map((r, i) => `${i ? "L" : "M"}${P(r)[0].toFixed(4)} ${P(r)[1].toFixed(4)}`).join("");
  el("path", { class: "all", d }, svg);
  const done = el("path", { class: "done", d: "" }, svg);
  el("circle", { class: "start", cx: 0, cy: 0, r: 0.035 }, svg);
  const bot = el("g", { class: "bot" }, svg);
  el("path", { d: "M0 -0.11 L0.06 0.05 L0 0.02 L-0.06 0.05 Z" }, bot);   // an arrow, pointing ahead
  // scale bar: 0.5 m
  const sb = el("g", { class: "scale" }, svg);
  el("line", { x1: x0 + 0.08, y1: y1 - 0.06, x2: x0 + 0.58, y2: y1 - 0.06 }, sb);
  el("text", { x: x0 + 0.33, y: y1 - 0.1, "text-anchor": "middle" }, sb).textContent = "0.5 m";

  const read = document.createElement("p");
  read.className = "readout";
  box.append(read);
  let last = -1;
  onTime(v, (t) => {
    const s = sampleAt(rows, t);
    if (s.i !== last) {
      done.setAttribute("d", rows.slice(0, s.i + 1).map((r, i) => `${i ? "L" : "M"}${P(r)[0].toFixed(4)} ${P(r)[1].toFixed(4)}`).join(""));
      last = s.i;
    }
    const [px, py] = P(s);
    bot.setAttribute("transform", `translate(${px.toFixed(4)} ${py.toFixed(4)}) rotate(${(-s.yaw).toFixed(1)})`);
    read.innerHTML = `<span>x <b>${fmt(s.x)}</b> m</span><span>y <b>${fmt(s.y)}</b> m</span><span>heading <b>${fmt(s.yaw, 0)}</b>°</span>`;
  });
}

// the heading as a dial, from the first sample: the swept angle as an arc, the robot as the needle
function dialView(box, rows, v, goals) {
  const yaw0 = rows[0].yaw;
  const tracks = [...new Set(rows.map((r) => r.track))];
  const svg = el("svg", { class: "track-svg dial", viewBox: "-1.25 -1.25 2.5 2.5", role: "img",
    "aria-label": "logged heading as a dial" }, box);
  el("circle", { class: "ring", r: 1 }, svg);
  const ticks = el("g", { class: "ticks" }, svg);
  for (let a = 0; a < 360; a += 30) {
    const r = Math.PI * a / 180, l = a % 90 ? 0.92 : 0.86;
    el("line", { x1: -Math.sin(r) * l, y1: -Math.cos(r) * l, x2: -Math.sin(r), y2: -Math.cos(r) }, ticks);
  }
  const arc = el("path", { class: "arc" }, svg);
  const needle = el("g", { class: "bot" }, svg);
  el("line", { class: "needle", x1: 0, y1: -0.62, x2: 0, y2: -0.82 }, needle);
  el("path", { d: "M0 -0.98 L0.07 -0.8 L-0.07 -0.8 Z" }, needle);
  const big = el("text", { class: "dial-value", x: 0, y: 0.12, "text-anchor": "middle" }, svg);
  const small = el("text", { class: "dial-goal", x: 0, y: 0.36, "text-anchor": "middle" }, svg);
  const pt = (deg) => { const r = Math.PI * deg / 180; return [-Math.sin(r), -Math.cos(r)]; };

  onTime(v, (t) => {
    const s = sampleAt(rows, t);
    const rot = s.yaw - yaw0;                            // + = left (counter-clockwise)
    const sweep = Math.max(-359.9, Math.min(359.9, rot));
    if (Math.abs(sweep) < 0.5) arc.setAttribute("d", "");
    else {
      const [ex, ey] = pt(sweep);
      const large = Math.abs(sweep) > 180 ? 1 : 0, dir = sweep > 0 ? 0 : 1;
      arc.setAttribute("d", `M0 -1 A1 1 0 ${large} ${dir} ${ex.toFixed(4)} ${ey.toFixed(4)}`);
    }
    needle.setAttribute("transform", `rotate(${(-rot).toFixed(1)})`);
    big.textContent = `${rot >= 0 ? "+" : "−"}${Math.abs(rot).toFixed(0)}°`;
    small.textContent = goals[tracks.indexOf(s.track)] ?? "";
  });
}

for (const fig of document.querySelectorAll("figure.synced[data-track]")) {
  const v = fig.querySelector("video"), box = fig.querySelector(".track");
  fetch(fig.dataset.track).then((r) => r.text()).then((text) => {
    const rows = parseTrack(text);
    if (!rows.length) return;
    if (fig.dataset.kind === "dial") dialView(box, rows, v, (fig.dataset.goals || "").split("|"));
    else pathView(box, rows, v);
  }).catch(() => box.remove());
}
