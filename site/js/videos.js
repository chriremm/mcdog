// The sections with real-robot videos: one player each, the buttons under it pick what plays
// (and its text). Videos load only when their player is on screen, play muted and inline, and
// pause when scrolled away; a tap pauses / plays. A player can show, next to the video:
//   - the same walk in simulation: an Isaac Lab rendering (data-simvideo, assets/sim/*.mp4) with
//     the latest policy, looping next to it (or the line drawing of js/sim.js, data-sim);
//   - the robot's own log of the run (assets/video/*.track.csv: t_video, x, y, yaw_deg, track):
//     the odometry path seen from above, or the logged heading as a dial;
//   - nothing, but segments of one video (the emotes): a button loops its part.

const NS = "http://www.w3.org/2000/svg";
const VIDEO = "assets/video/";
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

const el = (name, attrs = {}, parent = null) => {
  const n = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (parent) parent.append(n);
  return n;
};

// ------------------------------------------------------------------------------ autoplay
// iOS only autoplays a video that is muted and inline before play() is called (as properties,
// not only attributes), and refuses in low-power mode: then the next touch anywhere starts it.
const waiting = new Set();
function prep(v) {
  v.muted = true;
  v.defaultMuted = true;
  v.playsInline = true;
  v.setAttribute("muted", "");
  v.setAttribute("playsinline", "");
  v.setAttribute("webkit-playsinline", "");
}
function tryPlay(v) {
  if (reduceMotion || v.dataset.userPaused) return;
  prep(v);
  const p = v.play();
  if (p && p.catch) p.then(() => waiting.delete(v)).catch(() => waiting.add(v));
}
const kick = () => { for (const v of [...waiting]) if (v.isConnected && !v.closest("[hidden]")) tryPlay(v); };
for (const ev of ["touchend", "pointerdown", "keydown"]) window.addEventListener(ev, kick, { passive: true });

// ------------------------------------------------------------------------------ players
const trackCache = new Map();
function loadTrack(url) {
  if (!trackCache.has(url)) trackCache.set(url, fetch(url).then((r) => r.text()).then(parseTrack));
  return trackCache.get(url);
}

const players = [];
function setupPlayer(root) {
  const buttons = [...root.querySelectorAll(".choices button")];
  const stage = root.querySelector(".stage");
  const desc = root.querySelector(".desc");
  const videos = [...root.querySelectorAll("video")];
  const simFig = root.querySelector(".media.sim"), trackFig = root.querySelector(".media.track");
  const phoneImg = root.querySelector(".phone img");
  const simCanvas = simFig && simFig.querySelector("canvas");
  // the line drawing is loaded only where a page still uses it (it needs three.js and the model)
  const sim = simCanvas ? import("./sim.js").then((m) => m.createSimView(simCanvas)) : null;
  const simVid = simFig && simFig.querySelector("video");
  const P = { root, near: false, visible: false, video: null, update: null, seg: null, cur: null };
  videos.forEach(prep);

  function setSrc(v, name) {
    const src = VIDEO + name + ".mp4";
    v.poster = VIDEO + name + ".jpg";
    v.dataset.src = src;
    if (P.isNear && !v.src.endsWith(src)) { v.src = src; v.load(); }
  }

  function select(b) {
    if (P.cur === b) return;
    P.cur = b;
    for (const x of buttons) {
      x.setAttribute("aria-selected", String(x === b));
      x.classList.toggle("on", x === b);
    }
    desc.textContent = b.dataset.text || "";
    P.update = null;
    P.seg = null;
    if (b.dataset.img) {                               // a still (the app's screens)
      phoneImg.src = b.dataset.img;
      phoneImg.alt = b.dataset.alt || "";
      P.video = null;
      return;
    }
    const v = videos[0];
    P.video = v;
    P.side = null;
    if (b.dataset.seg) {                               // a part of one video
      const [s0, s1] = b.dataset.seg.split("-").map(Number);
      P.seg = [s0, s1];
      if (!v.dataset.src) setSrc(v, v.dataset.one);
      const go = () => { try { v.currentTime = s0; } catch (e) { /* not loaded yet */ } };
      if (v.readyState >= 1) go(); else v.addEventListener("loadedmetadata", go, { once: true });
      v.dataset.userPaused = "";
      delete v.dataset.userPaused;
    } else if (b.dataset.video) {
      setSrc(v, b.dataset.video);
    }
    if (sim) {
      const on = !!b.dataset.sim;
      simFig.hidden = !on;
      stage.classList.toggle("solo", !on);              // same size, so the page does not move
      if (on) {
        sim.then((view) => view.show(b.dataset.sim, JSON.parse(b.dataset.cam || "{}")).then(() => view)).then((view) => {
          if (P.cur !== b) return;
          P.update = (t) => view.draw(t);
          P.update(v.currentTime || 0);
        }).catch(() => { simFig.hidden = true; });
      }
    }
    if (simVid) {                                     // the rendering: starts with the real video
      const on = !!b.dataset.simvideo;
      simFig.hidden = !on;
      stage.classList.toggle("solo", !on);              // same size, so the page does not move
      if (on) {
        const src = b.dataset.simvideo + ".mp4";
        simVid.poster = b.dataset.simvideo + ".jpg";
        simVid.dataset.src = src;
        if (P.isNear && !simVid.src.endsWith(src)) { simVid.src = src; simVid.load(); }
        P.side = simVid;
        if (P.visible) tryPlay(simVid);
      } else if (!simVid.paused) simVid.pause();
    }
    if (trackFig) {
      const box = trackFig.querySelector(".track-box");
      box.replaceChildren();
      loadTrack(b.dataset.track).then((rows) => {
        if (P.cur !== b) return;
        P.update = b.dataset.kind === "dial" ? dialView(box, rows, (b.dataset.goals || "").split("|")) : pathView(box, rows);
        P.update(v.currentTime || 0);
      }).catch(() => {});
    }
    if (P.visible && v) tryPlay(v);
  }

  for (const b of buttons) b.addEventListener("click", () => {
    if (P.cur === b && P.seg && P.video) { P.video.currentTime = P.seg[0]; delete P.video.dataset.userPaused; tryPlay(P.video); }
    select(b);
  });
  for (const v of videos) {
    v.addEventListener("click", () => {                // a tap on the rendering pauses the pair
      const t = v === simVid && P.video ? P.video : v;
      if (t.paused) { delete t.dataset.userPaused; tryPlay(t); }
      else { t.dataset.userPaused = "1"; t.pause(); }
    });
    v.addEventListener("play", () => v.closest(".media")?.classList.remove("paused"));
    v.addEventListener("pause", () => v.closest(".media")?.classList.add("paused"));
    v.addEventListener("seeked", () => P.update && P.video === v && P.update(v.currentTime));
    v.addEventListener("loadeddata", () => { if (P.visible && (P.video === v || P.side === v)) tryPlay(v); });
  }
  select(buttons.find((b) => "default" in b.dataset) || buttons[0]);

  // the text under the player keeps the height of its longest text, so switching never moves
  // the page (measured again when the width changes)
  let fitW = 0;
  const fitDesc = () => {
    const w = desc.clientWidth;
    if (!w || w === fitW) return;
    fitW = w;
    const now = desc.textContent;
    desc.style.minHeight = "";
    let h = 0;
    for (const x of buttons) { desc.textContent = x.dataset.text || ""; h = Math.max(h, desc.offsetHeight); }
    desc.textContent = now;
    desc.style.minHeight = h + "px";
  };
  new ResizeObserver(fitDesc).observe(desc);
  if (document.fonts) document.fonts.ready.then(() => { fitW = 0; fitDesc(); });

  // near (400 px before the screen): the chosen clip loads; on screen: it plays, and coming
  // back to it starts it from its beginning again (so one sees what the button says)
  P.near = (on) => {
    P.isNear = on;
    if (!on) return;
    for (const v of [P.video, P.side]) if (v && v.dataset.src && !v.src.endsWith(v.dataset.src)) { v.src = v.dataset.src; v.load(); }
  };
  P.show = (on) => {
    if (on === P.visible) return;
    P.visible = on;
    if (on) P.near(true);
    for (const v of [P.video, P.side]) {
      if (!v) continue;
      if (on) {
        try { v.currentTime = P.seg && v === P.video ? P.seg[0] : 0; } catch (e) { /* not loaded yet */ }
        tryPlay(v);
      } else if (!v.paused) v.pause();
    }
  };
  players.push(P);
  return P;
}

// single videos (data-lazy: its file name without .mp4): load when near, play while visible
const lazyLoad = (v) => { if (!v.src) { v.preload = "auto"; v.src = v.dataset.lazy + ".mp4"; v.load(); } };
const lazyNearIo = new IntersectionObserver((entries) => {
  for (const e of entries) if (e.isIntersecting) lazyLoad(e.target);
}, { rootMargin: "400px 0px" });
const lazyIo = new IntersectionObserver((entries) => {
  for (const e of entries) {
    const v = e.target;
    v.dataset.onScreen = e.isIntersecting ? "1" : "";
    if (e.isIntersecting) { lazyLoad(v); tryPlay(v); }
    else if (!v.paused) v.pause();
  }
}, { threshold: 0.15 });
for (const v of document.querySelectorAll("video[data-lazy]")) {
  prep(v);
  v.poster = v.dataset.lazy + ".jpg";
  v.addEventListener("click", () => {
    if (v.paused) { delete v.dataset.userPaused; tryPlay(v); }
    else { v.dataset.userPaused = "1"; v.pause(); }
  });
  v.addEventListener("loadeddata", () => { if (v.dataset.onScreen) tryPlay(v); });
  lazyNearIo.observe(v);
  lazyIo.observe(v);
}

const byRoot = (t) => players.find((p) => p.root === t);
const nearIo = new IntersectionObserver((entries) => {
  for (const e of entries) byRoot(e.target)?.near(e.isIntersecting);
}, { rootMargin: "400px 0px" });
const io = new IntersectionObserver((entries) => {
  for (const e of entries) byRoot(e.target)?.show(e.isIntersecting);
}, { threshold: 0.15 });
for (const root of document.querySelectorAll("[data-player]")) {
  setupPlayer(root);
  nearIo.observe(root);
  io.observe(root);
}

// After the page has loaded, every video that is chosen right now is fetched in the background,
// one after the other in page order, so it plays at once when scrolled to (the ones on screen
// first). Players load theirs on their own when they come near.
function preload(v) {
  return new Promise((done) => {
    if (!v || !v.dataset.src || v.src.endsWith(v.dataset.src)) return done();
    v.preload = "auto";
    v.src = v.dataset.src;
    v.load();
    const end = () => { clearTimeout(t); v.removeEventListener("canplay", end); v.removeEventListener("error", end); done(); };
    const t = setTimeout(end, 6000);
    v.addEventListener("canplay", end);
    v.addEventListener("error", end);
  });
}
async function preloadAll() {
  for (const P of players) { await preload(P.video); await preload(P.side); }
  for (const v of document.querySelectorAll("video[data-lazy]")) {
    v.dataset.src = v.dataset.src || v.dataset.lazy + ".mp4";
    await preload(v);
  }
}
const idle = (f) => (window.requestIdleCallback ? requestIdleCallback(f, { timeout: 1500 }) : setTimeout(f, 300));
setTimeout(() => idle(preloadAll), 1200);             // after the hero has its model (no need to wait for "load")

// one frame loop for all players: sim / log follow their video, a segment loops
function frame() {
  for (const P of players) {
    const v = P.video;
    if (!P.visible || !v) continue;
    if (P.seg && v.readyState >= 1) {
      const [s0, s1] = P.seg;
      if (v.currentTime >= s1 || v.currentTime < s0 - 0.25 || v.ended) {
        v.currentTime = s0;
        if (v.paused && !v.dataset.userPaused) tryPlay(v);
      }
    }
    if (P.update && !v.paused) P.update(v.currentTime);
    // the rendering is cut to the real clip (same length): it follows the real video's clock
    const sv = P.side;
    if (sv && sv.readyState >= 2 && v.readyState >= 2 && Math.abs(sv.duration - v.duration) < 0.3) {
      if (v.paused !== sv.paused) { if (v.paused) sv.pause(); else tryPlay(sv); }
      if (Math.abs(sv.currentTime - v.currentTime) > 0.12) sv.currentTime = v.currentTime;
    }
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);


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

const fmt = (v, d = 2) => { const s = Math.abs(v).toFixed(d); return (v < 0 && +s !== 0 ? "−" : "") + s; };

// the path, seen from above: the robot starts facing up, its left is the screen's left
// (screen x = -y, screen y = -x, in metres)
function pathView(box, rows) {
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

  // the numbers: fixed-width cells, so nothing moves or wraps when a sign or a digit appears
  const read = document.createElement("p");
  read.className = "readout";
  read.innerHTML = `<span><i>x</i><em><b></b> m</em></span><span><i>y</i><em><b></b> m</em></span><span><i>heading</i><em><b></b>°</em></span>`;
  const [bx, by, bh] = read.querySelectorAll("b");
  box.append(read);
  let last = -1;
  return (t) => {
    const s = sampleAt(rows, t);
    if (s.i !== last) {
      done.setAttribute("d", rows.slice(0, s.i + 1).map((r, i) => `${i ? "L" : "M"}${P(r)[0].toFixed(4)} ${P(r)[1].toFixed(4)}`).join(""));
      last = s.i;
    }
    const [px, py] = P(s);
    bot.setAttribute("transform", `translate(${px.toFixed(4)} ${py.toFixed(4)}) rotate(${(-s.yaw).toFixed(1)})`);
    bx.textContent = fmt(s.x);
    by.textContent = fmt(s.y);
    bh.textContent = fmt(s.yaw, 0);
  };
}

// the heading as a dial, from the first sample: the swept angle as an arc, the robot as the needle
function dialView(box, rows, goals) {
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

  return (t) => {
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
  };
}

