// Go tab: closed-loop moves on the leg odometry ("1 m forward", "turn 90°"), the path, the results with
// what was measured, and the calibration factors. Uses $, api, send, toast, esc, status, currentTab from app.js.
"use strict";

let go = null;              // GET /api/goals
let trail = [];             // [x, y] of the odometry, for the path view
let odomView = null;
const R2D = 180 / Math.PI;
const f2 = (v) => (typeof v === "number" ? v.toFixed(2) : "–");

function goSend(steps, label) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return toast("no connection to the robot");
  const speed = parseFloat($("#goal-speed").value), turn = parseFloat($("#goal-turn-speed").value);
  send({ t: "goal", steps, label, speed: Number.isFinite(speed) ? speed : undefined,
         turn_speed: Number.isFinite(turn) ? turn : undefined, stand_after: $("#goal-stand-after").checked });
}
function goStop() { driving = false; send({ t: "goal_stop" }); }

// speed sliders: the policy clips anything above its trained command range (v7.7: 0.26 m/s, 0.6 rad/s)
function showGoalSpeeds() {
  $("#goal-speed-val").textContent = `${parseFloat($("#goal-speed").value).toFixed(2)} m/s`;
  $("#goal-turn-speed-val").textContent = `${$("#goal-turn-speed").value} °/s`;
  $("#goal-speeds-sum").textContent = `· ${parseFloat($("#goal-speed").value).toFixed(2)} m/s · ${$("#goal-turn-speed").value} °/s` +
    ($("#goal-stand-after").checked ? "" : " · keeps walking");
}
$("#goal-stand-after").addEventListener("change", showGoalSpeeds);
$("#goal-speed").addEventListener("input", showGoalSpeeds);
$("#goal-turn-speed").addEventListener("input", showGoalSpeeds);

// ------------------------------------------------------------------ free drive
var driving = false;      // var: goStop above uses it
function driveCmd() {
  return { vx: parseFloat($("#drive-vx").value), vy: parseFloat($("#drive-vy").value), wz: parseFloat($("#drive-wz").value) };
}
function showDrive() {
  const c = driveCmd();
  $("#drive-vx-val").textContent = `${c.vx.toFixed(2)} m/s`;
  $("#drive-vy-val").textContent = `${c.vy.toFixed(2)} m/s`;
  $("#drive-wz-val").textContent = `${c.wz.toFixed(0)} °/s`;
}
function driveSend() {
  if (!ws || ws.readyState !== WebSocket.OPEN) { driving = false; return toast("no connection to the robot"); }
  send({ t: "drive", ...driveCmd(), start: !driveSend.started });
  driveSend.started = true;
}
// only the Drive button starts it: when it was stopped elsewhere (STOP, mode, stick), the sends that keep
// it alive get "not driving" back and this phone stops sending
function driveReply(m) {
  if (!m.ok) { driving = false; driveSend.started = false; }
  if (m.msg && m.msg !== "not driving") toast(m.msg, m.ok ? 2000 : 4000);
}
for (const id of ["#drive-vx", "#drive-vy", "#drive-wz"])
  $(id).addEventListener("input", () => { showDrive(); if (driving) driveSend(); });
$("#drive-go").onclick = () => { driving = true; driveSend.started = false; driveSend(); };
$("#drive-stop").onclick = () => { driving = false; goStop(); };
$("#drive-zero").onclick = () => {
  for (const id of ["#drive-vx", "#drive-vy", "#drive-wz"]) $(id).value = 0;
  showDrive();
  if (driving) driveSend();
};
setInterval(() => { if (driving) driveSend(); }, 200);   // keeps it alive (stops when this phone goes quiet)

// the sliders' ends = the policy's trained command ranges
function setRanges(r) {
  if (!r) return;
  const set = (id, lo, hi) => { $(id).min = lo; $(id).max = hi; };
  set("#drive-vx", r.lin_vel_x[0], r.lin_vel_x[1]);
  set("#drive-vy", r.lin_vel_y[0], r.lin_vel_y[1]);
  const w = Math.floor(Math.min(-r.ang_vel_z[0], r.ang_vel_z[1]) * R2D);
  set("#drive-wz", -w, w);
  $("#goal-speed").max = r.lin_vel_x[1];
  $("#goal-turn-speed").max = w;
  showDrive(); showGoalSpeeds();
}

function showTracks(list) {
  const ol = $("#track-list");
  const sig = JSON.stringify((list || []).map((t) => [t.id, t.recording, Math.round(t.duration)]));
  if (ol.dataset.sig === sig) return;
  ol.dataset.sig = sig;
  ol.innerHTML = "";
  for (const t of list || []) {
    const li = document.createElement("li");
    const when = (t.start || "").slice(11, 19);
    li.innerHTML = `<span class="grow"><b>${esc(when)}</b> <span class="muted">· ${t.duration.toFixed(0)} s · ${t.distance.toFixed(2)} m` +
      (t.goals ? ` · ${t.goals} event${t.goals > 1 ? "s" : ""}` : "") + `</span>` + (t.recording ? ` <span class="bad">recording</span>` : "") + `</span>` +
      `<a href="/static/track.html?id=${t.id}" target="_blank">play</a><a href="/api/tracks/${t.id}.csv">csv</a>` +
      `<a href="/api/tracks/${t.id}.json?download=1">json</a>`;
    ol.appendChild(li);
  }
  if (!ol.children.length) ol.innerHTML = `<li class="desc">nothing walked yet</li>`;
}

// ------------------------------------------------------------------ live (status at 5 Hz)
function goStatus(s) {
  const o = s.odometry, g = s.goal;
  if (o) {
    const last = trail[trail.length - 1];
    if (!last || Math.hypot(o.x - last[0], o.y - last[1]) > 0.01) trail.push([o.x, o.y]);
    if (trail.length > 3000) trail.splice(0, 1000);
    $("#odom-line").textContent = `x ${f2(o.x)} m · y ${f2(o.y)} m · ${(o.yaw * R2D).toFixed(0)}°` +   // (hidden in the drive view)
      (o.age > 0.5 ? " · odometry STALE" : "");
  } else $("#odom-line").textContent = "";
  if (g && !g.free && !g.starting && driving && goStatus.wasFree) { driving = false; toast("free drive stopped", 3000); }
  if (g) goStatus.wasFree = !!g.free;
  const running = g && (g.state === "running" || g.starting || g.free);
  $("#goal-banner").hidden = !running;
  $("#goal-run").hidden = !running;
  if (running) {
    let text = g.starting ? "starting (Walk)…" : g.free ? `free drive ${g.free.cmd[0].toFixed(2)} / ${g.free.cmd[1].toFixed(2)} m/s, ` +
      `${(g.free.cmd[2] * R2D).toFixed(0)}°/s` : `${g.step || g.label}`;
    if (!g.starting && !g.free && g.steps > 1) text += ` · step ${g.index + 1}/${g.steps}`;
    if (g.phase === "settle") text += " · settling";
    else if (typeof g.remaining === "number") text += ` · ${g.kind === "turn" ? g.remaining.toFixed(0) + "°" : g.remaining.toFixed(2) + " m"} to go`;
    $("#goal-banner-text").textContent = `GO · ${text}`;
    $("#goal-run-text").textContent = text;
  }
  if (pageOpen("go")) { drawOdom(o); showOdomText(o); }
  // a goal just ended: fetch the results
  if (g && goStatus.lastState === "running" && g.state !== "running") {
    loadGo();
    if (g.state !== "done") toast(`goal ${g.state}: ${g.reason}`, 4000);
  }
  goStatus.lastState = g && g.state;
}

function showOdomText(o) {
  if (!o) { $("#odom-state").textContent = "odometry: no data (odometry_node running?)"; return; }
  $("#odom-state").textContent = `x ${f2(o.x)} m · y ${f2(o.y)} m · ${(o.yaw * R2D).toFixed(1)}° · ` +
    `walked ${f2(o.distance)} m · ${o.active ? "stance " + ((o.stance || []).join(" ") || "–") : "not integrating"}` +
    ` · ${o.source}${o.age > 0.5 ? ` · STALE ${o.age.toFixed(1)} s` : ""}`;
}

// top view: world x up, y (left) to the left, grid 0.5 m
function drawOdom(o) {
  const c = $("#odom-view");
  const w = c.clientWidth, h = c.clientHeight, dpr = window.devicePixelRatio || 1;
  if (!w || !h) return;
  if (c.width !== Math.round(w * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
  const g = c.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  const pts = trail.concat(o ? [[o.x, o.y]] : []).concat([[0, 0]]);
  let x0 = Math.min(...pts.map((p) => p[0])), x1 = Math.max(...pts.map((p) => p[0]));
  let y0 = Math.min(...pts.map((p) => p[1])), y1 = Math.max(...pts.map((p) => p[1]));
  const NOTE = 46, hv = h - NOTE;                   // the text at the bottom: the path stays above it
  const span = Math.max(1.5, (x1 - x0) * 1.3 + 0.4, ((y1 - y0) * 1.3 + 0.4) * hv / w);
  const k = hv / span, xm = (x0 + x1) / 2, ym = (y0 + y1) / 2;
  const P = (x, y) => [w / 2 - (y - ym) * k, hv / 2 - (x - xm) * k];
  const MINOR = "rgba(255,255,255,0.05)", MAJOR = "rgba(255,255,255,0.11)";
  g.lineWidth = 1;
  const step = 0.5, half = span * Math.max(1, w / h) / 2 + step;
  const near = (v) => Math.abs(v / 1 - Math.round(v / 1)) < 1e-6;   // whole metres a bit brighter
  for (let v = Math.floor((xm - half) / step) * step; v <= xm + half; v += step) {
    const [, sy] = P(v, 0); g.strokeStyle = near(v) ? MAJOR : MINOR; g.beginPath(); g.moveTo(0, sy); g.lineTo(w, sy); g.stroke();
  }
  for (let v = Math.floor((ym - half) / step) * step; v <= ym + half; v += step) {
    const [sx] = P(0, v); g.strokeStyle = near(v) ? MAJOR : MINOR; g.beginPath(); g.moveTo(sx, 0); g.lineTo(sx, h); g.stroke();
  }
  const [ox, oy] = P(0, 0);
  g.font = "11px Helvetica Neue, Helvetica, Arial, sans-serif";
  g.strokeStyle = "rgba(255,255,255,0.45)"; g.lineWidth = 1;
  g.beginPath(); g.arc(ox, oy, 5, 0, 2 * Math.PI); g.stroke();
  g.fillStyle = "rgba(255,255,255,0.45)";
  g.textAlign = "right";
  g.fillText("START", ox - 10, oy + 4);
  g.textAlign = "left";
  if (trail.length > 1) {
    g.save();
    g.strokeStyle = "#4ccf7e"; g.lineWidth = 2; g.lineJoin = g.lineCap = "round";
    g.shadowColor = "rgba(76,207,126,0.6)"; g.shadowBlur = 8;
    g.beginPath();
    trail.forEach(([x, y], i) => { const [sx, sy] = P(x, y); i ? g.lineTo(sx, sy) : g.moveTo(sx, sy); });
    g.stroke();
    g.restore();
  }
  if (o) {   // robot: arrow along its heading
    const [sx, sy] = P(o.x, o.y), a = o.yaw;
    const tip = P(o.x + 0.18 * Math.cos(a), o.y + 0.18 * Math.sin(a));
    const l = P(o.x + 0.1 * Math.cos(a + 2.5), o.y + 0.1 * Math.sin(a + 2.5));
    const r = P(o.x + 0.1 * Math.cos(a - 2.5), o.y + 0.1 * Math.sin(a - 2.5));
    g.fillStyle = o.active ? "#4ccf7e" : "#f2f2f2";
    g.beginPath(); g.moveTo(...tip); g.lineTo(...l); g.lineTo(sx, sy); g.lineTo(...r); g.closePath(); g.fill();
  }
  g.fillStyle = "rgba(255,255,255,0.35)";
  g.fillText("grid 0.5 m", w - 70, 18);
}

// ------------------------------------------------------------------ the tab
async function loadGo(fill = false) {
  const r = await api("/api/goals");
  if (r && r.goal) showGo(r, fill);
}
setInterval(() => { if (pageOpen("go")) loadGo(); }, 1000);

function showGo(s, fill) {
  const first = !go;
  go = s;
  if (first) {
    $("#goal-speed").value = s.defaults.speed;
    $("#goal-turn-speed").value = Math.round(s.defaults.turn_speed);
    showGoalSpeeds();
    $("#goal-stand-after").checked = s.stand_after;
    buildGoButtons(s.presets);
    setRanges(s.ranges);
  }
  showTracks(s.tracks);
  showOdomText(s.odometry);
  drawOdom(s.odometry);
  // calibration
  const cal = s.calibration;
  $("#calib-state").textContent = cal ? `in use: forward ${cal.forward} · lateral ${cal.lateral} · yaw ${cal.yaw}` +
    ` (source ${(s.odometry || {}).source || "?"})` : "– (no odometry)";
  for (const k of ["forward", "lateral", "yaw"]) {
    if ((fill || first) && cal) $(`#calib-${k}`).value = cal[k];
    const sg = s.suggestions[k];
    $(`#sug-${k}`).textContent = sg ? `→ ${sg.value} (${sg.runs} run${sg.runs > 1 ? "s" : ""}${sg.runs > 1 ? " ±" + sg.spread : ""})` : "";
  }
  // results, newest first; rebuilt only when they change (keeps what is being typed)
  const ul = $("#goal-history");
  const sig = JSON.stringify(s.history.map((h) => [h.id, h.measured]));
  if (ul.dataset.sig === sig) return;
  ul.dataset.sig = sig;
  ul.innerHTML = "";
  for (const h of s.history.slice().reverse()) {
    const li = document.createElement("li");
    const turn = h.axis === "yaw", unit = turn ? "°" : "m";
    const est = typeof h.estimated === "number" ? (turn ? `${h.estimated.toFixed(1)}°` : `${h.estimated.toFixed(3)} m`) : "–";
    let extra = "";
    if (!turn && typeof h.cross === "number") extra += ` · sideways ${(h.cross * 100).toFixed(0)} cm · heading ${f2(h.dyaw_deg)}°`;
    if (!turn && typeof h.cmd_estimated === "number") extra += ` · cmd ${h.cmd_estimated.toFixed(2)} m`;
    if (turn && typeof h.drift === "number") extra += ` · drift ${(h.drift * 100).toFixed(0)} cm`;
    if (h.corrections) extra += ` · ${h.corrections}× slow correction`;
    const res = h.result === "done" ? "" : ` <span class="bad">${esc(h.result)}${h.reason ? ": " + esc(h.reason) : ""}</span>`;
    const used = (h.calibration || {})[h.axis];
    let fac = "";
    if (typeof h.measured === "number" && h.estimated && used)
      fac = ` → factor ${(used * Math.abs(h.measured) / Math.abs(h.estimated)).toFixed(3)}`;
    li.innerHTML = `<div class="grow"><b>${esc(h.label)}</b>${res}` +
      `<div class="desc">${esc((h.time || "").slice(11, 19))} · odometry ${est}${extra} · ${esc(h.axis)} ${used ?? "?"}</div></div>`;
    const m = document.createElement("div");
    m.className = "meas";
    if (typeof h.measured === "number") m.innerHTML = `measured <b>${h.measured} ${unit}</b>${fac}`;
    if (typeof h.estimated === "number") {
      const inp = document.createElement("input");
      inp.type = "number"; inp.step = turn ? "1" : "0.01"; inp.placeholder = turn ? "deg" : "m";
      const b = document.createElement("button");
      b.className = "pill sm";
      b.textContent = typeof h.measured === "number" ? "change" : "save";
      b.onclick = async () => {
        const v = parseFloat(inp.value);
        if (!Number.isFinite(v)) return toast(`enter the measured ${turn ? "angle in degrees" : "distance in m"}`);
        const r = await api("/api/goals/measure", { method: "POST", body: JSON.stringify({ id: h.id, measured: v }) });
        if (r.ok) toast(r.msg);
        if (r.state) showGo(r.state);
      };
      if (typeof h.measured !== "number") m.append("measured ");
      m.append(inp, " " + unit, b);
    }
    li.appendChild(m);
    ul.appendChild(li);
  }
  if (!s.history.length) ul.innerHTML = `<li class="desc">no goals yet: walk one in goals</li>`;
}

function buildGoButtons(p) {
  const moves = $("#goal-moves"), turns = $("#goal-turns");
  moves.innerHTML = turns.innerHTML = "";
  const add = (box, text, steps) => {
    const b = document.createElement("button");
    b.className = "pill";
    b.textContent = text;
    b.onclick = () => goSend(steps);
    box.appendChild(b);
  };
  for (const d of p.moves) add(moves, `↑ ${d} m`, [{ move: [d, 0] }]);
  for (const d of p.moves.filter((d) => d <= 1)) add(moves, `↓ ${d} m`, [{ move: [-d, 0] }]);
  add(moves, "← 0.3 m", [{ move: [0, 0.3] }]);
  add(moves, "→ 0.3 m", [{ move: [0, -0.3] }]);
  for (const a of p.turns) add(turns, `⟲ ${a}°`, [{ turn: a }]);
  for (const a of p.turns) add(turns, `⟳ ${a}°`, [{ turn: -a }]);
}

$("#goal-move-go").onclick = () => {
  const d = parseFloat($("#goal-dist").value);
  if (!(d > 0)) return toast("distance in m");
  const dir = $("#goal-dir").value;
  goSend([{ move: { f: [d, 0], b: [-d, 0], l: [0, d], r: [0, -d] }[dir] }]);
};
$("#goal-turn-go").onclick = () => {
  const a = parseFloat($("#goal-deg").value);
  if (!(a > 0)) return toast("angle in degrees");
  goSend([{ turn: a * parseFloat($("#goal-turn-dir").value) }]);
};
$("#goal-square").onclick = () => goSend(Array(4).fill([{ move: [1, 0] }, { turn: 90 }]).flat(), "square 1 m");
$("#goal-back").onclick = () => goSend([{ move: [1, 0] }, { turn: 180 }, { move: [1, 0] }, { turn: 180 }], "there and back 1 m");
$("#goal-stop").onclick = goStop;
$("#goal-banner-stop").onclick = goStop;
$("#odom-reset").onclick = async () => {
  const r = await api("/api/odometry/reset", { method: "POST" });
  if (r.ok) { trail = []; toast(r.msg); }
  if (r.state) showGo(r.state);
};
$("#calib-set").onclick = async () => {
  const body = Object.fromEntries(["forward", "lateral", "yaw"].map((k) => [k, parseFloat($(`#calib-${k}`).value)]));
  if (Object.values(body).some((v) => !Number.isFinite(v))) return toast("factors must be numbers");
  if (!confirm(`Set the odometry factors forward ${body.forward}, lateral ${body.lateral}, yaw ${body.yaw}?`)) return;
  const r = await api("/api/odometry/calibration", { method: "POST", body: JSON.stringify(body) });
  if (r.ok) toast(r.msg, 4000);
  if (r.state) showGo(r.state, r.ok);
};
$("#calib-suggested").onclick = () => {
  if (!go) return;
  let n = 0;
  for (const k of ["forward", "lateral", "yaw"]) if (go.suggestions[k]) { $(`#calib-${k}`).value = go.suggestions[k].value; n++; }
  toast(n ? "suggestions filled in: check them, then Set factors" : "no measurements yet");
};
