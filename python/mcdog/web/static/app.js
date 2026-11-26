// mcdog web remote: touch joysticks / gamepad, modes, emotes, pose editor, telemetry, video.
// No build step, no dependencies (preview.js draws the 3D view).
"use strict";

const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));
const token = new URLSearchParams(location.search).get("token");
const withToken = (url) => (token ? `${url}${url.includes("?") ? "&" : "?"}token=${encodeURIComponent(token)}` : url);
const SEND_HZ = 20;
const POSE_HZ = 10;
const LEGS = ["LF", "RF", "LH", "RH"];
const KINDS = ["HAA", "HFE", "KFE"];

let ws = null;
let config = null;
let model = null;
let status = {};
let frames = [];
let editPose = {};          // pose editor, degrees
let liveView = null;
let poseView = null;

// ------------------------------------------------------------------ helpers
function toast(msg, ms = 2500) {
  const t = $("#toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => (t.hidden = true), ms);
}

async function api(path, opts = {}) {
  const r = await fetch(withToken(path), { headers: { "Content-Type": "application/json" }, ...opts });
  const body = await r.json().catch(() => ({}));
  if (!r.ok && body.msg) toast(body.msg);
  return body;
}

function send(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
}

// STOP = latched E-STOP at the servo driver: torque off, nothing moves until "Release" + Stand.
// If it does not get through (no connection, no answer, refused) a red banner says to cut the power:
// three STOPs once went nowhere while the servo bridge hung (2026-11-07)
let estopTimer = null, estopPending = false;
function stop() {
  $("#live").checked = false;
  if (navigator.vibrate) navigator.vibrate(80);
  if (!ws || ws.readyState !== WebSocket.OPEN) return estopFailed("no connection to the robot");
  clearTimeout(estopTimer);
  estopPending = true;
  send({ t: "estop", on: true });
  estopTimer = setTimeout(() => estopFailed("no answer from the robot"), 4000);
}
function estopFailed(msg) {
  clearTimeout(estopTimer);
  estopPending = false;
  $("#estop-fail-msg").textContent = `(${msg})`;
  $("#estop-fail").hidden = false;
  if (navigator.vibrate) navigator.vibrate([200, 100, 200, 100, 200]);
}
function estopReply(m) {
  if (!m.on) return toast(m.msg);
  clearTimeout(estopTimer);
  estopPending = false;
  if (m.ok) { $("#estop-fail").hidden = true; toast(m.msg); } else estopFailed(m.msg);
}

// ------------------------------------------------------------------ touch joysticks
class Stick {
  constructor(el) {
    this.el = el;
    this.knob = el.querySelector(".knob");
    this.x = 0; this.y = 0; this.id = null;
    el.addEventListener("pointerdown", (e) => this.start(e));
    el.addEventListener("pointermove", (e) => this.move(e));
    el.addEventListener("pointerup", (e) => this.end(e));
    el.addEventListener("pointercancel", (e) => this.end(e));
  }
  start(e) { this.id = e.pointerId; this.el.setPointerCapture(e.pointerId); this.move(e); }
  move(e) {
    if (e.pointerId !== this.id) return;
    const r = this.el.getBoundingClientRect();
    let dx = (e.clientX - (r.left + r.width / 2)) / (r.width / 2);
    let dy = (e.clientY - (r.top + r.height / 2)) / (r.height / 2);
    const n = Math.hypot(dx, dy);
    if (n > 1) { dx /= n; dy /= n; }
    this.set(dx, dy);
  }
  end(e) { if (e.pointerId === this.id) { this.id = null; this.set(0, 0); } }
  set(dx, dy) {
    this.x = dx; this.y = dy;
    this.knob.style.transform = dx || dy ? `translate(${dx * 70}%, ${dy * 70}%)` : "";
  }
}

const dead = (v) => (Math.abs(v) < 0.08 ? 0 : v);
const moveStick = new Stick($("#stick-move"));
const turnStick = new Stick($("#stick-turn"));

// ------------------------------------------------------------------ gamepad
// Standard mapping: left stick move, right stick turn, A stand, B walk, X sit, Y / start = STOP (E-STOP).
const padButtons = { 0: "stand", 1: "walk", 2: "sit", 3: "stop", 9: "stop" };
let padPrev = [];
function readGamepad() {
  const pad = (navigator.getGamepads ? Array.from(navigator.getGamepads()) : []).find((p) => p && p.connected);
  $("#pad").hidden = !pad;
  if (!pad) return null;
  pad.buttons.forEach((b, i) => {
    if (b.pressed && !padPrev[i] && padButtons[i]) (padButtons[i] === "stop" ? stop() : send({ t: "mode", mode: padButtons[i] }));
  });
  padPrev = pad.buttons.map((b) => b.pressed);
  const ax = pad.axes;
  return { mx: dead(ax[0] || 0), my: dead(ax[1] || 0), tx: dead(ax[2] || 0) };
}

setInterval(() => {
  const pad = readGamepad();
  let mx = moveStick.x, my = moveStick.y, tx = turnStick.x;
  if (pad && !moveStick.id && !turnStick.id && (pad.mx || pad.my || pad.tx)) {
    ({ mx, my, tx } = pad);
    moveStick.set(mx, my);
    turnStick.set(tx, 0);
  } else if (pad && !moveStick.id && !turnStick.id) {
    moveStick.set(0, 0);
    turnStick.set(0, 0);
  }
  // screen up = forward (+x), screen left = robot left (+y), turn left = +yaw
  send({ t: "joy", x: dead(-my), y: dead(-mx), r: dead(-tx), speed: parseFloat($("#speed").value) });
}, 1000 / SEND_HZ);

// ------------------------------------------------------------------ keep the screen on while driving
let wakeLock = null;
async function keepAwake() {
  try { if ("wakeLock" in navigator && !wakeLock) wakeLock = await navigator.wakeLock.request("screen"); } catch (_) {}
  if (wakeLock) wakeLock.onrelease = () => (wakeLock = null);
}
document.addEventListener("pointerdown", keepAwake, { once: false });
document.addEventListener("visibilitychange", () => document.visibilityState === "visible" && keepAwake());

// ------------------------------------------------------------------ connection + status
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(withToken(`${proto}://${location.host}/ws`));
  ws.onopen = () => $("#conn").classList.add("on");
  ws.onclose = () => {
    $("#conn").classList.remove("on");
    $("#mode").textContent = "offline";
    setTimeout(connect, 1000);
  };
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.t === "status") showStatus(m);
    else if (m.t === "imu") showImu(m);
    else if (m.t === "reply" && m.kind === "estop") estopReply(m);
    // a server from before "kind" answers a STOP with a plain reply: count it while a STOP is pending
    else if (m.t === "reply" && m.kind === undefined && estopPending) estopReply({ ...m, on: true });
    else if (m.t === "reply") toast(m.msg);
  };
}

function showStatus(s) {
  status = s;
  $("#mode").textContent = (s.mode || "?") + (s.policy === "fallback" ? " · no IMU" : "");
  $("#mode").title = s.policy === "fallback" ? "IMU lost: walking with the fallback policy without IMU" : "";
  for (const b of $$("#modes button")) b.classList.toggle("active", s.mode === b.dataset.mode);
  $("#control").textContent = { you: "you drive", other: "another device drives", free: "" }[s.control] || "";
  $("#estop-banner").hidden = !s.estop;
  $("#stop").textContent = s.estop ? "E-STOP ACTIVE" : "STOP";
  if (typeof s.voltage === "number") {
    const b = (config && config.battery) || { low: 11.1, stop: 10.0 };
    $("#battery").textContent = `${s.voltage.toFixed(1)} V` + (typeof s.battery_pct === "number" ? ` · ${s.battery_pct} %` : "");
    $("#battery").classList.toggle("warn", s.voltage < b.low && s.voltage >= b.stop);
    $("#battery").classList.toggle("low", s.voltage < b.stop);
    $("#battery").title = "3S LiPo, % estimated from the voltage at rest (reads lower under load)";
  }
  if (typeof s.max_temperature === "number") $("#temp").textContent = `${s.max_temperature.toFixed(0)} °C`;
  if (liveView) drawLive();
  if (typeof goStatus === "function") goStatus(s);   // go.js
  if (!$("#drawer").hidden && currentTab === "status") renderTelemetry();
  if (!$("#drawer").hidden && currentTab === "pose") drawPose();
}

// ------------------------------------------------------------------ buttons, tabs
for (const b of $$("#modes button")) b.addEventListener("click", () => send({ t: "mode", mode: b.dataset.mode }));
$("#stop").addEventListener("click", stop);
$("#estop-retry").addEventListener("click", stop);
$("#estop-fail-close").addEventListener("click", () => ($("#estop-fail").hidden = true));
for (const b of $$(".power-off")) b.addEventListener("click", () => {
  if (confirm("Power off the robot?\n\nThe torque goes off first: a standing robot drops - hold it or let it sit first. " +
              "Unplug the power only when the LED on the Pi is red."))
    send({ t: "power_off" });
});
for (const b of $$(".stop-any")) b.addEventListener("click", stop);
$("#estop-release").addEventListener("click", () => {
  if (confirm("Release the E-STOP?\n\nThe torque stays off; the robot moves again only after Stand."))
    send({ t: "estop", on: false });
});
$("#speed").addEventListener("input", () => ($("#speed-val").textContent = `${Math.round($("#speed").value * 100)}%`));
document.addEventListener("keydown", (e) => {   // a space typed into a text field is not a STOP, Esc always is
  const typing = e.target.matches && e.target.matches("input:not([type=range]):not([type=checkbox]), textarea");
  if (e.key === "Escape" || (e.key === " " && !typing)) stop();
});

function renderSystem() {
  const s = status.system || {}, rows = [];
  const b = (config && config.battery) || { low: 11.1, stop: 10.0 };
  if (typeof status.voltage === "number") {
    const cls = status.voltage < b.stop ? "hot" : status.voltage < b.low ? "warn" : "";
    rows.push(["battery", `${status.voltage.toFixed(2)} V` + (typeof status.battery_pct === "number" ? ` (~${status.battery_pct} %)` : ""), cls]);
  } else rows.push(["battery", "– (comes from the servos)", ""]);
  if (s.cpu_temp != null) rows.push(["CPU temperature", `${s.cpu_temp.toFixed(1)} °C`, s.cpu_temp >= 80 ? "hot" : s.cpu_temp >= 70 ? "warn" : ""]);
  if (s.load != null) rows.push(["CPU load (1 min)", `${s.load.toFixed(2)} / ${s.cpus} cores`, s.load > s.cpus ? "warn" : ""]);
  if (s.throttled) {
    const now = s.throttled.now, boot = s.throttled.since_boot;
    rows.push(["power / throttling", now.length ? `NOW: ${now.join(", ")}` : boot.length ? `ok now, since boot: ${boot.join(", ")}` : "ok",
               now.length ? "hot" : boot.length ? "warn" : ""]);
  }
  if (s.wifi_dbm != null) rows.push(["Wi-Fi signal", `${s.wifi_dbm.toFixed(0)} dBm`, s.wifi_dbm < -75 ? "warn" : ""]);
  if (s.uptime != null) rows.push(["uptime", `${Math.floor(s.uptime / 3600)} h ${Math.floor((s.uptime % 3600) / 60)} min`, ""]);
  $("#system tbody").innerHTML = rows.map(([k, v, c]) => `<tr><td>${k}</td><td class="${c}">${v}</td></tr>`).join("");
}

// ------------------------------------------------------------------ imu
let lastImu = null, imuView = null;
function drawLive() {   // legs from the servos (zero pose if none answer), body tilt from the IMU
  liveView.show([{ pose_deg: status.joints_deg || {}, base_rpy: lastImu && lastImu.age < 1.0 ? lastImu.rpy : null }]);
}
function showImu(m) {
  lastImu = m;
  if (liveView) drawLive();
  if ($("#drawer").hidden || currentTab !== "imu") return;
  if (!imuView) imuView = new ImuView($("#imu-view"));
  imuView.show(m.rpy);
  const deg = (r) => ((r * 180) / Math.PI).toFixed(1) + "°", f = (v) => v.toFixed(2);
  const rows = [
    ["roll", deg(m.rpy[0])], ["pitch", deg(m.rpy[1])], ["yaw", deg(m.rpy[2])],
    ["gyro x / y / z", m.gyro.map(f).join(" / ") + " rad/s"],
    ["gravity x / y / z", m.gravity.map(f).join(" / ")],
    ["age", m.age > 0.5 ? `STALE ${m.age.toFixed(1)} s` : `${(m.age * 1000).toFixed(0)} ms`],
  ];
  $("#imu-table tbody").innerHTML = rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");
}

let currentTab = "emotes";
function openTab(tab) {
  currentTab = tab;
  $("#drawer").hidden = false;
  for (const b of $$(".tab")) b.classList.toggle("active", b.dataset.tab === tab);
  for (const p of $$(".panel")) p.hidden = p.dataset.panel !== tab;
  if (tab === "emotes") loadEmotes();
  if (tab === "pose") { if (!Object.keys(editPose).length) setEditPose(config ? standDeg() : {}); drawPose(); }
  if (tab === "status") renderTelemetry();
  if (tab === "imu") {
    if (!imuView) imuView = new ImuView($("#imu-view"));
    if (lastImu) showImu(lastImu); else imuView.show(null);
  }
  if (tab === "tests") loadTests(true);
  if (tab === "go") loadGo(true);
}
for (const b of $$(".tab-open, .tab")) b.addEventListener("click", () => openTab(b.dataset.tab));
$("#close-drawer").onclick = () => { $("#drawer").hidden = true; $("#live").checked = false; };

// ------------------------------------------------------------------ emotes
async function loadEmotes() {
  const list = await api("/api/emotes");
  const ul = $("#emote-list");
  ul.innerHTML = "";
  for (const e of Array.isArray(list) ? list : []) {
    const li = document.createElement("li");
    li.innerHTML = `<div class="info"><b></b> <span class="desc"></span><div class="desc"></div></div>`;
    li.querySelector("b").textContent = e.name;
    li.querySelector("span").textContent = `${e.length}s${e.builtin ? "" : " · saved"}`;
    li.querySelector("div.desc").textContent = e.description || "";
    const play = document.createElement("button");
    play.textContent = "Play";
    play.onclick = () => send({ t: "emote", name: e.name });
    li.appendChild(play);
    const edit = document.createElement("button");
    edit.className = "small";
    edit.textContent = "edit";
    edit.onclick = () => editEmote(e);
    li.appendChild(edit);
    if (!e.builtin) {
      const del = document.createElement("button");
      del.className = "small";
      del.textContent = "✕";
      del.onclick = async () => { if (confirm(`Delete ${e.name}?`)) { await api(`/api/emotes/${e.name}`, { method: "DELETE" }); loadEmotes(); } };
      li.appendChild(del);
    }
    ul.appendChild(li);
  }
}

function editEmote(e) {
  // full poses (stand + overrides) so they can be tweaked with the sliders
  frames = e.keyframes.map((f) => ({ duration: f.duration, hold: f.hold || 0, pose_deg: fullPose(f.pose_deg) }));
  $("#emote-name").value = e.builtin ? `${e.name}-copy` : e.name;
  renderFrames();
  openTab("pose");
}

// ------------------------------------------------------------------ pose editor
function standDeg() { return { ...(model ? model.stand_deg : {}) }; }

function fullPose(partial) {
  const out = standDeg();
  for (const name of Object.keys(out)) {
    const kind = name.split("_")[1];
    if (name in partial) out[name] = partial[name];
    else if (kind in partial) out[name] = partial[kind];
  }
  return out;
}

function buildSliders() {
  const box = $("#sliders");
  box.innerHTML = "";
  for (const leg of LEGS) {
    const group = document.createElement("div");
    group.className = "leg";
    group.innerHTML = `<b>${leg}</b>`;
    for (const kind of KINDS) {
      const name = `${leg}_${kind}`;
      const [lo, hi] = config.limits_deg[name];
      const row = document.createElement("label");
      row.className = "slider";
      row.innerHTML = `<span>${kind}</span><input type="range" min="${lo}" max="${hi}" step="1"><output></output>`;
      const input = row.querySelector("input");
      input.dataset.joint = name;
      input.addEventListener("input", () => onSlider(name, parseFloat(input.value)));
      group.appendChild(row);
    }
    box.appendChild(group);
  }
}

// mirrored partner joints: left = right mirrors HAA (sign) and copies HFE/KFE, front = hind copies
function partners(name) {
  const [leg, kind] = name.split("_");
  const out = [];
  const lr = { LF: "RF", RF: "LF", LH: "RH", RH: "LH" };
  const fh = { LF: "LH", LH: "LF", RF: "RH", RH: "RF" };
  if ($("#mirror-lr").checked) out.push([`${lr[leg]}_${kind}`, kind === "HAA" ? -1 : 1]);
  if ($("#mirror-fh").checked) out.push([`${fh[leg]}_${kind}`, 1]);
  if ($("#mirror-lr").checked && $("#mirror-fh").checked) out.push([`${fh[lr[leg]]}_${kind}`, kind === "HAA" ? -1 : 1]);
  return out;
}

function clampJoint(name, v) {
  const [lo, hi] = config.limits_deg[name];
  return Math.max(lo, Math.min(hi, v));
}

function onSlider(name, value) {
  editPose[name] = value;
  for (const [other, sign] of partners(name)) editPose[other] = clampJoint(other, sign * value);
  syncSliders();
  drawPose();
  sendLivePose();
}

function setEditPose(p) {
  editPose = { ...p };
  syncSliders();
  drawPose();
  sendLivePose();
}

function syncSliders() {
  for (const input of $$("#sliders input")) {
    const v = editPose[input.dataset.joint] ?? 0;
    input.value = v;
    input.nextElementSibling.textContent = `${Math.round(v)}°`;
  }
}

function drawPose() {
  if (!poseView) return;
  const layers = [];
  if (status.joints_deg && Object.keys(status.joints_deg).length)
    layers.push({ pose_deg: status.joints_deg, color: "#8a96a6", alpha: 0.35 });   // the robot now (grey)
  layers.push({ pose_deg: editPose });                                            // the edited pose
  poseView.show(layers);
}

let lastLive = 0;
let liveTimer = null;
function sendLivePose() {
  if (!$("#live").checked) return;
  const now = performance.now();
  clearTimeout(liveTimer);
  if (now - lastLive >= 1000 / POSE_HZ) {
    lastLive = now;
    send({ t: "pose", pose_deg: editPose });
  } else {
    liveTimer = setTimeout(sendLivePose, 1000 / POSE_HZ);
  }
}
$("#live").addEventListener("change", () => {
  if ($("#live").checked) {
    if (status.mode !== "stand" && status.mode !== "pose") toast("Stand first, then switch on live");
    sendLivePose();
  }
});
$("#pose-stand").onclick = () => setEditPose(standDeg());
$("#pose-robot").onclick = async () => {
  const p = await api("/api/pose");
  if (p.pose_deg && Object.keys(p.pose_deg).length) setEditPose(p.pose_deg);
};

// ------------------------------------------------------------------ keyframes
function renderFrames() {
  const ol = $("#frames");
  ol.innerHTML = "";
  frames.forEach((f, i) => {
    const li = document.createElement("li");
    li.innerHTML = `<span>${f.duration}s${f.hold ? ` + ${f.hold}s hold` : ""}</span>`;
    for (const [label, fn] of [
      ["load", () => setEditPose(f.pose_deg)],
      ["set", () => { frames[i] = { ...f, pose_deg: { ...editPose } }; renderFrames(); }],
      ["✕", () => { frames.splice(i, 1); renderFrames(); }],
    ]) {
      const b = document.createElement("button");
      b.className = "small";
      b.textContent = label;
      b.onclick = fn;
      li.appendChild(b);
    }
    ol.appendChild(li);
  });
}

$("#add-frame").onclick = () => {
  frames.push({ duration: parseFloat($("#kf-duration").value) || 1.0, hold: parseFloat($("#kf-hold").value) || 0,
                pose_deg: { ...editPose } });
  renderFrames();
};
$("#clear-frames").onclick = () => { frames = []; renderFrames(); };
$("#preview-frames").onclick = async () => {
  // animate the keyframes in the 3D view only (the robot does not move)
  let from = standDeg();
  for (const f of [...frames, { duration: 0.8, pose_deg: standDeg() }]) {
    const t0 = performance.now();
    await new Promise((done) => {
      const tick = () => {
        const s = Math.min(1, (performance.now() - t0) / (f.duration * 1000));
        const w = 0.5 - 0.5 * Math.cos(Math.PI * s);
        const p = {};
        for (const k of Object.keys(from)) p[k] = from[k] + w * ((f.pose_deg[k] ?? from[k]) - from[k]);
        poseView.show([{ pose_deg: p }]);
        s < 1 ? requestAnimationFrame(tick) : setTimeout(done, (f.hold || 0) * 1000);
      };
      tick();
    });
    from = { ...from, ...f.pose_deg };
  }
  drawPose();
};
$("#save-emote").onclick = async () => {
  const name = $("#emote-name").value.trim().toLowerCase();
  if (!name || !frames.length) return toast("name and at least one keyframe needed");
  const keyframes = frames.map((f) => ({ duration: f.duration, hold: f.hold || 0, pose_deg: f.pose_deg }));
  const r = await api(`/api/emotes/${name}`, { method: "PUT", body: JSON.stringify({ name, keyframes }) });
  if (r.ok) { toast(r.msg); loadEmotes(); }
};

// ------------------------------------------------------------------ telemetry
function renderTelemetry() {
  const tb = $("#telemetry tbody");
  const q = status.joints_deg || {}, temps = status.temperatures || {};
  tb.innerHTML = "";
  for (const name of config ? config.joints : []) {
    const tr = document.createElement("tr");
    const t = temps[name];
    tr.innerHTML = `<td>${name}</td><td>${q[name] !== undefined ? q[name].toFixed(1) + "°" : "–"}</td>` +
                   `<td class="${t >= 55 ? "hot" : ""}">${t !== undefined ? t.toFixed(0) + " °C" : "–"}</td>`;
    tb.appendChild(tr);
  }
  $("#status-extra").textContent = `backend ${status.backend || "?"} · ${status.clients || 0} device(s) connected` +
    (typeof status.voltage === "number" ? ` · battery ${status.voltage.toFixed(2)} V` : "");
  renderSystem();
  const imu = status.imu, deg = (r) => ((r * 180) / Math.PI).toFixed(1) + "°", f = (v) => v.toFixed(2);
  $("#imu").textContent = !imu ? "IMU: no data (imu/data)" :
    `IMU${imu.age > 0.5 ? ` - STALE (${imu.age.toFixed(1)} s)` : ""} · roll ${deg(imu.rpy[0])} pitch ${deg(imu.rpy[1])} ` +
    `yaw ${deg(imu.rpy[2])} · gyro [${imu.gyro.map(f).join(", ")}] rad/s · gravity [${imu.gravity.map(f).join(", ")}]`;
}

// ------------------------------------------------------------------ test settings
// walking policy, PWM gains, recordings, notes; everything lands in the JSONL test log on the robot
let tests = null;
const esc = (v) => String(v ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const fmtG = (g) => (g ? `kp ${g.kp} · kd ${g.kd} · back-EMF ${g.backemf}` : "– (servo_bridge/pwm_gains: no data)");

async function loadTests(fillInputs = false) {
  const r = await api("/api/tests");
  if (r && r.policies) showTests(r, fillInputs);
}
setInterval(() => { if (!$("#drawer").hidden && currentTab === "tests") loadTests(); }, 1000);

// warn (yellow) outside the +-20 % the policy in use was trained with, hot (red) above kp_red:
// kp 7 / kd 1.3 already oscillates (HAA 8-9 Hz limit cycle, gain sweep 2026-11-07)
function gainLevel(k, v) {
  if (!tests || !Number.isFinite(v)) return "";
  const c = tests.trained[k], s = tests.trained_spread;
  if (k === "kp" && v > tests.kp_red + 1e-9) return "hot";
  if ((k === "kp" || k === "kd") && (v < c * (1 - s) - 1e-9 || v > c * (1 + s) + 1e-9)) return "warn";
  if (k === "backemf" && v !== 1) return "warn";
  return "";
}
function markGainInputs() {
  for (const k of ["kp", "kd", "backemf"]) {
    const el = $(`#gain-${k}`), lvl = gainLevel(k, parseFloat(el.value));
    el.classList.toggle("warn", lvl === "warn");
    el.classList.toggle("hot", lvl === "hot");
  }
}

function showTests(t, fillInputs) {
  const first = !tests;
  tests = t;
  const idle = t.mode === "idle";
  // recording
  const rec = t.recording;
  $("#rec-toggle").textContent = rec ? "■ Stop recording" : "● Start recording";
  $("#rec-toggle").classList.toggle("recording", !!rec);
  $("#rec-state").textContent = rec ? `recording ${rec.file} · ${Math.round(rec.elapsed)} s of max ${rec.seconds} s` : "not recording";
  // policies
  $("#policy-state").textContent = `in use: ${t.current || t.deploy || "–"} · after a restart: ${t.default || "–"}` +
    (idle ? "" : ` · switching only while idle (now ${t.mode || "?"}): Sit first`);
  // rebuilt only when something in it changes: the 1 s poll replaced the buttons under the finger,
  // a tap that straddled a poll went to a button that no longer existed (2026-11-07)
  const ul = $("#policy-list");
  ul.classList.toggle("locked", !idle);
  const sig = JSON.stringify([t.policies, t.current]);
  if (ul.dataset.sig !== sig) {
    ul.dataset.sig = sig;
    ul.innerHTML = "";
    for (const p of t.policies) {
      const li = document.createElement("li");
      li.classList.toggle("current", p.name === t.current);
      const trained = p.stiffness != null ? ` · trained kp ${p.stiffness} kd ${p.damping}` : "";
      const vx = p.command_ranges && p.command_ranges.lin_vel_x ? ` · vx ${p.command_ranges.lin_vel_x.join("…")}` : "";
      li.innerHTML = `<div class="info"><b>${esc(p.name)}</b>${p.name === t.current ? " · in use" : ""}` +
        `<div class="desc">${esc(p.task || p.error || "")}</div>` +
        `<div class="desc">${p.uses_imu === false ? "no IMU" : "IMU"}${trained}${vx}${p.modified ? " · " + esc(p.modified.slice(0, 16).replace("T", " ")) : ""}</div></div>`;
      const b = document.createElement("button");
      b.className = "small";
      b.textContent = p.name === t.current ? "reload" : "load";
      b.onclick = () => loadPolicy(p.name);
      li.appendChild(b);
      ul.appendChild(li);
    }
    if (!t.policies.length) ul.innerHTML = `<li class="desc">no policies found</li>`;
  }
  // gains
  $("#gains-state").textContent = `in use: ${fmtG(t.gains)}` + (t.gains ? ` · ${t.preset ? "preset " + t.preset : "set by hand"}` : "");
  const box = $("#gain-presets");
  if (first || box.childElementCount !== t.presets.length) {
    box.innerHTML = "";
    for (const pr of t.presets) {
      const b = document.createElement("button");
      b.className = "small";
      b.dataset.preset = pr.name;
      b.textContent = pr.name;
      b.title = `kp ${pr.kp} · kd ${pr.kd} · back-EMF ${pr.backemf}`;
      b.onclick = () => setGains({ preset: pr.name }, pr);
      box.appendChild(b);
    }
  }
  for (const b of box.children) b.classList.toggle("active", b.dataset.preset === t.preset);
  for (const [k, g] of Object.entries(t.gain_spec)) {
    const el = $(`#gain-${k}`);
    Object.assign(el, { min: g.min, max: g.max, step: g.step });
    if ((fillInputs || first) && t.gains) el.value = t.gains[k];
  }
  const tr = t.trained, pct = Math.round(t.trained_spread * 100), d = t.gain_defaults;
  $("#trained-info").textContent = `${tr.source === "actuator" ? "trained (config actuator)" : tr.source + " was trained with"}: ` +
    `kp ${tr.kp} ±${pct} %, kd ${tr.kd} ±${pct} % · default kp ${d.kp} kd ${d.kd} back-EMF ${d.backemf}`;
  $("#kp-red").textContent = t.kp_red;
  markGainInputs();
  // log, newest first
  $("#log-path").textContent = t.log_path;
  $("#test-log").innerHTML = t.log.slice().reverse().map((e) => {
    const time = (e.time || "").slice(11, 19);
    let what = e.event;
    if (e.event === "mode" || e.event === "policy") what += ` ${esc(typeof e.to === "string" ? e.to.split("/").slice(-2, -1)[0] || e.to : e.to)}`;
    else if (e.event === "gains") what += ` ${esc(fmtG(e.to))}${e.preset ? " (" + esc(e.preset) + ")" : ""}`;
    else if (e.event === "note") what += `: ${esc(e.text)}`;
    else if (e.event === "record_start" || e.event === "record_stop") what += ` ${esc(e.file)}${e.text ? ": " + esc(e.text) : ""}`;
    else if (e.event === "estop") what += e.on ? " on" : " off";
    else if (e.event === "set_gains" || e.event === "set_policy") what += ` ${esc(e.name || e.requested_preset || fmtG(e.requested))}`;
    const bad = e.ok === false ? ` <span class="bad">refused: ${esc(e.msg)}</span>` : "";
    return `<li><span class="t">${time}</span>${what}${bad}</li>`;
  }).join("");
}

// never disabled (a disabled button did nothing, without a word): outside idle the server refuses,
// says why and logs the attempt
async function loadPolicy(name) {
  const keep = $("#policy-keep").checked;
  if (tests && tests.mode === "idle" &&
      !confirm(`Load the walking policy ${name}?` + (keep ? "\n\nIt also becomes the default after a restart." : ""))) return;
  const r = await api("/api/tests/policy", { method: "POST", body: JSON.stringify({ name, keep }) });
  if (r.ok) toast(r.msg, 4000);
  else if (!r.msg) toast("no answer from the robot");
  if (r.state) showTests(r.state);
}

async function setGains(body, shown) {
  const g = shown || body;
  const lv = ["kp", "kd", "backemf"].map((k) => gainLevel(k, g[k]));
  const msg = lv[0] === "hot" ? `kp above ${tests.kp_red}: kp 7 already starts an 8-9 Hz oscillation on the HAA joints.\n\n` :
              lv[0] || lv[1] ? `Outside kp ${tests.trained.kp} / kd ${tests.trained.kd} ±20 %, what the policy in use was trained with.\n\n` :
              lv[2] ? "back-EMF below 1: the joints lag more than the sim actuator the policies were trained with (0 = v1, plain PD).\n\n" : "";
  if (msg && !confirm(`${msg}Set kp ${g.kp}, kd ${g.kd}, back-EMF ${g.backemf}?\nKeep the STOP at hand.`)) return;
  const r = await api("/api/tests/gains", { method: "POST", body: JSON.stringify(body) });
  if (r.ok) toast(r.msg);
  if (r.state) showTests(r.state, r.ok);
}
for (const k of ["kp", "kd", "backemf"]) $(`#gain-${k}`).addEventListener("input", markGainInputs);
$("#gains-set").onclick = () => {
  const g = Object.fromEntries(["kp", "kd", "backemf"].map((k) => [k, parseFloat($(`#gain-${k}`).value)]));
  if (Object.values(g).some((v) => !Number.isFinite(v))) return toast("kp, kd and back-EMF must be numbers");
  setGains(g);
};
$("#gains-reset").onclick = () => tests && setGains({ reset: true }, tests.gain_defaults);
$("#rec-toggle").onclick = async () => {
  const stopping = tests && tests.recording;
  const body = stopping ? { action: "stop" } : { action: "start", seconds: parseFloat($("#rec-seconds").value) || 600,
                                                 note: $("#test-note").value.trim() };
  $("#rec-toggle").disabled = true;
  const r = await api("/api/tests/record", { method: "POST", body: JSON.stringify(body) });
  $("#rec-toggle").disabled = false;
  toast(r.msg || "?");
  if (r.ok && !stopping) $("#test-note").value = "";
  if (r.state) showTests(r.state);
};
$("#note-save").onclick = async () => {
  const text = $("#test-note").value.trim();
  if (!text) return toast("write a note first");
  const r = await api("/api/tests/note", { method: "POST", body: JSON.stringify({ text }) });
  if (r.ok) { $("#test-note").value = ""; toast(r.msg); }
  if (r.state) showTests(r.state);
};

// ------------------------------------------------------------------ start
async function init() {
  config = await api("/api/config");
  model = await api("/api/model");
  if (!model.legs) model = null;
  const v = config && config.video;
  if (v && v.url) {
    const el = v.kind === "mjpeg" ? document.createElement("img") : document.createElement("iframe");
    el.src = v.url;
    if (v.kind !== "mjpeg") el.allow = "autoplay";
    $("#video").innerHTML = "";
    $("#video").appendChild(el);
  } else if (model) {
    liveView = new Preview($("#live-view"), model);
    liveView.show([{ pose_deg: standDeg() }]);
  }
  if (model) poseView = new Preview($("#pose-view"), model);
  if (config && config.limits_deg) buildSliders();
  window.addEventListener("resize", () => { liveView && liveView.draw(); poseView && poseView.draw(); });
  connect();
}
init();
