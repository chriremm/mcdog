// mcdog web remote: two touch joysticks, modes, emotes, video. No build step, no dependencies.
"use strict";

const $ = (s) => document.querySelector(s);
const token = new URLSearchParams(location.search).get("token");
const withToken = (url) => (token ? `${url}${url.includes("?") ? "&" : "?"}token=${encodeURIComponent(token)}` : url);
const SEND_HZ = 20;

let ws = null;
let config = null;
let frames = [];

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

// ------------------------------------------------------------------ joystick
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
    this.x = dx; this.y = dy;
    this.knob.style.transform = `translate(${dx * 70}%, ${dy * 70}%)`;
  }
  end(e) {
    if (e.pointerId !== this.id) return;
    this.id = null; this.x = 0; this.y = 0;
    this.knob.style.transform = "";
  }
}

const dead = (v) => (Math.abs(v) < 0.08 ? 0 : v);
const moveStick = new Stick($("#stick-move"));
const turnStick = new Stick($("#stick-turn"));

setInterval(() => {
  // screen up = forward (+x), screen left = robot left (+y), turn stick left = turn left (+yaw)
  send({ t: "joy", x: dead(-moveStick.y), y: dead(-moveStick.x), r: dead(-turnStick.x),
         speed: parseFloat($("#speed").value) });
}, 1000 / SEND_HZ);

// ------------------------------------------------------------------ connection + status
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(withToken(`${proto}://${location.host}/ws`));
  ws.onopen = () => { $("#conn").classList.add("on"); };
  ws.onclose = () => {
    $("#conn").classList.remove("on");
    $("#mode").textContent = "offline";
    setTimeout(connect, 1000);
  };
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.t === "status") showStatus(m);
    else if (m.t === "reply") toast(m.msg);
  };
}

function showStatus(s) {
  $("#mode").textContent = s.mode || "?";
  for (const b of document.querySelectorAll("#modes button")) b.classList.toggle("active", s.mode === b.dataset.mode);
  $("#control").textContent = { you: "you drive", other: "another device drives", free: "" }[s.control] || "";
  if (typeof s.voltage === "number") {
    $("#battery").textContent = `${s.voltage.toFixed(1)} V`;
    $("#battery").classList.toggle("low", s.voltage < 10.0);
  }
  if (typeof s.max_temperature === "number") $("#temp").textContent = `${s.max_temperature.toFixed(0)} °C`;
}

// ------------------------------------------------------------------ buttons
for (const b of document.querySelectorAll("#modes button")) {
  b.addEventListener("click", () => send({ t: "mode", mode: b.dataset.mode }));
}
$("#stop").addEventListener("click", () => send({ t: "mode", mode: "stop" }));
$("#stop-drawer").addEventListener("click", () => send({ t: "mode", mode: "stop" }));
$("#speed").addEventListener("input", () => ($("#speed-val").textContent = `${Math.round($("#speed").value * 100)}%`));
// space or escape on a keyboard = stop
document.addEventListener("keydown", (e) => { if (e.key === " " || e.key === "Escape") send({ t: "mode", mode: "stop" }); });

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

function renderFrames() {
  $("#frames").innerHTML = frames
    .map((f, i) => `<li>${f.duration}s – ${Object.entries(f.pose_deg).slice(0, 3).map(([k, v]) => `${k} ${v}°`).join(", ")} …</li>`)
    .join("");
}

$("#btn-emotes").onclick = () => { $("#drawer").hidden = false; loadEmotes(); };
$("#close-drawer").onclick = () => ($("#drawer").hidden = true);
$("#add-frame").onclick = async () => {
  const p = await api("/api/pose");
  if (!p.pose_deg) return;
  frames.push({ duration: parseFloat($("#emote-duration").value) || 1.0, pose_deg: p.pose_deg });
  renderFrames();
};
$("#clear-frames").onclick = () => { frames = []; renderFrames(); };
$("#save-emote").onclick = async () => {
  const name = $("#emote-name").value.trim().toLowerCase();
  if (!name || !frames.length) return toast("name and at least one keyframe needed");
  const r = await api(`/api/emotes/${name}`, { method: "PUT", body: JSON.stringify({ name, keyframes: frames }) });
  if (r.ok) { toast(r.msg); frames = []; renderFrames(); loadEmotes(); }
};

// ------------------------------------------------------------------ video + start
async function init() {
  config = await api("/api/config");
  const v = config && config.video;
  if (v && v.url) {
    const el = v.kind === "mjpeg" ? document.createElement("img") : document.createElement("iframe");
    el.src = v.url;
    if (v.kind !== "mjpeg") el.allow = "autoplay";
    $("#video").innerHTML = "";
    $("#video").appendChild(el);
  }
  connect();
}
init();
