// Gamepad for the web remote: a PS5 DualSense (or any controller with the browser's "standard"
// mapping) paired by Bluetooth to the phone / laptop. Nothing changes on the robot: the sticks feed
// the same 20 Hz "joy" messages as the touch sticks (app.js), so the server's deadman, lease and
// STOP work exactly as with touch.
//
//   left stick      move (up = forward, sideways = sideways)
//   right stick     turn (left / right)
//   ✕ Cross         Stand          (also gets up when lying tilted)
//   ○ Circle        Walk
//   □ Square        Sit
//   △ Triangle      E-STOP  (torque off, latched)   - also Options, or L1 + R1 together
//   Create          Stop goal (Go tab); moving a stick stops it as well
//   D-pad ↑ / ↓     speed slider +/- 10 %
//   L2 / R2         emote bow / wave       (emotes play from Stand and return to it)
//   D-pad ← / →     emote nod / sit
//   R3 / touchpad   next layout (camera, split, map, 3d: layout.js)
//
// Tap the 🎮 in the header: this list, the buttons light up while pressed (to try them out). While
// it is open the robot ignores the controller (sticks zero, buttons inert), only E-STOP still works.
//
// Safety: the controller only drives while the page is visible; when it disconnects (Bluetooth
// gone, battery empty) the sticks read zero at once and the robot stops (deadman 0.3 s).
"use strict";

const PAD_DEAD = 0.12;   // DualSense sticks rest at up to ~0.06; radial dead zone, rescaled outside
const PAD_ACTIONS = {
  0: "stand", 1: "walk", 2: "sit", 3: "estop", 9: "estop",
  8: "goal_stop", 12: "faster", 13: "slower",
  6: "emote:bow", 7: "emote:wave", 14: "emote:nod", 15: "emote:sit",
  11: "layout", 17: "layout",
};
const PAD_L1 = 4, PAD_R1 = 5;

// the help list behind the 🎮: [buttons (or "L" / "R" stick), name, what it does, danger]
const PAD_HELP = [
  ["L", "left stick", "move"],
  ["R", "right stick", "turn"],
  [[0], "✕ Cross", "Stand (gets up when lying tilted)"],
  [[1], "○ Circle", "Walk"],
  [[2], "□ Square", "Sit"],
  [[3], "△ Triangle", "E-STOP (torque off)", true],
  [[9], "Options", "E-STOP", true],
  [[4, 5], "L1 + R1", "E-STOP", true],
  [[8], "Create", "Stop goal (Go tab)"],
  [[12], "D-pad ↑", "speed +10 %"],
  [[13], "D-pad ↓", "speed −10 %"],
  [[6], "L2", "emote bow"],
  [[7], "R2", "emote wave"],
  [[14], "D-pad ←", "emote nod"],
  [[15], "D-pad →", "emote sit (and up again)"],
  [[11], "R3 (press right stick)", "next layout: camera, split, map, 3d"],
  [[17], "touchpad", "next layout"],
];
let padHelp = null;

function padHelpToggle() {
  if (padHelp) { padHelp.remove(); padHelp = null; return; }
  padHelp = document.createElement("div");
  padHelp.id = "pad-help";
  padHelp.innerHTML = `<b>Controller</b> <span class="hint">try the buttons: the robot ignores them while this is open, only E-STOP works</span><table>` +
    PAD_HELP.map(([k, name, what, danger], i) =>
      `<tr data-i="${i}" class="${danger ? "danger" : ""}"><td>${name}</td><td>${what}</td></tr>`).join("") +
    `</table><button class="small">close</button>`;
  padHelp.querySelector("button").onclick = padHelpToggle;
  document.body.appendChild(padHelp);
}

function padHelpShow(pressed, ax) {
  if (!padHelp) return;
  PAD_HELP.forEach(([k], i) => {
    const on = k === "L" ? Math.hypot(ax[0] || 0, ax[1] || 0) > PAD_DEAD
      : k === "R" ? Math.hypot(ax[2] || 0, ax[3] || 0) > PAD_DEAD
      : k.every((b) => pressed[b]);
    padHelp.querySelector(`tr[data-i="${i}"]`).classList.toggle("on", on);
  });
}

let padPrev = [];
let padIndex = null;
let padWarned = false;

function padDead(x, y) {
  const n = Math.hypot(x, y);
  if (n < PAD_DEAD) return [0, 0];
  const s = Math.min(1, (n - PAD_DEAD) / (1 - PAD_DEAD)) / n;
  return [x * s, y * s];
}

function padRumble(pad, ms = 120, strong = 0.6) {
  try {
    const a = pad && pad.vibrationActuator;
    if (a && a.playEffect) a.playEffect("dual-rumble", { duration: ms, strongMagnitude: strong, weakMagnitude: strong });
  } catch (_) {}
}

function padFind() {
  const pads = navigator.getGamepads ? Array.from(navigator.getGamepads()) : [];
  const same = padIndex !== null && pads[padIndex];
  return same && same.connected ? same : pads.find((p) => p && p.connected) || null;
}

function padAction(pad, action) {
  if (action === "estop") { padRumble(pad, 400, 1); return stop(); }
  if (action.startsWith("emote:")) { padRumble(pad); return send({ t: "emote", name: action.slice(6) }); }
  if (action === "layout") { padRumble(pad, 60, 0.3); return typeof nextLayout === "function" && nextLayout(); }
  if (action === "goal_stop") { padRumble(pad); return send({ t: "goal_stop" }); }
  if (action === "faster" || action === "slower") {
    const el = $("#speed");
    const v = Math.round((parseFloat(el.value) + (action === "faster" ? 0.1 : -0.1)) * 100) / 100;
    el.value = Math.max(parseFloat(el.min), Math.min(parseFloat(el.max), v));
    el.dispatchEvent(new Event("input"));
    return toast(`speed ${Math.round(el.value * 100)}%`, 1000);
  }
  padRumble(pad);
  send({ t: "mode", mode: action });
  if (typeof keepAwake === "function") keepAwake();   // app.js: driving by controller only, no touch
}

// Called by app.js 20 times a second. Returns the stick values (null without a controller).
function readPad() {
  const pad = padFind();
  const el = $("#pad");
  el.hidden = !pad;
  if (!pad) { padPrev = []; return null; }
  if (padIndex !== pad.index) {
    padIndex = pad.index;
    el.title = pad.id;
    if (pad.mapping !== "standard" && !padWarned) {
      padWarned = true;
      toast("controller without standard mapping: buttons may be wrong, try Chrome", 5000);
    }
  }
  const pressed = pad.buttons.map((b) => b.pressed);
  const visible = document.visibilityState === "visible";
  if (visible) {
    const both = pressed[PAD_L1] && pressed[PAD_R1];
    if (both && !(padPrev[PAD_L1] && padPrev[PAD_R1])) padAction(pad, "estop");
    pressed.forEach((p, i) => {
      const a = PAD_ACTIONS[i];
      if (p && !padPrev[i] && a && (!padHelp || a === "estop")) padAction(pad, a);
    });
  }
  padPrev = pressed;
  padHelpShow(pressed, pad.axes);
  if (!visible || padHelp) return { mx: 0, my: 0, tx: 0 };
  const ax = pad.axes;
  const [mx, my] = padDead(ax[0] || 0, ax[1] || 0);
  const [tx] = padDead(ax[2] || 0, 0);
  return { mx, my, tx };
}

$("#pad").addEventListener("click", padHelpToggle);

if ("ongamepadconnected" in window || navigator.getGamepads) {
  window.addEventListener("gamepadconnected", (e) => {
    toast(`🎮 controller connected: ${e.gamepad.id.replace(/\s*\(.*\)\s*$/, "")}`);
    padPrev = e.gamepad.buttons.map((b) => b.pressed);   // a button held while connecting does nothing
    padRumble(e.gamepad, 150, 0.4);
    if (typeof keepAwake === "function") keepAwake();
  });
  window.addEventListener("gamepaddisconnected", (e) => {
    if (e.gamepad.index === padIndex) padIndex = null;
    toast("🎮 controller disconnected: sticks are zero", 4000);
  });
} else if (!window.isSecureContext) {
  console.info("gamepad: this browser offers controllers only over https");
}

// the system page lists the buttons too, also without a controller
if ($("#pad-help-open")) $("#pad-help-open").addEventListener("click", padHelpToggle);
