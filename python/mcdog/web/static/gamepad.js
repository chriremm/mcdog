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
//
// Safety: the controller only drives while the page is visible; when it disconnects (Bluetooth
// gone, battery empty) the sticks read zero at once and the robot stops (deadman 0.3 s).
"use strict";

const PAD_DEAD = 0.12;   // DualSense sticks rest at up to ~0.06; radial dead zone, rescaled outside
const PAD_ACTIONS = {
  0: "stand", 1: "walk", 2: "sit", 3: "estop", 9: "estop",
  8: "goal_stop", 12: "faster", 13: "slower",
};
const PAD_L1 = 4, PAD_R1 = 5;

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
    pressed.forEach((p, i) => { if (p && !padPrev[i] && PAD_ACTIONS[i]) padAction(pad, PAD_ACTIONS[i]); });
  }
  padPrev = pressed;
  if (!visible) return { mx: 0, my: 0, tx: 0 };
  const ax = pad.axes;
  const [mx, my] = padDead(ax[0] || 0, ax[1] || 0);
  const [tx] = padDead(ax[2] || 0, 0);
  return { mx, my, tx };
}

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
