// Layout of the drive view: the stage between the control columns (portrait: above the controls)
// holds the cards, placed here (arrange):
//   cam    the camera as large as the stage allows, at its own aspect, at most 1.25 x its pixels
//          (a 640 x 480 stream gets blurry when blown up), the map small in its corner
//   split  camera and map side by side on a wide stage, one above the other on a tall one
//   map    the map over the whole stage, the camera small in its corner
//   3d     the robot in 3D (the kinematics) over the whole stage
// The switch in the header, V / Shift+V on a keyboard, R3 or the touchpad on the controller
// (gamepad.js). A tap on the small corner view makes it the big one. Without a camera picture the
// robot in 3D stands in for it. Uses $, $$, toast, liveView, currentTab from app.js, MapView from map.js.
"use strict";

const LAYOUTS = ["cam", "split", "map", "3d"];
const LAYOUT_NAMES = { cam: "camera", split: "split", map: "map", "3d": "3d robot" };
let layout = "cam";
let mapView = null;
let cam = null;            // {update()} with a camera configured

function setLayout(l, quiet = false) {
  if (!LAYOUTS.includes(l)) l = "cam";
  layout = l;
  document.body.dataset.layout = l;
  for (const b of $$("#layouts button")) b.classList.toggle("active", b.dataset.layout === l);
  try { localStorage.setItem("mcdog.layout", l); } catch (_) {}
  if (mapView) mapView.setMini(l === "cam");
  if (cam) cam.update();
  else showViewPane(false);
  arrange();
  // the panes change size: once the layout has settled, the canvases render at the new size
  requestAnimationFrame(() => { liveView && liveView.draw(); mapView && mapView.draw(); });
  setTimeout(() => { liveView && liveView.draw(); mapView && mapView.draw(); }, 320);
  if (!quiet) toast(LAYOUT_NAMES[l], 900);
}
function nextLayout(dir = 1) {
  setLayout(LAYOUTS[(LAYOUTS.indexOf(layout) + dir + LAYOUTS.length) % LAYOUTS.length]);
}

// ------------------------------------------------------------------ placing the cards
const CAM_UPSCALE = 1.25, CARD_GAP = 10, MINI_INSET = 10;
const clampN = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
function camAspect() {
  const el = $("#cam");
  return cam && cam.ok() && el && el.naturalWidth ? el.naturalWidth / el.naturalHeight : null;
}
function camMaxW() { const el = $("#cam"); return el && el.naturalWidth ? el.naturalWidth * CAM_UPSCALE : 1e9; }
// the largest rect of aspect a inside box (at most maxW wide), centered
function fit(a, box, maxW = 1e9) {
  let w = Math.min(box.w, box.h * a, maxW), h = w / a;
  return { x: box.x + (box.w - w) / 2, y: box.y + (box.h - h) / 2, w, h };
}
function stageBox() {
  const R = (sel) => $(sel).getBoundingClientRect();
  if (matchMedia("(orientation: portrait)").matches) {
    const top = R("#top").bottom + 4, m = R("#modes");
    return { x: m.left, y: top, w: m.width, h: R("#layouts").top - 10 - top };
  }
  const mv = R("#stick-move"), top = R("#modes").top;
  const x = mv.right + 14;
  return { x, y: top, w: R("#stop").left - 14 - x, h: mv.bottom - top };
}
function place(el, r, mini = false) {
  Object.assign(el.style, { left: `${Math.round(r.x)}px`, top: `${Math.round(r.y)}px`,
                            width: `${Math.round(r.w)}px`, height: `${Math.round(r.h)}px` });
  el.classList.toggle("mini", mini);
}
function arrange() {
  if (document.body.dataset.page !== "drive") return;
  const S = stageBox();
  if (S.w < 40 || S.h < 40) return;
  const view = $("#pane-view"), map = $("#pane-map"), a = camAspect(), maxW = camMaxW();
  if (layout === "3d") place(view, S);
  else if (layout === "cam") {
    const v = a ? fit(a, S, maxW) : S;
    place(view, v);
    const w = clampN(v.w * 0.3, 110, 260), h = w * 0.75;
    place(map, { x: v.x + v.w - w - MINI_INSET, y: v.y + MINI_INSET, w, h }, true);
  } else if (layout === "map") {
    place(map, S);
    const w = clampN(S.w * 0.3, 120, 300), h = w / (a || 4 / 3);
    place(view, { x: S.x + S.w - w - MINI_INSET, y: S.y + MINI_INSET, w, h }, true);
    $("#video").style.setProperty("--mini-w", `${Math.round(w)}px`);
  } else {                                      // split
    const ca = a || 4 / 3;
    if (S.w / S.h >= 1.55) {                    // side by side: the map left, the camera right
      const v = fit(ca, { x: 0, y: 0, w: (S.w - CARD_GAP) * 0.6, h: S.h }, maxW);
      place(view, { x: S.x + S.w - v.w, y: S.y + (S.h - v.h) / 2, w: v.w, h: v.h });
      place(map, { x: S.x, y: S.y, w: S.w - v.w - CARD_GAP, h: S.h });
    } else {                                    // one above the other: the camera on top
      const v = fit(ca, { x: 0, y: 0, w: S.w, h: (S.h - CARD_GAP) * 0.6 }, maxW);
      place(view, { x: S.x + (S.w - v.w) / 2, y: S.y, w: v.w, h: v.h });
      place(map, { x: S.x, y: S.y + v.h + CARD_GAP, w: S.w, h: S.h - v.h - CARD_GAP });
    }
  }
  requestAnimationFrame(() => { liveView && liveView.draw(); mapView && mapView.draw(); });
}

// the view pane: camera picture or, without one, the 3D robot
function showViewPane(camOn) {
  $("#live-view").style.visibility = camOn ? "hidden" : "";
  const img = $("#cam");
  if (img) img.hidden = !camOn;
}

// camera (docs/camera.md): an MJPEG <img> from mcdog-camera. A URL that starts with ":" means this
// host, other port (":8081/stream.mjpg"). The stream stops while the phone is locked, another page
// is open or the layout has no camera (3d), and comes back by itself when the camera service restarts.
function setupCamera(v) {
  const url = v.url.startsWith(":") ? `${location.protocol}//${location.hostname}${v.url}` : v.url;
  let el, ok = false, retry = null;
  if (v.kind === "mjpeg") {
    el = document.createElement("img");
    el.alt = "camera";
    el.onload = () => { ok = true; show(); };
    el.onerror = () => { ok = false; show(); clearTimeout(retry); retry = setTimeout(update, 3000); };
  } else {
    el = document.createElement("iframe");
    el.allow = "autoplay";
    ok = true;
  }
  el.id = "cam";
  el.hidden = true;
  if (v.rotate === 180) el.classList.add("rot180");   // camera mounted upside down (camera.rotate)
  $("#pane-view").insertBefore(el, $("#cam-note"));
  const want = () => layout !== "3d";
  const active = () => want() && document.visibilityState === "visible" && document.body.dataset.page === "drive";
  let shown = null;
  function show() {
    showViewPane(want() && ok);
    $("#cam-note").hidden = !want() || ok;
    const key = `${ok}:${el.naturalWidth}x${el.naturalHeight}`;
    if (key !== shown) { shown = key; arrange(); }   // the picture came or went: its card gets its size
  }
  function update() {
    clearTimeout(retry);
    if (active()) {
      if (!el.src || el.dataset.off) { delete el.dataset.off; el.src = url + (url.includes("?") ? "&" : "?") + "t=" + Date.now(); }
    } else if (el.src && !el.dataset.off) {
      el.dataset.off = "1";
      if (v.kind === "mjpeg") el.removeAttribute("src"); else el.src = "about:blank";   // closes the stream
    }
    show();
  }
  document.addEventListener("visibilitychange", update);
  new MutationObserver(update).observe(document.body, { attributes: true, attributeFilter: ["data-page"] });
  return { update, ok: () => ok && want() };
}

// the map's corner: where the pose comes from, where the robot is, the scale
function mapHud(k) {
  const d = mapData, src = $("#map-src");
  src.className = "map-src " + (!d.source ? "off" : d.stale || (d.slam && d.state !== "tracking") ? "warn" : "on");
  src.querySelector("b").textContent = !d.source ? "no pose" : d.source === "slam" ? "slam" :
    d.source === "demo" ? "demo room" : d.slam ? `odometry · slam ${d.state}` : "odometry";
  const p = d.pose;
  $("#map-pos").textContent = p ? `${p.x.toFixed(2)}  ${p.y.toFixed(2)} m · ${Math.round((p.yaw * 180) / Math.PI)}°` +
    (d.distance ? ` · ${d.distance.toFixed(1)} m walked` : "") : "";
  const opts = [0.25, 0.5, 1, 2, 5, 10, 20], m = opts.find((v) => v * k >= 44) || 20;
  $("#map-scale i").style.width = `${Math.round(m * k)}px`;
  $("#map-scale span").textContent = m < 1 ? `${m * 100} cm` : `${m} m`;
}

function setupLayout(video) {
  window.addEventListener("resize", arrange);
  new MutationObserver(arrange).observe(document.body, { attributes: true, attributeFilter: ["data-page"] });
  if (video && video.url) cam = setupCamera(video);
  mapView = new MapView($("#map-view"), { onFollow: (f) => ($("#map-center").hidden = f) });
  mapView.onRender = mapHud;
  $("#map-center").onclick = () => mapView.setFollow(true);
  for (const b of $$("#layouts button")) b.addEventListener("click", () => setLayout(b.dataset.layout, true));
  for (const b of $$(".pane-hit")) b.addEventListener("click", () => setLayout(b.dataset.to, true));
  let l = null;
  try { l = localStorage.getItem("mcdog.layout") || (localStorage.getItem("mcdog.view") === "3d" ? "3d" : null); } catch (_) {}
  const q = new URLSearchParams(location.search).get("layout");   // ?layout=map
  setLayout(q || l || "cam", true);
  setTimeout(mapLoadHistory, 1500);     // after the first status: the robot's pose is known
}
