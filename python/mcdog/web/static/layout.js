// Layout of the drive view: what sits behind the sticks.
//   cam    the camera full screen, the map small in the corner
//   split  map and camera side by side (portrait: one above the other)
//   map    the map full screen, the camera small in the corner
//   3d     the robot in 3D (the kinematics), as before the camera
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
  // the panes change size: once the layout has settled, the canvases render at the new size
  requestAnimationFrame(() => { liveView && liveView.draw(); mapView && mapView.draw(); });
  setTimeout(() => { liveView && liveView.draw(); mapView && mapView.draw(); }, 320);
  if (!quiet) toast(LAYOUT_NAMES[l], 900);
}
function nextLayout(dir = 1) {
  setLayout(LAYOUTS[(LAYOUTS.indexOf(layout) + dir + LAYOUTS.length) % LAYOUTS.length]);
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
  function show() {
    showViewPane(want() && ok);
    $("#cam-note").hidden = !want() || ok;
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
  return { update };
}

// the map's corner: where the pose comes from, where the robot is, the scale
function mapHud(k) {
  const d = mapData, src = $("#map-src");
  src.className = "map-src " + (!d.source ? "off" : d.stale || (d.state && d.state !== "tracking") ? "warn" : "on");
  src.querySelector("b").textContent = !d.source ? "no pose" : d.source === "slam" ? `slam · ${d.state}` :
    d.source === "demo" ? "demo room" : "odometry";
  const p = d.pose;
  $("#map-pos").textContent = p ? `${p.x.toFixed(2)}  ${p.y.toFixed(2)} m · ${Math.round((p.yaw * 180) / Math.PI)}°` +
    (d.distance ? ` · ${d.distance.toFixed(1)} m walked` : "") : "";
  const opts = [0.25, 0.5, 1, 2, 5, 10, 20], m = opts.find((v) => v * k >= 44) || 20;
  $("#map-scale i").style.width = `${Math.round(m * k)}px`;
  $("#map-scale span").textContent = m < 1 ? `${m * 100} cm` : `${m} m`;
}

function setupLayout(video) {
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
