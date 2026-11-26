// Step response chart (Build section): drawn as SVG in the page's own colours, so it sits on
// the dark and the cream theme alike (the colours are CSS variables, they follow the theme).
// Data: assets/servo_step.json, normalised joint angle every 2 ms for three control modes.
// The lines draw in when the chart scrolls into view; pointer / finger shows the values.
const NS = "http://www.w3.org/2000/svg";
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
const STYLE = {                       // per series: stroke, width, opacity (CSS colours)
  pwm: { stroke: "var(--accent)", width: 2.6, opacity: 1 },
  gentle: { stroke: "var(--accent)", width: 1.6, opacity: 0.45 },
  pos: { stroke: "var(--fg)", width: 2, opacity: 0.55 },
};
const ORDER = ["pos", "gentle", "pwm"];              // drawing order: the highlight on top
const T_MAX = 500, Y_MIN = -0.04, Y_MAX = 1.06;

const el = (name, attrs = {}, parent = null) => {
  const n = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (parent) parent.append(n);
  return n;
};

function crossing(y, dt, level) {                    // first time the series reaches level (ms)
  for (let i = 1; i < y.length; i++)
    if (y[i] >= level) return (i - 1 + (level - y[i - 1]) / (y[i] - y[i - 1])) * dt;
  return null;
}

async function setup(box) {
  const data = await fetch(box.dataset.src).then((r) => r.json());
  const dt = data.dt_ms;
  // t90: where the drawn curve crosses 90 % (the marks); ms: the measured value shown as text
  const series = Object.fromEntries(data.series.map((s) => {
    const t90 = crossing(s.y, dt, 0.9);
    return [s.key, { ...s, t90, ms: s.t90_ms ?? Math.round(t90) }];
  }));

  // key above the chart: a stroke in the series' colour, its name and the time to 90 %
  const key = box.querySelector(".chart-key");
  for (const k of ["pwm", "gentle", "pos"]) {
    const s = series[k], st = STYLE[k];
    const li = document.createElement("li");
    li.innerHTML = `<svg width="22" height="10" aria-hidden="true"><line x1="1" y1="5" x2="21" y2="5"
      style="stroke: ${st.stroke}" stroke-width="${st.width}" stroke-opacity="${st.opacity}" stroke-linecap="round"/></svg>
      <span>${s.label}</span><b>${s.ms} ms</b>`;
    key.append(li);
  }

  const svg = el("svg", { class: "chart-svg", role: "img",
    "aria-label": `Step response: ${["pwm", "gentle", "pos"].map((k) => `${series[k].label} reaches 90 % after ${series[k].ms} ms`).join(", ")}` });
  box.querySelector(".chart-plot").append(svg);
  let drawn = false, size = null;

  function render() {
    const W = Math.round(svg.parentElement.clientWidth);
    if (!W) return;
    const narrow = W < 520;
    const H = Math.round(Math.min(420, Math.max(240, W * (narrow ? 0.72 : 0.5))));
    if (size && size.W === W && size.H === H) return;
    size = { W, H };
    svg.replaceChildren();
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.setAttribute("width", W);
    svg.setAttribute("height", H);
    const m = { l: narrow ? 38 : 46, r: 10, t: 10, b: 34 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const X = (t) => m.l + (t / T_MAX) * pw;
    const Y = (y) => m.t + ((Y_MAX - y) / (Y_MAX - Y_MIN)) * ph;

    // grid and axes
    const g = el("g", { class: "chart-axes" }, svg);
    for (const y of [0, 0.5, 1]) {
      el("line", { x1: m.l, x2: m.l + pw, y1: Y(y), y2: Y(y), class: "grid" }, g);
      el("text", { x: m.l - 8, y: Y(y), class: "tick", "text-anchor": "end", "dominant-baseline": "middle" }, g)
        .textContent = `${y * 100} %`;
    }
    for (let t = 0; t <= T_MAX; t += 100) {
      el("line", { x1: X(t), x2: X(t), y1: Y(0), y2: Y(0) + 4, class: "axis" }, g);
      el("text", { x: X(t), y: Y(0) + 18, class: "tick", "text-anchor": t === 0 ? "start" : t === T_MAX ? "end" : "middle" }, g)
        .textContent = t === T_MAX ? `${t} ms` : String(t);
    }
    // 90 % line, the gap between the fast and the slow mode on it
    el("line", { x1: m.l, x2: m.l + pw, y1: Y(0.9), y2: Y(0.9), class: "ninety" }, g);
    // on the axis with the other ticks: inside the plot it ran into the marks on narrow screens
    el("text", { x: m.l - 8, y: Y(0.9), class: "tick", "text-anchor": "end", "dominant-baseline": "middle" }, g).textContent = "90 %";
    const a = series.pwm.t90, b = series.pos.t90, faster = series.pos.ms / series.pwm.ms;
    const gap = el("g", { class: "chart-gap" }, svg);
    el("line", { x1: X(a), x2: X(b), y1: Y(0.9), y2: Y(0.9), class: "gap-line" }, gap);
    el("text", { x: (X(a) + X(b)) / 2, y: Y(0.9) + 18, "text-anchor": "middle", class: "gap-text" }, gap)
      .textContent = `${faster.toFixed(0)}× faster`;

    // the curves
    const lines = {};
    for (const k of ORDER) {
      const s = series[k], st = STYLE[k];
      const d = s.y.map((y, i) => `${i ? "L" : "M"}${X(i * dt).toFixed(1)},${Y(y).toFixed(1)}`).join("");
      lines[k] = el("path", { d, fill: "none", style: `stroke: ${st.stroke}`, "stroke-width": st.width,
        "stroke-opacity": st.opacity, "stroke-linejoin": "round", "stroke-linecap": "round", class: "curve" }, svg);
    }
    // the two 90 % points with their times
    const marks = el("g", { class: "chart-marks" }, svg);
    // fast one: label above left (nothing there yet), slow one: below right (its curve rises away)
    for (const [k, dx, dy, anchor] of [["pwm", -7, -7, "end"], ["pos", 7, 17, "start"]]) {
      const s = series[k];
      el("circle", { cx: X(s.t90), cy: Y(0.9), r: 4, style: `fill: ${STYLE[k].stroke}`, class: "mark" }, marks);
      el("text", { x: X(s.t90) + dx, y: Y(0.9) + dy, "text-anchor": anchor, class: "mark-text" }, marks)
        .textContent = `${s.ms} ms`;
    }

    // readout under the pointer: a vertical line and the three values
    const hover = el("g", { class: "chart-hover", opacity: 0 }, svg);
    const vline = el("line", { y1: m.t, y2: Y(0), class: "axis" }, hover);
    const dots = Object.fromEntries(ORDER.map((k) => [k, el("circle", { r: 3.5, style: `fill: ${STYLE[k].stroke}` }, hover)]));
    const label = el("text", { y: m.t + 12, class: "tick hover-text" }, hover);
    const show = (e) => {
      const r = svg.getBoundingClientRect();
      const t = Math.min(T_MAX, Math.max(0, ((e.clientX - r.left) / r.width * W - m.l) / pw * T_MAX));
      const i = Math.min(series.pwm.y.length - 1, Math.round(t / dt));
      vline.setAttribute("x1", X(t)); vline.setAttribute("x2", X(t));
      for (const k of ORDER) { dots[k].setAttribute("cx", X(t)); dots[k].setAttribute("cy", Y(series[k].y[i])); }
      label.textContent = `${Math.round(t)} ms · ${["pwm", "gentle", "pos"].map((k) => `${Math.round(series[k].y[i] * 100)} %`).join(" / ")}`;
      const right = X(t) > m.l + pw * 0.55;
      label.setAttribute("x", X(t) + (right ? -8 : 8));
      label.setAttribute("text-anchor", right ? "end" : "start");
      hover.setAttribute("opacity", 1);
    };
    svg.onpointermove = show;
    svg.onpointerdown = show;
    svg.onpointerleave = () => hover.setAttribute("opacity", 0);

    // draw in (once); a re-render after that shows everything at once
    if (!drawn && !reduceMotion) {
      for (const k of ORDER) {
        const len = lines[k].getTotalLength();
        lines[k].style.strokeDasharray = `${len} ${len}`;
        lines[k].style.strokeDashoffset = len;
      }
      svg.classList.add("pending");
    }
  }

  function drawIn() {
    if (drawn) return;
    drawn = true;
    svg.classList.remove("pending");
    svg.querySelectorAll(".curve").forEach((p, i) => {
      p.style.transition = `stroke-dashoffset 1.4s cubic-bezier(.45,0,.25,1) ${i * 0.12}s`;
      p.style.strokeDashoffset = 0;
    });
  }

  render();
  new ResizeObserver(render).observe(box);           // after the draw-in a re-render is instant
  if (reduceMotion) drawn = true;
  else new IntersectionObserver((entries, obs) => {
    if (entries.some((e) => e.isIntersecting)) { requestAnimationFrame(drawIn); obs.disconnect(); }
  }, { threshold: 0.35 }).observe(svg);
}

for (const box of document.querySelectorAll(".chart[data-src]")) setup(box).catch((e) => console.error("mcdog: chart", e));
