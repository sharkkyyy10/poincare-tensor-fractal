const NS = "http://www.w3.org/2000/svg";

function el<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs: Record<string, string | number>,
  parent?: Element,
): SVGElementTagNameMap[K] {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  parent?.appendChild(node);
  return node;
}

export interface ChartPoint {
  x: number;
  y: number;
  lo?: number;
  hi?: number;
  /** First line of the tooltip. */
  what: string;
}

export interface Series {
  name: string;
  color: string;
  /** A diamond marks a reference that is a single fact, not a curve. */
  shape?: "dot" | "diamond";
  points: ChartPoint[];
}

export interface ChartSpec {
  title: string;
  xLabel: string;
  yLabel: string;
  xTicks: number[];
  xFormat: (v: number) => string;
  log: boolean;
  series: Series[];
  note: string;
}

const M = { l: 56, r: 20, t: 16, b: 52 };

/** A line chart from 0 to 1 with interval bands, a nearest-point tooltip, a legend and a source note. */
export function lineChart(host: HTMLElement, spec: ChartSpec): void {
  host.replaceChildren();
  // Drawn at the real width on small screens, so that the labels keep their size.
  const W = Math.min(720, Math.max(300, host.clientWidth || 720));
  const H = W < 560 ? 300 : 400;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": spec.title, class: "chart" });
  const scale = (v: number) => (spec.log ? Math.log2(v) : v);
  const x0 = scale(spec.xTicks[0] as number);
  const x1 = scale(spec.xTicks[spec.xTicks.length - 1] as number);
  const x = (v: number) => M.l + ((scale(v) - x0) / (x1 - x0)) * (W - M.l - M.r);
  const y = (v: number) => H - M.b - v * (H - M.t - M.b);
  for (let i = 0; i <= 5; i++) {
    const v = i / 5;
    el("line", { x1: M.l, x2: W - M.r, y1: y(v), y2: y(v), class: "grid" }, svg);
    el("text", { x: M.l - 8, y: y(v) + 4, "text-anchor": "end", class: "tick" }, svg).textContent =
      v.toFixed(1);
  }
  for (const t of spec.xTicks) {
    el("text", { x: x(t), y: H - M.b + 18, "text-anchor": "middle", class: "tick" }, svg).textContent =
      spec.xFormat(t);
  }
  const middle = (M.t + H - M.b) / 2;
  el("text", { x: (M.l + W - M.r) / 2, y: H - 10, "text-anchor": "middle", class: "axis" }, svg).textContent =
    spec.xLabel;
  el(
    "text",
    { x: 14, y: middle, "text-anchor": "middle", class: "axis", transform: `rotate(-90 14 ${middle})` },
    svg,
  ).textContent = spec.yLabel;
  for (const s of spec.series) {
    if (s.points.length < 2) continue;
    const top = s.points.map((p) => `${x(p.x)},${y(p.hi ?? p.y)}`);
    const bottom = s.points.map((p) => `${x(p.x)},${y(p.lo ?? p.y)}`).reverse();
    el("polygon", { points: [...top, ...bottom].join(" "), fill: s.color, opacity: 0.12 }, svg);
  }
  const marks: { s: Series; p: ChartPoint; cx: number; cy: number }[] = [];
  for (const s of spec.series) {
    const points = s.points.map((p) => `${x(p.x)},${y(p.y)}`).join(" ");
    el(
      "polyline",
      { points, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round" },
      svg,
    );
    for (const p of s.points) {
      const cx = x(p.x);
      const cy = y(p.y);
      const paint = { fill: s.color, stroke: "#FBFAF6", "stroke-width": 2 };
      if (s.shape === "diamond") {
        el("path", { d: `M${cx} ${cy - 8}l8 8l-8 8l-8 -8z`, ...paint }, svg);
      } else {
        el("circle", { cx, cy, r: 5, ...paint }, svg);
      }
      marks.push({ s, p, cx, cy });
    }
  }
  const ring = el(
    "circle",
    { r: 9, fill: "none", stroke: "#1F2328", "stroke-width": 1.5, visibility: "hidden" },
    svg,
  );
  const wrap = document.createElement("div");
  wrap.className = "chart-wrap";
  const tip = document.createElement("div");
  tip.className = "tooltip";
  tip.hidden = true;
  svg.addEventListener("pointermove", (ev) => {
    const box = svg.getBoundingClientRect();
    const px = ((ev.clientX - box.left) / box.width) * W;
    const py = ((ev.clientY - box.top) / box.height) * H;
    let best = marks[0];
    for (const m of marks) {
      if (best && Math.hypot(m.cx - px, m.cy - py) < Math.hypot(best.cx - px, best.cy - py)) best = m;
    }
    if (!best) return;
    ring.setAttribute("cx", String(best.cx));
    ring.setAttribute("cy", String(best.cy));
    ring.setAttribute("visibility", "visible");
    const { s, p } = best;
    const head = document.createElement("strong");
    head.textContent = s.name;
    const range =
      p.lo === undefined || p.hi === undefined ? "" : ` (${p.lo.toFixed(3)} to ${p.hi.toFixed(3)})`;
    const lines = [p.what, `${spec.yLabel}: ${p.y.toFixed(3)}${range}`].map((text) => {
      const row = document.createElement("div");
      row.textContent = text;
      return row;
    });
    tip.replaceChildren(head, ...lines);
    tip.hidden = false;
    const right = best.cx > W * 0.55;
    tip.style.left = right ? "auto" : `${(best.cx / W) * 100 + 2}%`;
    tip.style.right = right ? `${(1 - best.cx / W) * 100 + 2}%` : "auto";
    tip.style.top = `${Math.min(70, (best.cy / H) * 100)}%`;
  });
  svg.addEventListener("pointerleave", () => {
    ring.setAttribute("visibility", "hidden");
    tip.hidden = true;
  });
  const legend = document.createElement("ul");
  legend.className = "legend";
  for (const s of spec.series) {
    const li = document.createElement("li");
    const swatch = document.createElement("span");
    swatch.className = `swatch ${s.shape ?? "dot"}`;
    swatch.style.background = s.color;
    li.append(swatch, s.name);
    legend.append(li);
  }
  const note = document.createElement("p");
  note.className = "note";
  note.textContent = spec.note;
  wrap.append(svg, tip);
  host.append(legend, wrap, note);
}

/** A plain table; the first column holds row headers. */
export function table(host: HTMLElement, caption: string, head: string[], rows: string[][]): void {
  const node = document.createElement("table");
  node.createCaption().textContent = caption;
  const top = node.createTHead().insertRow();
  for (const text of head) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = text;
    top.append(th);
  }
  const body = node.createTBody();
  for (const cells of rows) {
    const tr = body.insertRow();
    cells.forEach((text, i) => {
      const cell = document.createElement(i === 0 ? "th" : "td");
      if (i === 0) (cell as HTMLTableCellElement).scope = "row";
      cell.textContent = text;
      tr.append(cell);
    });
  }
  host.replaceChildren(node);
}
