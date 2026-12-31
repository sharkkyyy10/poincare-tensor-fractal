import {
  abs2,
  apply,
  applyInverse,
  type C,
  dragTranslation,
  geodesic,
  glide,
  IDENTITY,
  translate,
  type View,
} from "./mobius";
import { INK } from "./palette";
import { nearest, type Tree } from "./tree";

/** What the renderer needs for every node of the current picture. */
export interface Scene {
  tree: Tree;
  position: C[];
  color: string[];
  edges: { from: number; to: number; opacity: number }[];
  /** 0 hides a node, 1 shows it fully. */
  opacity: number[];
  /** Nodes drawn with a ring. */
  marked: Set<number>;
}

const FONT = '"Newsreader", Georgia, serif';
const RINGS = [1, 2, 3, 4, 5, 6];

/** Draws a scene through a Möbius view and turns pointer input into view changes. */
export class DiskView {
  view: View = IDENTITY;
  selected = 0;
  onSelect: (node: number) => void = () => {};
  /** Called after every change of the view; `settled` is false while it is still moving. */
  onMove: (settled: boolean) => void = () => {};
  private screen: C[] = [];
  private size = 0;
  private frame = 0;
  private motion = 0;
  private hovered: number | undefined;
  private readonly ctx: CanvasRenderingContext2D;

  constructor(
    readonly canvas: HTMLCanvasElement,
    public scene: Scene,
    private readonly mayAnimate: () => boolean,
  ) {
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("this browser has no 2-D canvas");
    this.ctx = ctx;
    new ResizeObserver(() => this.redraw()).observe(canvas);
    this.listen();
  }

  redraw(): void {
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => {
      this.frame = 0;
      this.draw();
    });
  }

  setView(view: View, settled = true): void {
    this.view = view;
    this.redraw();
    this.onMove(settled);
  }

  /** Select a node and carry it to the centre along a geodesic. Resolves when it has arrived. */
  flyTo(node: number): Promise<void> {
    this.selected = node;
    this.onSelect(node);
    const from = this.view;
    const target = apply(from, this.scene.position[node] as C);
    const length = 2 * Math.atanh(Math.min(Math.sqrt(abs2(target)), 1 - 1e-15));
    if (!this.mayAnimate() || length < 1e-6) {
      this.stop();
      this.setView(glide(from, target, 1));
      return Promise.resolve();
    }
    return this.run(Math.min(1800, 450 + 130 * length), (t) => glide(from, target, ease(t)));
  }

  stop(): void {
    this.motion++;
  }

  private run(duration: number, at: (t: number) => View): Promise<void> {
    const id = ++this.motion;
    const begun = performance.now();
    return new Promise((resolve) => {
      const tick = (now: number) => {
        if (id !== this.motion) return resolve();
        const t = Math.min(1, Math.max(0, (now - begun) / duration));
        this.setView(at(t), t === 1);
        if (t < 1) requestAnimationFrame(tick);
        else resolve();
      };
      requestAnimationFrame(tick);
    });
  }

  /** Node drawn closest to the centre of the disk. */
  central(): number {
    const seen = this.scene.position.map((z, i) =>
      (this.scene.opacity[i] as number) > 0.5 ? apply(this.view, z) : { re: 9, im: 9 },
    );
    return nearest(seen, { re: 0, im: 0 }, 2) ?? 0;
  }

  private toDisk(ev: PointerEvent): C {
    const box = this.canvas.getBoundingClientRect();
    const radius = box.width / 2 - 2;
    const z = {
      re: (ev.clientX - box.left - box.width / 2) / radius,
      im: (ev.clientY - box.top - box.height / 2) / radius,
    };
    const r = Math.sqrt(abs2(z));
    return r > 0.97 ? { re: (z.re * 0.97) / r, im: (z.im * 0.97) / r } : z;
  }

  private pick(at: C): number | undefined {
    const visible = this.screen.map((z, i) =>
      (this.scene.opacity[i] as number) > 0.5 ? z : { re: 9, im: 9 },
    );
    return nearest(visible, at, 0.05);
  }

  private listen(): void {
    let last: C | undefined;
    let held = -1;
    let travelled = 0;
    let speed: C = { re: 0, im: 0 };
    let when = 0;
    const { canvas } = this;
    canvas.addEventListener("pointerdown", (ev) => {
      // One finger or the main button drags; a second finger must not pull the disk to itself.
      if (!ev.isPrimary || ev.button !== 0) return;
      held = ev.pointerId;
      canvas.setPointerCapture(ev.pointerId);
      this.stop();
      last = this.toDisk(ev);
      travelled = 0;
      speed = { re: 0, im: 0 };
      canvas.classList.add("dragging");
    });
    canvas.addEventListener("pointermove", (ev) => {
      if (last && ev.pointerId !== held) return;
      const now = this.toDisk(ev);
      if (!last) {
        const hit = this.pick(now);
        canvas.classList.toggle("aimed", hit !== undefined);
        if (hit !== this.hovered) {
          this.hovered = hit;
          this.redraw();
        }
        return;
      }
      const step = dragTranslation(last, now);
      travelled += Math.hypot(now.re - last.re, now.im - last.im);
      last = now;
      if (travelled < 0.01) return;
      speed = { re: 0.6 * speed.re + 0.4 * step.re, im: 0.6 * speed.im + 0.4 * step.im };
      when = ev.timeStamp;
      this.setView(translate(this.view, step), false);
    });
    const release = (ev: PointerEvent) => {
      if (!last || ev.pointerId !== held) return;
      const at = last;
      last = undefined;
      canvas.classList.remove("dragging");
      if (travelled < 0.01) {
        const hit = ev.type === "pointerup" ? this.pick(at) : undefined;
        if (hit !== undefined) void this.flyTo(hit);
        else this.onMove(true);
        return;
      }
      if (
        ev.type === "pointerup" &&
        this.mayAnimate() &&
        ev.timeStamp - when < 60 &&
        Math.hypot(speed.re, speed.im) > 0.004
      )
        this.coast(speed);
      else this.onMove(true);
    };
    canvas.addEventListener("pointerup", release);
    canvas.addEventListener("pointercancel", release);
    canvas.addEventListener("pointerleave", () => {
      this.hovered = undefined;
      this.redraw();
    });
  }

  /** Keep moving after a quick release, with friction. */
  private coast(speed: C): void {
    const id = ++this.motion;
    let v = speed;
    const tick = () => {
      if (id !== this.motion) return;
      v = { re: v.re * 0.93, im: v.im * 0.93 };
      const done = Math.hypot(v.re, v.im) < 0.0008;
      this.setView(translate(this.view, v), done);
      if (!done) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  private draw(): void {
    const { canvas, ctx, scene } = this;
    const dpr = Math.min(3, window.devicePixelRatio || 1);
    this.size = canvas.clientWidth;
    const pixels = Math.round(this.size * dpr);
    if (canvas.width !== pixels || canvas.height !== pixels) {
      canvas.width = pixels;
      canvas.height = pixels;
    }
    const radius = this.size / 2 - 2;
    ctx.setTransform(dpr, 0, 0, dpr, pixels / 2, pixels / 2);
    ctx.clearRect(-this.size, -this.size, 2 * this.size, 2 * this.size);
    this.drawPaper(radius);
    this.screen = scene.position.map((z) => apply(this.view, z));
    ctx.save();
    ctx.beginPath();
    ctx.arc(0, 0, radius, 0, 2 * Math.PI);
    ctx.clip();
    this.drawEdges(radius);
    this.drawNodes(radius);
    ctx.restore();
    this.drawLabels(radius);
  }

  private drawPaper(radius: number): void {
    const { ctx } = this;
    const glow = ctx.createRadialGradient(0, 0, 0, 0, 0, radius);
    glow.addColorStop(0, "#ffffff");
    glow.addColorStop(0.75, "#fdfcf9");
    glow.addColorStop(1, "#efebe1");
    ctx.beginPath();
    ctx.arc(0, 0, radius, 0, 2 * Math.PI);
    ctx.fillStyle = glow;
    ctx.fill();
    ctx.strokeStyle = "#e6e2d8";
    ctx.lineWidth = 1;
    for (const d of RINGS) {
      ctx.beginPath();
      ctx.arc(0, 0, radius * Math.tanh(d / 2), 0, 2 * Math.PI);
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.arc(0, 0, radius, 0, 2 * Math.PI);
    ctx.strokeStyle = "#0e7490";
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }

  private drawEdges(radius: number): void {
    const { ctx, scene } = this;
    const lineage = new Set(scene.tree.path(this.selected));
    ctx.lineCap = "round";
    for (const { from, to: i, opacity: alpha } of scene.edges) {
      if (alpha <= 0) continue;
      const u = this.screen[from] as C;
      const v = this.screen[i] as C;
      const scale = Math.max(1 - abs2(u), 1 - abs2(v));
      const pixels = Math.hypot(u.re - v.re, u.im - v.im) * radius;
      if (pixels < 0.4) continue;
      const own = lineage.has(i) && scene.tree.parent[i] === from;
      ctx.globalAlpha = alpha * (own ? 1 : 0.35 + 0.45 * Math.sqrt(scale));
      ctx.strokeStyle = own ? INK : (scene.color[i] as string);
      ctx.lineWidth = (own ? 1.2 : 0.4) + (own ? 2 : 1.6) * scale;
      ctx.beginPath();
      const arc = geodesic(u, v);
      if (arc.kind === "line" || arc.r > 1e4) {
        ctx.moveTo(u.re * radius, u.im * radius);
        ctx.lineTo(v.re * radius, v.im * radius);
      } else {
        ctx.arc(arc.x * radius, arc.y * radius, arc.r * radius, arc.start, arc.end, arc.ccw);
      }
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  private drawNodes(radius: number): void {
    const { ctx, scene } = this;
    for (let i = this.screen.length - 1; i >= 0; i--) {
      const alpha = scene.opacity[i] as number;
      const z = this.screen[i] as C;
      const r = this.nodeRadius(i);
      if (alpha <= 0 || r < 0.35) continue;
      ctx.globalAlpha = alpha;
      ctx.beginPath();
      ctx.arc(z.re * radius, z.im * radius, r, 0, 2 * Math.PI);
      const group = (scene.tree.children[i] as number[]).length > 0;
      ctx.fillStyle = group ? "#fbfaf6" : (scene.color[i] as string);
      ctx.fill();
      if (group || i === this.selected) {
        ctx.strokeStyle = i === this.selected ? INK : (scene.color[i] as string);
        ctx.lineWidth = Math.min(2.5, 0.35 * r + 0.3);
        ctx.stroke();
      }
      if (scene.marked.has(i) && r > 1.2) {
        ctx.beginPath();
        ctx.arc(z.re * radius, z.im * radius, r + 3.5, 0, 2 * Math.PI);
        ctx.strokeStyle = INK;
        ctx.lineWidth = 1.2;
        ctx.setLineDash([2.5, 2.5]);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }
    ctx.globalAlpha = 1;
  }

  private nodeRadius(i: number): number {
    const scale = 1 - abs2(this.screen[i] as C);
    const weight = 1 + 0.16 * Math.log2(this.scene.tree.leaves[i] as number);
    return 5.5 * scale * weight * Math.min(1, this.size / 560 + 0.2);
  }

  /** Greedy labelling: the most important names first, each only where it covers no other name. */
  private drawLabels(radius: number): void {
    const { ctx, scene } = this;
    const lineage = new Set(scene.tree.path(this.selected));
    const order: { i: number; score: number }[] = [];
    this.screen.forEach((z, i) => {
      const scale = 1 - abs2(z);
      if ((scene.opacity[i] as number) < 0.4 || scale < 0.05) return;
      const special =
        i === this.selected || i === this.hovered ? 100 : lineage.has(i) || scene.marked.has(i) ? 1.6 : 1;
      order.push({ i, score: special * scale * (1 + 0.09 * Math.log2(scene.tree.leaves[i] as number)) });
    });
    order.sort((a, b) => b.score - a.score || a.i - b.i);
    const taken: { x0: number; y0: number; x1: number; y1: number }[] = [];
    ctx.textBaseline = "middle";
    ctx.lineJoin = "round";
    for (const { i } of order.slice(0, 400)) {
      const z = this.screen[i] as C;
      const scale = 1 - abs2(z);
      const special = i === this.selected || i === this.hovered;
      const group = (scene.tree.children[i] as number[]).length > 0;
      const px = Math.max(special ? 15 : 0, 9.5 + 7 * scale + (group ? 1 : 0));
      ctx.font = `${special ? "600 " : ""}${px.toFixed(1)}px ${FONT}`;
      const text = scene.tree.labels[i] as string;
      const width = ctx.measureText(text).width;
      const left = z.re < -0.05;
      const gap = this.nodeRadius(i) + 4;
      const x = z.re * radius + (left ? -gap - width : gap);
      const y = z.im * radius;
      const box = { x0: x - 2, y0: y - px * 0.55, x1: x + width + 2, y1: y + px * 0.55 };
      const half = this.size / 2;
      if (box.x0 < -half || box.x1 > half || box.y0 < -half || box.y1 > half) continue;
      if (!special && taken.some((t) => box.x0 < t.x1 && box.x1 > t.x0 && box.y0 < t.y1 && box.y1 > t.y0))
        continue;
      taken.push(box);
      ctx.globalAlpha = (scene.opacity[i] as number) * Math.min(1, 0.45 + scale);
      ctx.strokeStyle = "rgba(251, 250, 246, 0.9)";
      ctx.lineWidth = 3;
      ctx.strokeText(text, x, y);
      ctx.fillStyle = INK;
      ctx.fillText(text, x, y);
    }
    ctx.globalAlpha = 1;
  }

  /** World coordinates of the point now at the centre. */
  centre(): C {
    return applyInverse(this.view, { re: 0, im: 0 });
  }
}

function ease(t: number): number {
  return t < 0.5 ? 4 * t ** 3 : 1 - (2 - 2 * t) ** 3 / 2;
}
