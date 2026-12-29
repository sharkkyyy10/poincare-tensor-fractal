import { abs2, type C, mobius, ORIGIN, polar } from "./mobius";

export const ABSENT = -2;

/** One version of the tree over the shared label list; `parent` is ABSENT for missing nodes. */
export interface Version {
  parent: number[];
  r: number[];
  theta: number[];
}

/** `disk.json`: two versions of a tree over one list of labels, as frames relative to the parent. */
export interface DiskData {
  labels: string[];
  now: Version & { dataset: string; quality: { map: number; tree_distortion: number } };
  past: Version & { dataset: string };
}

/** Present nodes, parents first. */
export function topDown(parent: number[]): number[] {
  const kids = new Map<number, number[]>();
  parent.forEach((p, i) => {
    if (p === ABSENT) return;
    const list = kids.get(p);
    if (list) list.push(i);
    else kids.set(p, [i]);
  });
  const order = [...(kids.get(-1) ?? [])];
  for (const node of order) order.push(...(kids.get(node) ?? []));
  return order;
}

/** A place in the disk with a forward direction: the isometry "turn by `heading`, then carry 0 to `z`". */
export interface Frame {
  z: C;
  heading: number;
}

export const HOME: Frame = { z: ORIGIN, heading: 0 };

/** Go to `w`, given in the frame's own coordinates, then turn by `turn`. */
export function advance(from: Frame, w: C, turn: number): Frame {
  const cos = Math.cos(from.heading);
  const sin = Math.sin(from.heading);
  const step = { re: cos * w.re - sin * w.im, im: sin * w.re + cos * w.im };
  // Two translations compose to a translation and a turn by twice the phase of 1 + z * conj(step).
  const re = 1 + from.z.re * step.re + from.z.im * step.im;
  const im = from.z.im * step.re - from.z.re * step.im;
  return { z: mobius(from.z, step), heading: from.heading + turn + 2 * Math.atan2(im, re) };
}

/** The frame of a child at distance `r` in direction `theta`; its forward axis continues the edge. */
export const child = (from: Frame, r: number, theta: number): Frame =>
  advance(from, polar(Math.tanh(r / 2), theta), theta);

/** Frames of all nodes seen from the root. Matches `ptf.disk.place`. */
export function place(parent: number[], r: number[], theta: number[]): Frame[] {
  const out: Frame[] = [HOME];
  for (let i = 1; i < parent.length; i++) {
    out.push(child(out[parent[i] as number] as Frame, r[i] as number, theta[i] as number));
  }
  return out;
}

export class Tree {
  readonly children: number[][];
  readonly leaves: number[];
  readonly depth: number[];

  constructor(
    readonly labels: string[],
    readonly parent: number[],
  ) {
    this.children = labels.map(() => []);
    this.leaves = labels.map(() => 0);
    this.depth = labels.map(() => 0);
    const order = topDown(parent);
    for (const i of order) {
      const p = parent[i] as number;
      if (p < 0) continue;
      this.children[p]?.push(i);
      this.depth[i] = (this.depth[p] as number) + 1;
    }
    for (const i of order.reverse()) {
      const p = parent[i] as number;
      this.leaves[i] = Math.max(1, this.leaves[i] as number);
      if (p >= 0) (this.leaves[p] as number) += this.leaves[i] as number;
    }
  }

  has(node: number): boolean {
    return this.parent[node] !== ABSENT;
  }

  /** From the root down to the node itself. */
  path(node: number): number[] {
    const out = [];
    for (let i = node; i >= 0; i = this.parent[i] as number) out.push(i);
    return out.reverse();
  }

  /** Best match for a typed name: exact, then prefix, then word prefix, then substring. */
  find(query: string): number | undefined {
    const q = fold(query);
    if (!q) return undefined;
    let best: number | undefined;
    let score = 4;
    this.labels.forEach((label, i) => {
      const name = fold(label);
      const s =
        name === q ? 0 : name.startsWith(q) ? 1 : name.includes(` ${q}`) ? 2 : name.includes(q) ? 3 : 4;
      if (s < score) {
        score = s;
        best = i;
      }
    });
    return best;
  }
}

/** Lower case without accents, so that "takahe" finds "Takahē". */
export function fold(text: string): string {
  return text.normalize("NFD").replace(/\p{M}/gu, "").toLowerCase().trim();
}

export function nearest(points: C[], to: C, within: number): number | undefined {
  let best: number | undefined;
  let gap = within * within;
  points.forEach((z, i) => {
    const d = abs2({ re: z.re - to.re, im: z.im - to.im });
    if (d < gap) {
      gap = d;
      best = i;
    }
  });
  return best;
}
