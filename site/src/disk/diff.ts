import { along, type C, mobius, neg, ORIGIN } from "./mobius";
import { ABSENT, advance, child, type Frame, HOME, topDown, type Version } from "./tree";

export type Status = "same" | "added" | "removed" | "moved" | "carried";

export function classify(before: Version, after: Version): Status[] {
  const out: Status[] = before.parent.map(() => "removed");
  for (const i of topDown(after.parent)) {
    const p = after.parent[i] as number;
    if (before.parent[i] === ABSENT) out[i] = "added";
    else if (before.parent[i] !== p) out[i] = "moved";
    else out[i] = p < 0 || out[p] === "same" ? "same" : "carried";
  }
  return out;
}

export function frames(version: Version): (Frame | undefined)[] {
  const out: (Frame | undefined)[] = version.parent.map(() => undefined);
  for (const i of topDown(version.parent)) {
    const p = version.parent[i] as number;
    out[i] = p < 0 ? HOME : child(out[p] as Frame, version.r[i] as number, version.theta[i] as number);
  }
  return out;
}

const wrap = (angle: number): number => Math.atan2(Math.sin(angle), Math.cos(angle));

/** The frame at fraction `t` of the way: along the geodesic, turning evenly. */
export function between(from: Frame, to: Frame, t: number): Frame {
  if (t <= 0) return from;
  if (t >= 1) return to;
  // Express the target in the coordinates of `from`.
  const w = mobius(neg(from.z), to.z);
  const cos = Math.cos(from.heading);
  const sin = Math.sin(from.heading);
  const local: C = { re: cos * w.re + sin * w.im, im: cos * w.im - sin * w.re };
  const turn = wrap(to.heading - advance(from, local, 0).heading);
  return advance(from, along(ORIGIN, local, t), t * turn);
}

export interface Blend {
  position: C[];
  opacity: number[];
  edges: { from: number; to: number; opacity: number }[];
}

/** Both versions and everything in between. Moved branches fly as rigid pieces. */
export class Morph {
  readonly status: Status[];
  private readonly old: (Frame | undefined)[];
  private readonly now: (Frame | undefined)[];
  private readonly order: number[];

  constructor(
    readonly before: Version,
    readonly after: Version,
  ) {
    this.status = classify(before, after);
    this.old = frames(before);
    this.now = frames(after);
    this.order = topDown(after.parent);
  }

  at(t: number): Blend {
    const { before, after, status, old, now } = this;
    const state: (Frame | undefined)[] = status.map(() => undefined);
    for (const i of this.order) {
      const p = after.parent[i] as number;
      const s = status[i];
      if (s === "moved") state[i] = between(old[i] as Frame, now[i] as Frame, t);
      else if (s === "same") state[i] = now[i];
      else state[i] = child(state[p] as Frame, after.r[i] as number, after.theta[i] as number);
    }
    const edges: Blend["edges"] = [];
    status.forEach((s, i) => {
      if (s === "removed") state[i] = old[i];
      const a = before.parent[i] as number;
      const b = after.parent[i] as number;
      if (a === b) {
        if (b >= 0) edges.push({ from: b, to: i, opacity: 1 });
        return;
      }
      if (a >= 0 && t < 1) edges.push({ from: a, to: i, opacity: 1 - t });
      if (b >= 0 && t > 0) edges.push({ from: b, to: i, opacity: t });
    });
    return {
      position: state.map((f) => (f as Frame).z),
      opacity: status.map((s) => (s === "added" ? t : s === "removed" ? 1 - t : 1)),
      edges,
    };
  }
}
