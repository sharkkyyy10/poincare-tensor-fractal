import { type C, mobius, ORIGIN, polar } from "./mobius";
import type { Version } from "./tree";

/** The browser's own copy of `ptf.disk.frames`, for trees that the reader brings. Ids must be depth-first. */

const CLEARANCE = Math.sinh(0.22);
const SHORTEST_EDGE = 0.55;
const LONGEST_EDGE = 30;
/** Beyond this hyperbolic distance from the root, doubles can no longer tell neighbours apart. */
const REACH = 32;

/** Shortest edge at which a subtree, given in its root's own frame, fits inside a wedge of this angle. */
function edgeLength(points: C[], angle: number): number {
  const half = Math.min(angle / 2, Math.PI / 2 - 1e-6);
  const fits = (r: number): boolean => {
    const a = { re: Math.tanh(r / 2), im: 0 };
    return points.every((z) => {
      const seen = mobius(a, z);
      const distance = 2 * Math.atanh(Math.min(Math.hypot(seen.re, seen.im), 1 - 1e-16));
      const spread = Math.asin(Math.min(1, CLEARANCE / Math.max(Math.sinh(distance), 1e-300)));
      return Math.abs(Math.atan2(seen.im, seen.re)) + spread <= half;
    });
  };
  let low = SHORTEST_EDGE;
  let high = LONGEST_EDGE;
  if (fits(low)) return low;
  while (high - low > 1e-4) {
    const middle = (low + high) / 2;
    if (fits(middle)) high = middle;
    else low = middle;
  }
  return high;
}

export function layout(parent: number[]): Version {
  const n = parent.length;
  const children: number[][] = parent.map(() => []);
  parent.forEach((p, i) => {
    if (p >= 0) children[p]?.push(i);
  });
  const leaves = parent.map(() => 0);
  const r = parent.map(() => 0);
  const theta = parent.map(() => 0);
  const below: C[][] = parent.map(() => [ORIGIN]);
  for (let node = n - 1; node >= 0; node--) {
    const kids = children[node] as number[];
    leaves[node] = kids.reduce((sum, k) => sum + (leaves[k] as number), 0) || 1;
    if (!kids.length) continue;
    const share = kids.map((k) => Math.sqrt(leaves[k] as number) + 0.5);
    const total = share.reduce((sum, s) => sum + s, 0);
    const fan = node ? Math.PI : 2 * Math.PI;
    let start = -fan / 2;
    const all: C[] = [ORIGIN];
    kids.forEach((k, i) => {
      const angle = ((share[i] as number) * fan) / total;
      const inner = below[k] as C[];
      const edge = edgeLength(inner, angle);
      r[k] = edge;
      theta[k] = start + angle / 2;
      const a = { re: Math.tanh(edge / 2), im: 0 };
      const turn = polar(1, theta[k] as number);
      for (const z of inner) {
        const w = mobius(a, z);
        all.push({ re: w.re * turn.re - w.im * turn.im, im: w.re * turn.im + w.im * turn.re });
      }
      below[k] = [];
      start += angle;
    });
    below[node] = all;
  }
  const reach = parent.map(() => 0);
  parent.forEach((p, i) => {
    if (p < 0) return;
    reach[i] = (reach[p] as number) + (r[i] as number);
    if ((reach[i] as number) > REACH) throw new Error("This tree is too deep and too wide to draw exactly.");
  });
  return { parent, r, theta };
}
