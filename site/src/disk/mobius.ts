/** Isometries of the Poincaré disk. Points are complex numbers inside the unit circle. */
export interface C {
  re: number;
  im: number;
}

export const ORIGIN: C = { re: 0, im: 0 };

export const abs2 = (z: C): number => z.re * z.re + z.im * z.im;
export const neg = (z: C): C => ({ re: -z.re, im: -z.im });
export const polar = (r: number, angle: number): C => ({ re: r * Math.cos(angle), im: r * Math.sin(angle) });

/** Möbius addition: the isometry that carries 0 to `a` without turning, applied to `z`. */
export function mobius(a: C, z: C): C {
  const nr = z.re + a.re;
  const ni = z.im + a.im;
  const dr = 1 + a.re * z.re + a.im * z.im;
  const di = a.re * z.im - a.im * z.re;
  const d = dr * dr + di * di;
  return { re: (nr * dr + ni * di) / d, im: (ni * dr - nr * di) / d };
}

/** Hyperbolic distance. */
export function distance(u: C, v: C): number {
  const gap = 2 * ((u.re - v.re) ** 2 + (u.im - v.im) ** 2);
  const x = gap / ((1 - abs2(u)) * (1 - abs2(v)));
  return Math.log1p(x + Math.sqrt(x * (x + 2)));
}

/** Point at fraction `t` of the geodesic from `u` to `v`. */
export function along(u: C, v: C, t: number): C {
  const w = mobius(neg(u), v);
  const r = Math.sqrt(abs2(w));
  if (r < 1e-300) return u;
  const s = Math.tanh(t * Math.atanh(Math.min(r, 1 - 1e-16))) / r;
  return mobius(u, { re: w.re * s, im: w.im * s });
}

/** The view: a turn by `turn` radians after the Möbius translation by `a`. */
export interface View {
  a: C;
  turn: number;
}

export const IDENTITY: View = { a: ORIGIN, turn: 0 };

export function apply(view: View, z: C): C {
  const w = mobius(view.a, z);
  const c = Math.cos(view.turn);
  const s = Math.sin(view.turn);
  return { re: c * w.re - s * w.im, im: s * w.re + c * w.im };
}

export function applyInverse(view: View, z: C): C {
  const c = Math.cos(view.turn);
  const s = Math.sin(view.turn);
  return mobius(neg(view.a), { re: c * z.re + s * z.im, im: c * z.im - s * z.re });
}

/** The view followed by a translation by `c` in view coordinates. */
export function translate(view: View, c: C): View {
  // Pull c back through the turn, then use mobius(b, mobius(a, z)) = turn * mobius(mobius(a, b), z).
  const cos = Math.cos(view.turn);
  const sin = Math.sin(view.turn);
  const b = { re: cos * c.re + sin * c.im, im: cos * c.im - sin * c.re };
  const { a } = view;
  const dr = 1 + a.re * b.re + a.im * b.im;
  const di = a.re * b.im - a.im * b.re; // dr + i di = 1 + b * conj(a)
  const turn = view.turn + 2 * Math.atan2(di, dr);
  const moved = mobius(a, b);
  const r = Math.sqrt(abs2(moved));
  const limit = 1 - 1e-12;
  const k = r > limit ? limit / r : 1;
  return { a: { re: moved.re * k, im: moved.im * k }, turn: Math.atan2(Math.sin(turn), Math.cos(turn)) };
}

/** The translation, without any turn, that carries `from` to `to`: what dragging should feel like. */
export function dragTranslation(from: C, to: C): C {
  const d = { re: to.re - from.re, im: to.im - from.im };
  const p = { re: from.re * to.re - from.im * to.im, im: from.re * to.im + from.im * to.re };
  const k = 1 - abs2(p);
  return { re: (d.re + p.re * d.re + p.im * d.im) / k, im: (d.im + p.im * d.re - p.re * d.im) / k };
}

/** The view, moved so that the point seen at `w` slides a fraction `t` of the way to the centre. */
export function glide(view: View, w: C, t: number): View {
  return translate(view, neg(along(ORIGIN, w, t)));
}

export type Arc =
  | { kind: "line" }
  | { kind: "arc"; x: number; y: number; r: number; start: number; end: number; ccw: boolean };

/** The geodesic between two points: a circle orthogonal to the rim, or a straight line through the centre. */
export function geodesic(u: C, v: C): Arc {
  const cross = u.re * v.im - u.im * v.re;
  if (Math.abs(cross) < 1e-7) return { kind: "line" };
  // The centre c solves 2 c·u = 1 + |u|² and 2 c·v = 1 + |v|².
  const p = (1 + abs2(u)) / 2;
  const q = (1 + abs2(v)) / 2;
  const x = (p * v.im - q * u.im) / cross;
  const y = (q * u.re - p * v.re) / cross;
  const start = Math.atan2(u.im - y, u.re - x);
  const end = Math.atan2(v.im - y, v.re - x);
  const sweep = Math.atan2(Math.sin(end - start), Math.cos(end - start));
  return { kind: "arc", x, y, r: Math.sqrt(Math.max(0, x * x + y * y - 1)), start, end, ccw: sweep < 0 };
}
