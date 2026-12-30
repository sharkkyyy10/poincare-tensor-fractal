/**
 * Grow an embedding from a tree. The same steps, in the same order, as `src/ptf/grow.py`: only + - * / and square
 * roots, which IEEE 754 defines to the last bit, so both languages produce identical tables.
 */

export const DIM = 10;
export const STEPS = 1500;
export const SEED = 1234;

const BATCH = 512;
const WIDTH = 21;
const SHRINK = 0.55;
const TURN = 0.5;
const RATE = 0.05;
const LAST_RATE = 0.02;
const MOMENTUM = 0.9;
const SCALE_MEMORY = 0.999;
const RIM = 1 - 1e-7;

function mix(word: number): number {
  let x = Math.imul(word ^ (word >>> 16), 0x21f0aaad);
  x = Math.imul(x ^ (x >>> 15), 0x735a2d97);
  return (x ^ (x >>> 15)) >>> 0;
}

const streamKey = (seed: number, stream: number): number => mix((Math.imul(stream, 0x9e3779b1) + seed) | 0);

/** Uniform number `index` of a stream, in [0, 1). */
const draw = (key: number, index: number): number => mix((index + key) | 0) / 4294967296;

/** The seedling, row by row: each child near its parent's direction and closer to the rim. */
export function sprout(parent: ArrayLike<number>, dim: number, seed: number): Float64Array {
  const n = parent.length;
  const key = streamKey(seed, 0);
  const direction = new Float64Array(n * dim);
  const gap = new Float64Array(n).fill(1);
  const out = new Float64Array(n * dim);
  for (let i = 1; i < n; i++) {
    const p = parent[i] as number;
    let length = 0;
    for (let k = 0; k < dim; k++) {
      const z = draw(key, i * dim + k) - 0.5;
      length += z * z;
    }
    const scale = (TURN * (gap[p] as number)) / Math.sqrt(length);
    length = 0;
    for (let k = 0; k < dim; k++) {
      const z = (direction[p * dim + k] as number) + (draw(key, i * dim + k) - 0.5) * scale;
      direction[i * dim + k] = z;
      length += z * z;
    }
    length = Math.sqrt(length);
    gap[i] = (gap[p] as number) * SHRINK;
    const radius = Math.min(1 - (gap[i] as number), RIM);
    for (let k = 0; k < dim; k++) {
      const at = i * dim + k;
      direction[at] = (direction[at] as number) / length;
      out[at] = (direction[at] as number) * radius;
    }
  }
  return out;
}

/** One past the last descendant of every node, for ids in depth-first order. */
export function ends(parent: ArrayLike<number>): Int32Array {
  const end = Int32Array.from(parent, (_, i) => i + 1);
  for (let i = parent.length - 1; i > 0; i--) {
    const p = parent[i] as number;
    end[p] = Math.max(end[p] as number, end[i] as number);
  }
  return end;
}

/**
 * Grow the table, `dim` numbers per node. Yields the step count and the live table every `every` steps, so that the
 * caller can draw it; the last value is the finished table.
 */
export function* grow(
  parent: ArrayLike<number>,
  dim = DIM,
  steps = STEPS,
  seed = SEED,
  every = 50,
): Generator<{ step: number; points: Float64Array }> {
  const n = parent.length;
  const points = sprout(parent, dim, seed);
  const end = ends(parent);
  const lower: number[] = [];
  const upper: number[] = [];
  for (let i = 0; i < n; i++) {
    for (let up = parent[i] as number; up >= 0; up = parent[up] as number) {
      lower.push(i);
      upper.push(up);
    }
  }
  yield { step: 0, points };
  if (lower.length === 0) return;
  const drift = new Float64Array(n * dim);
  const spread = new Float64Array(n);
  const room = new Float64Array(n);
  const gradient = new Float64Array(n * dim);
  const node = new Int32Array(BATCH);
  const other = new Int32Array(BATCH * WIDTH);
  const mine = new Float64Array(BATCH * dim);
  const theirs = new Float64Array(BATCH * WIDTH * dim);
  const x = new Float64Array(WIDTH);
  const root = new Float64Array(WIDTH);
  const weight = new Float64Array(WIDTH);
  let fadeDrift = 1;
  let fadeSpread = 1;
  for (let step = 0; step < steps; step++) {
    const key = streamKey(seed, step + 1);
    for (let i = 0; i < n; i++) {
      let sum = 0;
      for (let k = 0; k < dim; k++) {
        const v = points[i * dim + k] as number;
        sum += v * v;
      }
      room[i] = 1 - sum;
    }
    mine.fill(0);
    for (let b = 0; b < BATCH; b++) {
      const pick = Math.floor(draw(key, b * WIDTH) * lower.length);
      const u = lower[pick] as number;
      node[b] = u;
      const here = room[u] as number;
      let total = 0;
      for (let j = 0; j < WIDTH; j++) {
        const t = j === 0 ? (upper[pick] as number) : Math.floor(draw(key, b * WIDTH + j) * n);
        other[b * WIDTH + j] = t;
        let sum = 0;
        for (let k = 0; k < dim; k++) {
          const g = (points[u * dim + k] as number) - (points[t * dim + k] as number);
          sum += g * g;
        }
        const xj = (2 * sum) / (here * (room[t] as number));
        const rj = Math.sqrt(xj * (xj + 2));
        const related = j > 0 && t <= u && u < (end[t] as number);
        const w = related ? 0 : 1 / (1 + xj + rj);
        x[j] = xj;
        root[j] = rj;
        weight[j] = w;
        total += w;
      }
      let own = 0;
      for (let j = 0; j < WIDTH; j++) {
        const t = other[b * WIDTH + j] as number;
        const there = room[t] as number;
        let slope = -(weight[j] as number) / total;
        if (j === 0) slope += 1;
        slope /= Math.max(root[j] as number, 1e-9);
        const pull = (slope * 4) / (here * there);
        const stretch = slope * 2 * (x[j] as number);
        own += stretch;
        const outward = stretch / there;
        for (let k = 0; k < dim; k++) {
          const q = points[t * dim + k] as number;
          const force = pull * ((points[u * dim + k] as number) - q);
          mine[b * dim + k] = (mine[b * dim + k] as number) + force;
          theirs[(b * WIDTH + j) * dim + k] = outward * q - force;
        }
      }
      own /= here;
      for (let k = 0; k < dim; k++) {
        mine[b * dim + k] = (mine[b * dim + k] as number) + own * (points[u * dim + k] as number);
      }
    }
    // The order of these sums is part of the format: first every node's own share, then the others.
    gradient.fill(0);
    for (let b = 0; b < BATCH; b++) {
      const u = (node[b] as number) * dim;
      for (let k = 0; k < dim; k++) {
        gradient[u + k] = (gradient[u + k] as number) + (mine[b * dim + k] as number);
      }
    }
    for (let c = 0; c < BATCH * WIDTH; c++) {
      const t = (other[c] as number) * dim;
      for (let k = 0; k < dim; k++) {
        gradient[t + k] = (gradient[t + k] as number) + (theirs[c * dim + k] as number);
      }
    }
    fadeDrift *= MOMENTUM;
    fadeSpread *= SCALE_MEMORY;
    const rate = RATE * (1 - ((1 - LAST_RATE) * step) / steps);
    for (let i = 0; i < n; i++) {
      const half = (room[i] as number) / 2;
      let sum = 0;
      for (let k = 0; k < dim; k++) {
        const g = (gradient[i * dim + k] as number) * half;
        drift[i * dim + k] = MOMENTUM * (drift[i * dim + k] as number) + (1 - MOMENTUM) * g;
        sum += g * g;
      }
      spread[i] = SCALE_MEMORY * (spread[i] as number) + (1 - SCALE_MEMORY) * sum;
      const size = Math.sqrt((spread[i] as number) / (1 - fadeSpread)) + 1e-8;
      let length = 0;
      for (let k = 0; k < dim; k++) {
        const at = i * dim + k;
        const v = (points[at] as number) - ((drift[at] as number) / (1 - fadeDrift) / size) * rate * half;
        points[at] = v;
        length += v * v;
      }
      length = Math.sqrt(length);
      if (length > RIM) {
        for (let k = 0; k < dim; k++) points[i * dim + k] = ((points[i * dim + k] as number) / length) * RIM;
      }
    }
    if ((step + 1) % every === 0 || step + 1 === steps) yield { step: step + 1, points };
  }
}

/** SHA-256 of the table as little-endian doubles; equals `ptf.grow.digest`. */
export async function digest(points: Float64Array): Promise<string> {
  const view = new DataView(new ArrayBuffer(points.length * 8));
  points.forEach((v, i) => {
    view.setFloat64(i * 8, v, true);
  });
  const hash = await crypto.subtle.digest("SHA-256", view.buffer);
  return Array.from(new Uint8Array(hash), (b) => b.toString(16).padStart(2, "0")).join("");
}

/**
 * Mean average precision: do a node's ancestors come first when all others are ranked by distance? Ties count
 * against the embedding. `stride` scores every so-many-th node only, for a quick estimate.
 */
export function precision(parent: ArrayLike<number>, points: Float64Array, dim = DIM, stride = 1): number {
  const n = parent.length;
  const room = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let sum = 0;
    for (let k = 0; k < dim; k++) sum += (points[i * dim + k] as number) ** 2;
    room[i] = 1 - sum;
  }
  const near = new Float64Array(n);
  let total = 0;
  let scored = 0;
  for (let u = 1; u < n; u += stride) {
    for (let v = 0; v < n; v++) {
      let sum = 0;
      for (let k = 0; k < dim; k++) {
        const g = (points[u * dim + k] as number) - (points[v * dim + k] as number);
        sum += g * g;
      }
      // Grows with the distance, and is cheaper.
      near[v] = v === u ? Number.POSITIVE_INFINITY : sum / (room[v] as number);
    }
    const wanted: number[] = [];
    for (let a = parent[u] as number; a >= 0; a = parent[a] as number) wanted.push(near[a] as number);
    wanted.sort((a, b) => a - b);
    const count = new Int32Array(wanted.length);
    const last = wanted[wanted.length - 1] as number;
    for (let v = 0; v < n; v++) {
      const d = near[v] as number;
      if (d > last) continue;
      let slot = 0;
      while ((wanted[slot] as number) < d) slot++;
      count[slot] = (count[slot] as number) + 1;
    }
    let rank = 0;
    let sum = 0;
    count.forEach((c, slot) => {
      rank += c;
      let hits = slot + 1;
      while (hits < wanted.length && wanted[hits] === wanted[slot]) hits++;
      // Tied ancestors share the rank of the whole group; `count` holds the group in its first slot.
      sum += hits / rank;
    });
    total += sum / wanted.length;
    scored++;
  }
  return scored ? total / scored : 1;
}
