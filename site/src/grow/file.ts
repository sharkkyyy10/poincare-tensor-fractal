import { DIM, digest, grow, SEED, STEPS } from "./grow";

/** The grown `.ptf` file of `ptf.grow`: a short header, then the bare tree in two bits per node. */
export interface Seedling {
  dataset: string;
  dim: number;
  steps: number;
  seed: number;
  /** The first eight bytes of the table's SHA-256, as hex. */
  check: string;
  parent: number[];
}

const MAGIC = [0x50, 0x54, 0x46, 0x47];
const HEADER = 29;
const MAX_NODES = 100_000;
const MAX_PAIRS = 4_000_000;

/** Balanced parentheses, as `ptf.succinct.encode` writes them. Ids must be depth-first. */
export function encodeTree(parent: number[]): Uint8Array {
  const n = parent.length;
  const out = new Uint8Array(4 + Math.ceil((2 * n) / 8));
  new DataView(out.buffer).setUint32(0, n, true);
  const stack: number[] = [];
  let at = 0;
  parent.forEach((up, node) => {
    while (stack.length && stack[stack.length - 1] !== up) {
      stack.pop();
      at++;
    }
    stack.push(node);
    out[4 + (at >> 3)] = (out[4 + (at >> 3)] as number) | (0x80 >> (at & 7));
    at++;
  });
  return out;
}

/** The parent array, or an error for anything that is not one complete tree. */
export function decodeTree(data: Uint8Array): number[] {
  const bad = (why: string) => new Error(`Not a tree: ${why}.`);
  if (data.length < 5) throw bad("too short");
  const n = new DataView(data.buffer, data.byteOffset).getUint32(0, true);
  if (n < 1 || n > MAX_NODES || data.length !== 4 + Math.ceil((2 * n) / 8)) throw bad("wrong length");
  const parent: number[] = [];
  const stack: number[] = [];
  const bit = (at: number) => ((data[4 + (at >> 3)] as number) >> (7 - (at & 7))) & 1;
  for (let at = 0; at < 2 * n; at++) {
    if (bit(at)) {
      if (parent.length && !stack.length) throw bad("more than one root");
      parent.push(stack[stack.length - 1] ?? -1);
      stack.push(parent.length - 1);
    } else if (stack.pop() === undefined) throw bad("a branch closes before it opens");
  }
  for (let at = 2 * n; at < 8 * (data.length - 4); at++) if (bit(at)) throw bad("stray bits at the end");
  if (stack.length || parent.length !== n) throw bad("a branch never closes");
  return parent;
}

const hex = (bytes: Uint8Array): string => Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");

export function pack(seedling: Seedling, fingerprint = "0".repeat(16)): Uint8Array<ArrayBuffer> {
  const name = new TextEncoder().encode(seedling.dataset);
  if (name.length > 255) throw new Error("The name is too long.");
  const tree = encodeTree(seedling.parent);
  const out = new Uint8Array(HEADER + name.length + tree.length);
  const view = new DataView(out.buffer);
  out.set(MAGIC);
  out[4] = 1;
  out[5] = seedling.dim;
  view.setUint16(6, seedling.steps, true);
  view.setUint32(8, seedling.seed, true);
  [seedling.check, fingerprint].forEach((text, i) => {
    for (let b = 0; b < 8; b++) out[12 + 8 * i + b] = Number.parseInt(text.slice(2 * b, 2 * b + 2), 16);
  });
  out[28] = name.length;
  out.set(name, HEADER);
  out.set(tree, HEADER + name.length);
  return out;
}

export function unpack(data: Uint8Array): Seedling {
  if (data.length < HEADER || MAGIC.some((b, i) => data[i] !== b) || data[4] !== 1) {
    throw new Error("Not a grown .ptf file.");
  }
  const view = new DataView(data.buffer, data.byteOffset);
  const start = HEADER + (data[28] as number);
  const parent = decodeTree(data.slice(start));
  const dim = data[5] as number;
  const steps = view.getUint16(6, true);
  let pairs = 0;
  const depth = parent.map(() => 0);
  parent.forEach((p, i) => {
    if (p >= 0) depth[i] = (depth[p] as number) + 1;
    pairs += depth[i] as number;
  });
  if (dim < 1 || dim > 64 || steps > 10_000 || pairs > MAX_PAIRS)
    throw new Error("This file asks for too much.");
  const dataset = new TextDecoder("utf-8", { fatal: true }).decode(data.slice(HEADER, start));
  if (/\p{C}/u.test(dataset)) throw new Error("This file has an unprintable name.");
  return {
    dataset,
    dim,
    steps,
    seed: view.getUint32(8, true),
    check: hex(data.slice(12, 20)),
    parent,
  };
}

/** Grow a tree to the end and describe the result as a file. For tests and small trees. */
export async function seedling(dataset: string, parent: number[], steps = STEPS): Promise<Seedling> {
  let points = new Float64Array();
  for (const state of grow(parent, DIM, steps, SEED, steps)) points = state.points as typeof points;
  const check = (await digest(points)).slice(0, 16);
  return { dataset, dim: DIM, steps, seed: SEED, check, parent };
}
