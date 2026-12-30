import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { layout } from "../src/disk/layout";
import { decodeTree, encodeTree, pack, seedling, unpack } from "../src/grow/file";
import { DIM, digest, grow, precision, SEED, sprout } from "../src/grow/grow";
import { fromLink, LIMITS, parse, toLink } from "../src/grow/outline";

const vectors = JSON.parse(readFileSync(new URL("fixtures/mobius.json", import.meta.url), "utf8"));
const animals = new Uint8Array(readFileSync("public/data/animals.ptf"));
const hex = (bytes: Uint8Array) => Buffer.from(bytes).toString("hex");

describe("growing gives the bits that Python gives", () => {
  const { parent, steps, sprout: seed, digest: grown, map, file } = vectors.grown;

  it("for the seedling, a short run and the whole file", async () => {
    expect(await digest(sprout(parent, DIM, SEED))).toBe(seed);
    let last = new Float64Array();
    for (const state of grow(parent, DIM, steps)) last = state.points as typeof last;
    expect(await digest(last)).toBe(grown);
    expect(precision(parent, last)).toBeCloseTo(map, 9);
    expect(hex(pack(await seedling("own", parent, steps)))).toBe(file);
  });

  it("for all 2,104 animals", async () => {
    const seed = unpack(animals);
    const result = await seedling(seed.dataset, seed.parent, seed.steps);
    expect(result.check).toBe(seed.check);
  }, 60_000);
});

describe("precision", () => {
  it("is 1 when every ancestor comes first and drops with ties", () => {
    const chain = [-1, 0, 1];
    expect(precision(chain, Float64Array.of(0, 0.1, 0.9), 1)).toBe(1);
    // Node 1 has its ancestor and its child at the same place: the ancestor gets the worse rank.
    expect(precision([-1, 0, 0], Float64Array.of(0.1, 0.5, 0.1), 1)).toBeCloseTo((0.5 + 1) / 2);
    expect(precision([-1], Float64Array.of(0), 1)).toBe(1);
  });
});

describe("files", () => {
  it("round-trip trees and reject broken ones", () => {
    for (const parent of [[-1], [-1, 0, 1, 1, 0], vectors.tree.parent]) {
      expect(decodeTree(encodeTree(parent))).toEqual(parent);
    }
    for (const bits of [0b01100000, 0b10010000, 0b11001000, 0b11100000, 0b10100000]) {
      expect(() => decodeTree(Uint8Array.of(2, 0, 0, 0, bits))).toThrow("Not a tree");
    }
  });

  it("survive any damage without a crash or a hang", () => {
    let word = 1;
    const next = (n: number) => {
      word = Math.imul(word, 48271) >>> 0;
      return word % n;
    };
    for (let i = 0; i < 2000; i++) {
      const data = animals.slice(0, next(4) ? animals.length : next(animals.length));
      if (data.length) data[next(Math.min(data.length, 60))] = next(256);
      try {
        expect(unpack(data).parent.length).toBeGreaterThan(0);
      } catch (error) {
        expect(error).toBeInstanceOf(Error);
      }
    }
  });
});

describe("outlines", () => {
  it("reads indented text, lists, `tree` output and paths", () => {
    const wanted = { labels: ["a", "b", "c", "d"], parent: [-1, 0, 1, 0] };
    expect(parse("a\n  b\n    c\n  d")).toEqual(wanted);
    expect(parse("- a\n\t- b\n\t\t- c\n\t- d\n")).toEqual(wanted);
    expect(parse("a\n├── b\n│   └── c\n└── d\n")).toEqual(wanted);
    expect(parse("a/b/c\na/d\n./a/b")).toEqual(wanted);
    expect(parse("x\ny\nz")).toEqual({ labels: ["All", "x", "y", "z"], parent: [-1, 0, 0, 0] });
  });

  it("explains what it refuses", () => {
    expect(() => parse("")).toThrow("at least three");
    expect(() => parse("a\n".repeat(LIMITS.nodes + 1))).toThrow("too large");
    expect(() => parse("x".repeat(LIMITS.characters + 1))).toThrow("too long");
    const deep = Array.from({ length: LIMITS.depth + 2 }, (_, i) => " ".repeat(i) + i).join("\n");
    expect(() => parse(deep)).toThrow("too deep");
  });

  it("travels in a link unchanged", async () => {
    const odd = parse("Zoé & <b>\n  - - dash\n  |pipe\n  a\tb\u0007c\n    雪豹\n    雪豹");
    const link = await toLink(odd);
    expect(link).toMatch(/^[\w-]+$/);
    expect(await fromLink(link)).toEqual(odd);
  });

  it("ignores broken links and refuses to unpack a bomb", async () => {
    expect(await fromLink("!!")).toBeUndefined();
    expect(await fromLink("abcd")).toBeUndefined();
    const zeros = new Blob([new Uint8Array(50_000_000)]).stream();
    const bomb = await new Response(zeros.pipeThrough(new CompressionStream("deflate-raw"))).bytes();
    expect(bomb.length).toBeLessThan(60_000);
    expect(await fromLink(Buffer.from(bomb).toString("base64url"))).toBeUndefined();
  });
});

describe("layout", () => {
  it("matches the Python construction", () => {
    for (const { parent, r, theta } of [vectors.tree, vectors.irregular]) {
      const mine = layout(parent);
      mine.r.forEach((v, i) => {
        expect(v).toBeCloseTo(r[i], 9);
        expect(mine.theta[i]).toBeCloseTo(theta[i], 9);
      });
    }
  });

  it("refuses trees that doubles cannot draw", () => {
    const comb = [-1];
    for (let level = 0, at = 0; level < 24; level++) {
      const next = comb.length;
      for (let i = 0; i < 100; i++) comb.push(at);
      at = next + 99;
    }
    expect(() => layout(comb)).toThrow("too deep");
  });
});
