import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  abs2,
  along,
  apply,
  applyInverse,
  type C,
  distance,
  dragTranslation,
  geodesic,
  glide,
  IDENTITY,
  mobius,
  translate,
} from "../src/disk/mobius";
import { place } from "../src/disk/tree";

const vectors = JSON.parse(readFileSync(new URL("fixtures/mobius.json", import.meta.url), "utf8"));
const point = ([re, im]: [number, number]): C => ({ re, im });
const a: C[] = vectors.a.map(point);
const z: C[] = vectors.z.map(point);

function close(u: C, v: C, digits = 12): void {
  expect(u.re).toBeCloseTo(v.re, digits);
  expect(u.im).toBeCloseTo(v.im, digits);
}

describe("agreement with the Python implementation", () => {
  it("Möbius addition and distance match", () => {
    a.forEach((p, i) => {
      close(mobius(p, z[i] as C), point(vectors.mobius[i]));
      expect(distance(p, z[i] as C)).toBeCloseTo(vectors.distance[i], 9);
    });
  });

  it("tree placement matches", () => {
    const { parent, r, theta, x, y } = vectors.tree;
    place(parent, r, theta).forEach((p, i) => {
      close(p.z, { re: x[i], im: y[i] }, 11);
    });
  });
});

describe("views", () => {
  it("composes translations exactly like applying them one after the other", () => {
    let view = IDENTITY;
    let direct = z;
    for (const step of a.slice(0, 12)) {
      const c = { re: step.re * 0.6, im: step.im * 0.6 };
      view = translate(view, c);
      direct = direct.map((p) => mobius(c, p));
    }
    z.forEach((p, i) => {
      close(apply(view, p), direct[i] as C, 9);
    });
    z.forEach((p) => {
      close(applyInverse(view, apply(view, p)), p, 7);
    });
  });

  it("dragging carries the grabbed point to the pointer without turning the disk", () => {
    a.forEach((from, i) => {
      const to = z[i] as C;
      const c = dragTranslation(from, to);
      expect(abs2(c)).toBeLessThan(1);
      close(mobius(c, from), to, 9);
    });
  });

  it("gliding ends with the target in the centre", () => {
    const target = { re: 0.7, im: -0.5 };
    const start = translate(IDENTITY, { re: 0.2, im: 0.1 });
    const seen = apply(start, target);
    close(apply(glide(start, seen, 1), target), { re: 0, im: 0 }, 9);
    close(apply(glide(start, seen, 0), target), seen, 9);
  });
});

describe("geodesics", () => {
  it("are arcs that meet the rim at right angles", () => {
    a.forEach((u, i) => {
      const arc = geodesic(u, z[i] as C);
      if (arc.kind === "line") return;
      expect(arc.x ** 2 + arc.y ** 2).toBeCloseTo(1 + arc.r ** 2, 6);
      expect(Math.hypot(u.re - arc.x, u.im - arc.y) / arc.r).toBeCloseTo(1, 6);
    });
  });

  it("pass through the points in between", () => {
    const u = { re: 0.5, im: 0.1 };
    const v = { re: -0.2, im: 0.6 };
    const arc = geodesic(u, v);
    const middle = along(u, v, 0.5);
    expect(distance(u, middle)).toBeCloseTo(distance(middle, v), 10);
    if (arc.kind !== "arc") throw new Error("expected an arc");
    expect(Math.hypot(middle.re - arc.x, middle.im - arc.y)).toBeCloseTo(arc.r, 10);
  });

  it("are straight through the centre", () => {
    expect(geodesic({ re: 0.3, im: 0.3 }, { re: -0.1, im: -0.1 }).kind).toBe("line");
  });
});
