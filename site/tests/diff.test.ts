import { describe, expect, it } from "vitest";
import { classify, frames, Morph } from "../src/disk/diff";
import { type C, distance } from "../src/disk/mobius";
import { ABSENT, type Version } from "../src/disk/tree";

//            0 root, 1 a, 2 b, 3 whale, 4 calf, 5 new, 6 old
const before: Version = {
  parent: [-1, 0, 0, 1, 3, ABSENT, 2],
  r: [0, 1, 1, 0.9, 0.7, 0, 0.6],
  theta: [0, -1, 1, 0.4, 0.2, 0, 0.3],
};
const after: Version = {
  parent: [-1, 0, 0, 2, 3, 2, ABSENT],
  r: [0, 1, 1, 1.3, 0.7, 0.8, 0],
  theta: [0, -1, 1, -0.5, 0.2, 0.6, 0],
};

describe("comparing two versions", () => {
  it("classifies every node", () => {
    expect(classify(before, after)).toEqual(["same", "same", "same", "moved", "carried", "added", "removed"]);
  });

  const morph = new Morph(before, after);

  it("keeps unchanged nodes still and moved branches rigid", () => {
    const start = morph.at(0);
    const end = morph.at(1);
    for (const t of [0, 0.2, 0.5, 0.9, 1]) {
      const { position } = morph.at(t);
      for (const i of [0, 1, 2]) expect(position[i]).toEqual(end.position[i]);
      expect(distance(position[3] as C, position[4] as C)).toBeCloseTo(0.7, 9);
      const [a, b] = [start.position[3] as C, end.position[3] as C];
      expect(distance(a, position[3] as C)).toBeCloseTo(t * distance(a, b), 9);
    }
  });

  it("starts and ends exactly at the two versions", () => {
    const shown = [morph.at(0).position, morph.at(1).position];
    [frames(before), frames(after)].forEach((wanted, version) => {
      wanted.forEach((frame, i) => {
        if (!frame) return;
        expect(shown[version]?.[i]?.re).toBeCloseTo(frame.z.re, 9);
        expect(shown[version]?.[i]?.im).toBeCloseTo(frame.z.im, 9);
      });
    });
  });

  it("fades what appears and disappears, with its edges", () => {
    const { opacity, edges } = morph.at(0.25);
    expect(opacity).toEqual([1, 1, 1, 1, 1, 0.25, 0.75]);
    expect(edges.filter((e) => e.to === 3)).toEqual([
      { from: 1, to: 3, opacity: 0.75 },
      { from: 2, to: 3, opacity: 0.25 },
    ]);
  });
});
