import { expect, it } from "vitest";
import { familyColors, OTHER } from "../src/disk/palette";
import { fold, Tree } from "../src/disk/tree";

const tree = new Tree(
  ["Animalia", "Aves", "Takahē", "Sand martin", "Martinet", "Porifera"],
  [-1, 0, 1, 1, 1, 0],
);

it("finds names by exact match, prefix, word and substring, ignoring accents", () => {
  expect(fold("Takahē")).toBe("takahe");
  expect(tree.find("takahe")).toBe(2);
  expect(tree.find("mart")).toBe(4);
  expect(tree.find("sand")).toBe(3);
  expect(tree.find("ifera")).toBe(5);
  expect(tree.find("unicorn")).toBeUndefined();
  expect(tree.find("  ")).toBeUndefined();
});

it("knows paths, depths and leaf counts", () => {
  expect(tree.path(2)).toEqual([0, 1, 2]);
  expect(tree.depth).toEqual([0, 1, 2, 2, 2, 1]);
  expect(tree.leaves).toEqual([4, 3, 1, 1, 1, 1]);
});

it("colours a family and everything below it", () => {
  const colors = familyColors(tree);
  expect(colors[0]).toBe(OTHER);
  expect(new Set(colors.slice(1, 5)).size).toBe(1);
  expect(colors[2]).not.toBe(OTHER);
});
