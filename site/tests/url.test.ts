import { expect, it } from "vitest";
import { decode, encode, type LinkState } from "../src/disk/url";

it("restores every state exactly, bit for bit", () => {
  let seed = 42;
  const random = () => {
    seed = (seed * 1103515245 + 12345) % 2147483648;
    return seed / 2147483648;
  };
  const labels = ["Venus' flower basket", "Takahē", "Père David's deer", "a&b=c#d,e+f %"];
  for (let i = 0; i < 2000; i++) {
    const radius = 1 - 10 ** (-12 * random());
    const angle = 2 * Math.PI * random();
    const state: LinkState = {
      view: { a: { re: radius * Math.cos(angle), im: radius * Math.sin(angle) }, turn: angle - Math.PI },
      node: labels[i % labels.length] as string,
      time: i % 3 === 0 ? i % 2 : random(),
    };
    expect(decode(encode(state))).toEqual(state);
  }
  const tiny: LinkState = { view: { a: { re: 1e-300, im: -0 }, turn: -5e-324 }, node: "x", time: 0 };
  expect(decode(encode(tiny))).toEqual(tiny);
});

it("rejects damaged links", () => {
  for (const bad of [
    "",
    "#",
    "#n=Lion",
    "#n=Lion&a=0.1&r=0&t=1",
    "#n=Lion&a=1,0&r=0&t=1",
    "#n=Lion&a=0,0&r=NaN&t=1",
    "#n=Lion&a=0,0&r=0&t=2",
    "#n=&a=0,0&r=0&t=1",
    "#n=Lion&a=0,0,0&r=0&t=1",
    "#n=Lion&a=0x1,0&r=0&t=1",
  ]) {
    expect(decode(bad)).toBeUndefined();
  }
});

it("carries a tree of the reader's own", () => {
  const state: LinkState = { view: { a: { re: 0.5, im: 0 }, turn: 0 }, node: "12", time: 1, tree: "abc_-9" };
  expect(decode(encode(state))).toEqual(state);
});
