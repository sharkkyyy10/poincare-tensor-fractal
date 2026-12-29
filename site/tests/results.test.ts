import { readFileSync } from "node:fs";
import { expect, test } from "vitest";
import type { Frontier, Mbb } from "../src/data";
import { METHODS, select } from "../src/results";

const load = (name: string) => JSON.parse(readFileSync(`public/data/${name}.json`, "utf8"));

test("the chart's curves are the curves of the benchmark file", () => {
  const mbb: Mbb = load("mbb");
  const frontier: Frontier = load("frontier");
  expect(METHODS.map((m) => m.key)).toEqual(mbb.runs.map((r) => r.method));
  for (const [i, run] of mbb.runs.entries()) {
    const rows = select(frontier.rows, mbb.dataset, METHODS[i]?.wanted ?? {});
    expect(rows.map((r) => [r.bytes, r.map])).toEqual(run.points.map((p) => [p.budget, p.quality]));
  }
});
