import { readFileSync } from "node:fs";
import { expect, test } from "vitest";
import type { Frontier, Mbb, Report } from "../src/data";
import { METHODS, select, verdict } from "../src/results";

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

test("the continued-fraction verdict follows the counts", () => {
  const report = (wins: number): Report => ({
    fractions: [
      { format: "int8", cases: 10, matched: 9, wins, median_bits: 12.2, plain_bits: 8 },
      { format: "fp16", cases: 10, matched: 10, wins: 10, median_bits: 14.2, plain_bits: 8 },
    ],
  });
  expect(verdict(report(0))).toMatch(/^No\. .* 0 of 10 cases/);
  expect(verdict(report(3))).toMatch(/^Rarely\./);
  expect(verdict(report(9))).toMatch(/^Often\./);
});
