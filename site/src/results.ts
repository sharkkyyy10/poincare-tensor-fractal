import { type ChartPoint, lineChart, type Series, table } from "./chart";
import type { Frontier, Mbb, Report, Row } from "./data";

interface Method {
  key: string;
  name: string;
  color: string;
  wanted: Partial<Row>;
}

/** Fixed order and colours: a method keeps its colour in every chart. Mirrors `ptf.bench.curves`. */
export const METHODS: Method[] = [
  {
    key: "ours",
    name: "Hyperbolic train, tuned",
    color: "#0891b2",
    wanted: { kind: "tt", geometry: "poincare", dim: 10, format: "int8" },
  },
  { key: "ours:grown", name: "Grown from the tree", color: "#4c9a2a", wanted: { kind: "grown" } },
  {
    key: "baseline:tt_svd",
    name: "Hyperbolic train, TT-SVD only",
    color: "#d9622b",
    wanted: { kind: "tt_svd", geometry: "poincare", dim: 10, format: "int8" },
  },
  {
    key: "baseline:euclid_tt",
    name: "Euclidean train, tuned",
    color: "#6d4fc4",
    wanted: { kind: "tt", geometry: "euclidean", dim: 20, format: "int8" },
  },
  {
    key: "baseline:poincare_table",
    name: "Hyperbolic table, tuned",
    color: "#b98500",
    wanted: { kind: "table_tuned", geometry: "poincare", format: "int8" },
  },
  {
    key: "baseline:euclid_table",
    name: "Euclidean table, tuned",
    color: "#c2407a",
    wanted: { kind: "table_tuned", geometry: "euclidean", format: "int8" },
  },
  {
    key: "baseline:parentheses",
    name: "The bare tree, 2 bits per node",
    color: "#1f2328",
    wanted: { kind: "parentheses" },
  },
];

export function select(rows: Row[], dataset: string, wanted: Partial<Row>): Row[] {
  return rows
    .filter((r) => r.dataset === dataset && Object.entries(wanted).every(([k, v]) => r[k as keyof Row] === v))
    .sort((a, b) => a.bytes - b.bytes);
}

const bytes = (v: number): string => (v < 1000 ? `${v} B` : `${(v / 1000).toFixed(v < 9950 ? 1 : 0)} kB`);

function describe(r: Row): string {
  const shape =
    r.rank > 0 ? `rank ${r.rank}, dim ${r.dim}` : r.dim > 0 ? `dim ${r.dim}` : `${r.values} nodes`;
  return `${r.bytes.toLocaleString("en")} bytes, ${shape}`;
}

const point = (r: Row, x: number, what: string): ChartPoint => ({
  x,
  y: r.map,
  lo: r.ci_low,
  hi: r.ci_high,
  what,
});

function powers(values: number[]): number[] {
  const low = Math.floor(Math.log2(Math.min(...values)));
  const high = Math.ceil(Math.log2(Math.max(...values)));
  return Array.from({ length: high - low + 1 }, (_, i) => 2 ** (low + i));
}

/** Size against MAP on one dataset. */
export function sizeChart(host: HTMLElement, tableHost: HTMLElement, data: Frontier, dataset: string): void {
  const series: Series[] = METHODS.map((m) => ({
    name: m.name,
    color: m.color,
    shape: m.key === "baseline:parentheses" || m.key === "ours:grown" ? "diamond" : "dot",
    points: select(data.rows, dataset, m.wanted).map((r) => point(r, r.bytes, describe(r))),
  }));
  lineChart(host, {
    title: `Mean average precision against stored bytes, ${dataset}`,
    xLabel: "Stored size (bytes, log scale)",
    yLabel: "MAP",
    xTicks: powers(series.flatMap((s) => s.points.map((p) => p.x))),
    xFormat: (v) => (v >= 1024 ? `${v / 1024}k` : String(v)),
    log: true,
    series,
    note: `Source: results/frontier.json (${data.generated_by}). Whole files, int8 values, three training seeds; bands are bootstrap 95% intervals over nodes. Labels are not counted for any method.`,
  });
  table(
    tableHost,
    `Every point of the chart (${dataset})`,
    ["Method", "Setting", "Size", "MAP", "95% interval", "Tree distortion"],
    METHODS.flatMap((m) =>
      select(data.rows, dataset, m.wanted).map((r) => [
        m.name,
        r.rank > 0 ? `rank ${r.rank}` : r.dim > 0 ? `dim ${r.dim}` : "lossless",
        bytes(r.bytes),
        r.map.toFixed(3),
        `${r.ci_low.toFixed(3)} to ${r.ci_high.toFixed(3)}`,
        r.tree_distortion === null ? "n/a" : r.tree_distortion.toFixed(3),
      ]),
    ),
  );
}

/** Bits per core value against MAP: continued fractions beside ordinary formats. */
export function fractionChart(host: HTMLElement, data: Frontier, dataset: string, rank: number): void {
  const cores = select(data.rows, dataset, { kind: "tt", geometry: "poincare", dim: 10, rank });
  const pick = (test: (f: string) => boolean) =>
    cores
      .filter((r) => test(r.format))
      .sort((a, b) => a.bits_per_value - b.bits_per_value)
      .map((r) => point(r, r.bits_per_value, `${r.format}: ${r.bits_per_value.toFixed(1)} bits per value`));
  const plain = pick((f) => f.startsWith("int") || f === "fp16");
  const coded = pick((f) => f.startsWith("cf")).filter((p) => p.x >= 4);
  const last = Math.ceil(Math.max(...[...plain, ...coded].map((p) => p.x)) / 2) * 2;
  lineChart(host, {
    title: "Mean average precision against bits per stored value",
    xLabel: "Bits per core value",
    yLabel: "MAP",
    xTicks: Array.from({ length: last / 2 - 1 }, (_, i) => 4 + 2 * i),
    xFormat: String,
    log: false,
    series: [
      {
        name: "Plain integers and fp16",
        color: "#0891b2",
        points: plain,
      },
      {
        name: "Continued fractions",
        color: "#d9622b",
        points: coded,
      },
    ],
    note: `Source: results/frontier.json. The same tuned rank-${rank} cores of the ${dataset} hierarchy, stored in different number formats.`,
  });
}

/** The headline numbers, read from the committed results so that text and data cannot drift apart. */
export function summary(host: HTMLElement, mbb: Mbb, data: Frontier): void {
  const at = (wanted: Partial<Row>) => select(data.rows, mbb.dataset, wanted)[0];
  const grown = at({ kind: "grown" });
  const ours = at({ kind: "tt", geometry: "poincare", dim: 10, rank: 16, format: "int8" });
  const wide = at({ kind: "table_tuned", geometry: "poincare", dim: 10, format: "int8" });
  const flat = at({ kind: "tt", geometry: "euclidean", dim: 20, rank: 16, format: "int8" });
  const tree = at({ kind: "parentheses" });
  if (!grown || !ours || !wide || !flat || !tree) return;
  const size = (r: Row) => `${r.bytes.toLocaleString("en")} bytes`;
  host.textContent =
    `On the animal taxonomy, vectors grown from a file of ${size(grown)} reach MAP ${grown.map.toFixed(3)}. ` +
    `A tensor train that stores its numbers reaches ${ours.map.toFixed(3)} in ${size(ours)}, and a plain ` +
    `hyperbolic table ${wide.map.toFixed(3)} in ${size(wide)}. In flat space the train stops at ${flat.map.toFixed(3)}. ` +
    `The bare tree answers ancestor queries perfectly in ${size(tree)}, but it is not a table of vectors.`;
}

/** The measured answer to the continued-fraction question. */
export function verdict(report: Report): string {
  const integers = report.fractions.filter((f) => f.format.startsWith("int"));
  const wins = integers.reduce((sum, f) => sum + f.wins, 0);
  const cases = integers.reduce((sum, f) => sum + f.cases, 0);
  const int8 = report.fractions.find((f) => f.format === "int8");
  const half = report.fractions.find((f) => f.format === "fp16");
  if (!int8 || !half) return "";
  const bits = (f: { median_bits: number | null }) =>
    f.median_bits === null ? "never matched it" : `needed a median of ${f.median_bits} bits per value`;
  return (
    `${wins === 0 ? "No." : wins < cases / 2 ? "Rarely." : "Often."} Continued fractions matched a plain integer format with fewer bits in ` +
    `${wins} of ${cases} cases. Against int8 they ${bits(int8)}. They use fewer bits than fp16 in ${half.wins} of ` +
    `${half.cases} cases, but plain integers match fp16 with a median of ${half.plain_bits} bits. Theory agrees: for a typical number, ` +
    "each quotient costs about as many bits as the precision it adds, so there is nothing to gain."
  );
}
