export interface MbbPoint {
  budget: number;
  quality: number;
  ci_low: number;
  ci_high: number;
  n: number;
}

export interface Mbb {
  dataset: string;
  runs: { method: string; points: MbbPoint[] }[];
  generated_by: string;
}

/** One measured configuration of `frontier.json`. */
export interface Row {
  dataset: string;
  kind:
    | "grown"
    | "table"
    | "table_tuned"
    | "table_grown"
    | "tt"
    | "tt_svd"
    | "tt_shuffled"
    | "tt_grown"
    | "parentheses"
    | "id_order";
  geometry: "poincare" | "euclidean" | "none";
  dim: number;
  rank: number;
  format: string;
  bytes: number;
  values: number;
  bits_per_value: number;
  map: number;
  ci_low: number;
  ci_high: number;
  tree_distortion: number | null;
}

export interface Frontier {
  generated_by: string;
  minutes: number;
  datasets: Record<string, { nodes: number; mean_depth: number; max_depth: number }>;
  rows: Row[];
}

/** Conclusions drawn by `ptf report`. */
export interface Report {
  fractions: {
    format: string;
    cases: number;
    matched: number;
    wins: number;
    median_bits: number | null;
    plain_bits: number;
  }[];
}

export async function getJson<T>(path: string): Promise<T> {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return (await res.json()) as T;
}
