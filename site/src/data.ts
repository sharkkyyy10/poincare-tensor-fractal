export interface MbbPoint {
  budget: number;
  quality: number;
  ci_low: number;
  ci_high: number;
  n: number;
}

export interface MbbRun {
  method: string;
  points: MbbPoint[];
}

export interface Mbb {
  task: string;
  quality_metric: string;
  budget_unit: string;
  runs: MbbRun[];
  generated_by: string;
}

export async function getJson<T>(path: string): Promise<T> {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return (await res.json()) as T;
}
