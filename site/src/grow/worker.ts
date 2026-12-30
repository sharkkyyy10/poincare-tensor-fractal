import { digest, grow, precision } from "./grow";

export interface Job {
  parent: number[];
  dim: number;
  steps: number;
  seed: number;
}

export type News =
  | { kind: "progress"; step: number; map: number }
  | { kind: "done"; map: number; digest: string; milliseconds: number };

/** Score at most this many nodes while growing; the final score uses all of them. */
const SAMPLE = 300;

self.onmessage = async (ev: MessageEvent<Job>) => {
  const { parent, dim, steps, seed } = ev.data;
  const tell = (news: News) => self.postMessage(news);
  const stride = Math.ceil(parent.length / SAMPLE);
  let points = new Float64Array();
  let spent = 0;
  let mark = performance.now();
  for (const state of grow(parent, dim, steps, seed, 50)) {
    spent += performance.now() - mark;
    points = state.points as typeof points;
    tell({ kind: "progress", step: state.step, map: precision(parent, points, dim, stride) });
    mark = performance.now();
  }
  tell({
    kind: "done",
    map: precision(parent, points, dim),
    digest: await digest(points),
    milliseconds: spent,
  });
};
