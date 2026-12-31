import { digest, grow, precision } from "./grow";

export interface Job {
  parent: number[];
  dim: number;
  steps: number;
  seed: number;
}

export type News =
  | { kind: "progress"; step: number; map: number }
  | { kind: "done"; map: number; digest: string; milliseconds: number }
  | { kind: "failed" };

/** Score at most this many nodes while growing; the final score uses all of them. */
const SAMPLE = 300;

const tell = (news: News) => self.postMessage(news);

async function work({ parent, dim, steps, seed }: Job): Promise<void> {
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
}

// A rejected promise never reaches the page's `onerror`, so the failure has to be told.
self.onmessage = (ev: MessageEvent<Job>) => {
  work(ev.data).catch(() => tell({ kind: "failed" }));
};
