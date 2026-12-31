import { lineChart } from "../chart";
import { encodeTree, pack, unpack } from "./file";
import { DIM, SEED, STEPS } from "./grow";
import type { News } from "./worker";

type Need = <T extends Element>(selector: string) => T;

/** Grows the vectors of the tree on screen, live, and compares the result with the committed file. */
export class GrowPanel {
  private parent: number[] = [];
  private own = false;
  private worker: Worker | undefined;
  private link = "";

  constructor(private readonly need: Need) {
    need("#grow-start").addEventListener("click", () => this.start());
  }

  setTree(parent: number[], own: boolean): void {
    this.stop();
    this.parent = parent;
    this.own = own;
    const { need } = this;
    const nodes = parent.length.toLocaleString("en");
    need("#grow-start").textContent = `Grow ${nodes} × ${DIM} numbers`;
    need("#grow-status").textContent =
      `The tree on the disk takes ${encodeTree(parent).length.toLocaleString("en")} bytes. ` +
      `As a table of 32-bit numbers, its vectors would take ${(parent.length * DIM * 4).toLocaleString("en")}.`;
    need("#grow-chart").replaceChildren();
    need<HTMLElement>("#grow-file").hidden = true;
    need<HTMLElement>("#grow").dataset.state = "idle";
  }

  private stop(): void {
    this.worker?.terminate();
    this.worker = undefined;
    this.need<HTMLButtonElement>("#grow-start").disabled = false;
  }

  private start(): void {
    this.stop();
    const { need, parent } = this;
    const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
    this.worker = worker;
    need<HTMLButtonElement>("#grow-start").disabled = true;
    need<HTMLElement>("#grow").dataset.state = "growing";
    const points: { x: number; y: number; what: string }[] = [];
    worker.onmessage = (ev: MessageEvent<News>) => {
      const news = ev.data;
      if (news.kind === "progress") {
        points.push({ x: news.step, y: news.map, what: `after ${news.step} steps` });
        need("#grow-status").textContent =
          `Growing: step ${news.step} of ${STEPS}, MAP ${news.map.toFixed(3)}`;
        this.draw(points);
      } else if (news.kind === "done") {
        void this.finish(news, worker);
      } else fail();
    };
    const fail = () => {
      this.stop();
      need<HTMLElement>("#grow").dataset.state = "failed";
      need("#grow-status").textContent = "Growing failed in this browser.";
    };
    worker.onerror = fail;
    worker.postMessage({ parent, dim: DIM, steps: STEPS, seed: SEED });
  }

  private draw(points: { x: number; y: number; what: string }[]): void {
    lineChart(this.need("#grow-chart"), {
      title: "Mean average precision while the table grows",
      xLabel: "Training step",
      yLabel: "MAP",
      xTicks: [0, 300, 600, 900, 1200, 1500],
      xFormat: String,
      log: false,
      series: [{ name: "Grown in this browser", color: "#0891b2", points }],
      note: "Measured live on a sample of the nodes. The final score above uses all of them.",
    });
  }

  private async finish(news: Extract<News, { kind: "done" }>, worker: Worker): Promise<void> {
    const { need, parent, own } = this;
    const check = news.digest.slice(0, 16);
    let verdict = "";
    let file = pack({ dataset: "own", dim: DIM, steps: STEPS, seed: SEED, check, parent });
    if (!own) {
      try {
        const response = await fetch("/data/animals.ptf");
        const committed = new Uint8Array(await response.arrayBuffer());
        const same = unpack(committed).check === check;
        verdict = same
          ? " Every bit equals the table that Python grew from the same file."
          : " This differs from the table that Python grew, so this browser rounds numbers differently.";
        need<HTMLElement>("#grow").dataset.identical = String(same);
        if (same) file = committed;
      } catch {
        verdict = " The committed file could not be loaded for a comparison.";
      }
    }
    // Another tree was opened while the comparison was loading.
    if (this.worker !== worker) return;
    this.stop();
    need("#grow-status").textContent =
      `Done in ${(news.milliseconds / 1000).toFixed(1)} s: MAP ${news.map.toFixed(3)} from a file of ` +
      `${file.length.toLocaleString("en")} bytes. Table ${check}.${verdict}`;
    const link = need<HTMLAnchorElement>("#grow-file");
    URL.revokeObjectURL(this.link);
    this.link = URL.createObjectURL(new Blob([file], { type: "application/octet-stream" }));
    link.href = this.link;
    link.download = own ? "own.ptf" : "animals.ptf";
    link.textContent = `Download ${link.download} (${file.length.toLocaleString("en")} bytes)`;
    link.hidden = false;
    need<HTMLElement>("#grow").dataset.state = "done";
  }
}
