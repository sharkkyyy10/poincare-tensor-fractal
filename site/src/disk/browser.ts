import { IDENTITY } from "./mobius";
import { FAMILIES, familyColors, OTHER } from "./palette";
import { type DiskData, fold, place, Tree } from "./tree";
import { DiskView } from "./view";

const TOUR = ["Lion", "Monarch butterfly", "Common octopus", "Emperor penguin", "Blue whale", "Human"];

type Need = <T extends Element>(selector: string) => T;

/** Connects the disk to the page: search, breadcrumb, member list, tour. */
export class Browser {
  private readonly tree: Tree;
  private readonly disk: DiskView;
  private touring = 0;

  constructor(
    private readonly data: DiskData,
    private readonly need: Need,
    private readonly mayAnimate: () => boolean,
  ) {
    this.tree = new Tree(data.labels, data.parent);
    this.disk = new DiskView(
      need("#disk"),
      {
        tree: this.tree,
        position: place(data.parent, data.r, data.theta).map((f) => f.z),
        edges: data.parent.slice(1).map((from, i) => ({ from, to: i + 1, opacity: 1 })),
        color: familyColors(this.tree),
        opacity: data.labels.map(() => 1),
        marked: new Set(),
      },
      mayAnimate,
    );
  }

  start(): void {
    const { need, disk } = this;
    disk.onSelect = (node) => this.describe(node);
    disk.onMove = (settled) => this.report(settled);
    disk.canvas.addEventListener("pointerdown", () => this.endTour());
    const input = need<HTMLInputElement>("#search");
    need<HTMLFormElement>("#search-form").addEventListener("submit", (ev) => {
      ev.preventDefault();
      this.endTour();
      this.search(input);
    });
    input.addEventListener("input", () => {
      input.setCustomValidity("");
      this.suggest(input.value);
    });
    need("#home").addEventListener("click", () => {
      this.endTour();
      void disk.flyTo(0).then(() => disk.setView(IDENTITY));
    });
    need("#tour").addEventListener("click", () => void this.tour());
    this.legend();
    this.describe(0);
    disk.setView(IDENTITY);
  }

  private go(node: number): Promise<void> {
    return this.disk.flyTo(node);
  }

  private search(input: HTMLInputElement): void {
    const hit = this.tree.find(input.value);
    if (hit !== undefined) {
      void this.go(hit);
      return;
    }
    input.setCustomValidity(
      input.value.trim() ? "Nothing here has that name. Try a group such as Aves." : "Type a name first.",
    );
    input.reportValidity();
  }

  /** Offer a dozen matching names instead of a list of thousands. */
  private suggest(text: string): void {
    const q = fold(text);
    const hits = q.length < 2 ? [] : this.tree.labels.filter((label) => fold(label).includes(q)).slice(0, 12);
    this.need("#names").replaceChildren(...hits.map((label) => new Option(undefined, label)));
  }

  private async tour(): Promise<void> {
    const id = ++this.touring;
    for (const name of TOUR) {
      const node = this.tree.find(name);
      if (node === undefined) continue;
      await this.go(node);
      await new Promise((resolve) => setTimeout(resolve, this.mayAnimate() ? 900 : 1500));
      if (id !== this.touring) return;
    }
  }

  private endTour(): void {
    this.touring++;
  }

  private button(node: number): HTMLButtonElement {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "link";
    b.textContent = this.tree.labels[node] as string;
    b.addEventListener("click", () => {
      this.endTour();
      void this.go(node);
    });
    return b;
  }

  private describe(node: number): void {
    const { need, tree } = this;
    const members = tree.children[node] as number[];
    need("#path").replaceChildren(
      ...tree
        .path(node)
        .slice(0, -1)
        .map((i) => {
          const li = document.createElement("li");
          li.append(this.button(i));
          return li;
        }),
    );
    need("#node-name").textContent = tree.labels[node] as string;
    const count = tree.leaves[node] as number;
    const depth = tree.depth[node] as number;
    const where =
      depth === 0 ? "the root of the tree" : `${depth} ${depth === 1 ? "step" : "steps"} from the root`;
    need("#node-facts").textContent = members.length
      ? `${count.toLocaleString("en")} animals in ${members.length} branches, ${where}`
      : `One animal, ${where}`;
    need("#children").replaceChildren(
      ...members.map((i) => {
        const li = document.createElement("li");
        li.append(this.button(i));
        return li;
      }),
    );
  }

  /** Expose the state of the view for assistive tools and tests. */
  private report(settled: boolean): void {
    const { canvas, view } = this.disk;
    canvas.dataset.settled = String(settled);
    if (!settled) return;
    canvas.dataset.centre = this.tree.labels[this.disk.central()] as string;
    canvas.dataset.a = `${view.a.re},${view.a.im}`;
  }

  private legend(): void {
    const { need, data } = this;
    need("#families").replaceChildren(
      ...[...FAMILIES, { name: "Everything else", color: OTHER }].map(({ name, color }) => {
        const li = document.createElement("li");
        const swatch = document.createElement("span");
        swatch.className = "swatch dot";
        swatch.style.background = color;
        li.append(swatch, name);
        return li;
      }),
    );
    need("#layout-note").textContent =
      `${data.labels.length.toLocaleString("en")} nodes; edges are hyperbolic geodesics and the faint rings are one ` +
      `unit of hyperbolic distance apart. This layout is constructed, not trained: it never lets two branches ` +
      `overlap and keeps tree distances within ${(100 * data.quality.tree_distortion).toFixed(0)}% on average, ` +
      `but ranks ancestors poorly (MAP ${data.quality.map.toFixed(2)}). The benchmark below uses trained embeddings.`;
  }
}
