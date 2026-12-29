import { Morph } from "./diff";
import { apply, glide, IDENTITY } from "./mobius";
import { FAMILIES, familyColors, OTHER } from "./palette";
import { type DiskData, fold, Tree } from "./tree";
import { decode, encode } from "./url";
import { DiskView } from "./view";

const TOUR = ["Lion", "Monarch butterfly", "Common octopus", "Emperor penguin", "Blue whale", "Human"];
const FLIGHT_MS = 3200;

type Need = <T extends Element>(selector: string) => T;

/** Connects the disk to the page: search, breadcrumb, member list, tour, and the two versions of the tree. */
export class Browser {
  private readonly now: Tree;
  private readonly past: Tree;
  private readonly morph: Morph;
  private readonly disk: DiskView;
  /** 0 shows the old classification, 1 the current one. */
  private time = 1;
  private activity = 0;

  constructor(
    private readonly data: DiskData,
    private readonly need: Need,
    private readonly mayAnimate: () => boolean,
    private readonly versions: boolean,
  ) {
    this.now = new Tree(data.labels, data.now.parent);
    this.past = new Tree(data.labels, data.past.parent);
    this.morph = new Morph(data.past, data.now);
    const color = familyColors(this.now, this.past);
    const scene = { tree: this.now, color, marked: new Set<number>(), ...this.morph.at(1) };
    this.disk = new DiskView(need("#disk"), scene, mayAnimate);
  }

  private get tree(): Tree {
    return this.time < 0.5 ? this.past : this.now;
  }

  start(): void {
    const { need, disk } = this;
    disk.onSelect = (node) => this.describe(node);
    disk.onMove = (settled) => this.report(settled);
    disk.canvas.addEventListener("pointerdown", () => this.interrupt());
    const input = need<HTMLInputElement>("#search");
    need<HTMLFormElement>("#search-form").addEventListener("submit", (ev) => {
      ev.preventDefault();
      this.search(input);
    });
    input.addEventListener("input", () => {
      input.setCustomValidity("");
      this.suggest(input.value);
    });
    need("#home").addEventListener("click", () => {
      this.interrupt();
      void disk.flyTo(0).then(() => {
        if (disk.selected === 0) disk.setView(IDENTITY);
      });
    });
    need("#tour").addEventListener("click", () => void this.tour());
    this.legend();
    if (this.versions) this.offerVersions();
    if (!this.restore()) {
      this.describe(0);
      disk.setView(IDENTITY);
    }
  }

  /** Stop the tour or a running change of version. */
  private interrupt(): number {
    this.disk.stop();
    return ++this.activity;
  }

  private go(node: number): Promise<void> {
    if (!this.tree.has(node)) this.setTime(this.now.has(node) ? 1 : 0);
    return this.disk.flyTo(node);
  }

  private search(input: HTMLInputElement): void {
    this.interrupt();
    const hit = this.now.find(input.value);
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
    const hits = q.length < 2 ? [] : this.now.labels.filter((label) => fold(label).includes(q)).slice(0, 12);
    this.need("#names").replaceChildren(...hits.map((label) => new Option(undefined, label)));
  }

  private async tour(): Promise<void> {
    const id = this.interrupt();
    this.setTime(1);
    for (const name of TOUR) {
      const node = this.now.find(name);
      if (node === undefined) continue;
      await this.go(node);
      await new Promise((resolve) => setTimeout(resolve, this.mayAnimate() ? 900 : 1500));
      if (id !== this.activity) return;
    }
  }

  private setTime(time: number): void {
    const before = this.tree;
    this.time = time;
    const { disk } = this;
    disk.scene = { ...disk.scene, ...this.morph.at(time), tree: this.tree };
    if (this.versions) {
      const slider = this.need<HTMLInputElement>("#time");
      slider.value = String(time);
      slider.setAttribute("aria-valuetext", time === 0 ? "around 1990" : time === 1 ? "today" : "in between");
      disk.canvas.dataset.time = String(time);
    }
    if (before !== this.tree) {
      let node = disk.selected;
      // A group that no longer exists hands the selection to its former parent.
      while (!this.tree.has(node)) node = before.parent[node] as number;
      disk.selected = node;
      this.describe(node);
    }
    disk.redraw();
  }

  private offerVersions(): void {
    const { need, morph, data } = this;
    need<HTMLElement>("#versions").hidden = false;
    const slider = need<HTMLInputElement>("#time");
    slider.addEventListener("input", () => {
      this.interrupt();
      this.setTime(Number(slider.value));
      this.report(true);
    });
    const picker = need<HTMLSelectElement>("#moves");
    const name = (i: number | undefined) => data.labels[i as number] as string;
    const moved = morph.status.flatMap((s, i) => (s === "moved" ? [i] : []));
    this.disk.scene.marked = new Set(moved);
    moved
      .sort((a, b) => (this.now.leaves[b] as number) - (this.now.leaves[a] as number))
      .forEach((i) => {
        const text = `${name(i)}: from ${name(data.past.parent[i])} to ${name(data.now.parent[i])}`;
        picker.add(new Option(text, String(i)));
      });
    picker.addEventListener("change", () => {
      if (picker.value) void this.replay(Number(picker.value));
    });
    need("#replay").addEventListener("click", () => void this.replay(Number(picker.value || moved[0])));
    const count = (s: string) => morph.status.filter((x) => x === s).length;
    need("#versions-note").textContent =
      `${count("moved")} branches changed place, carrying ${count("carried")} nodes with them; ` +
      `${count("added")} nodes are new and ${count("removed")} groups are gone. Only selected, well-known changes ` +
      `are shown. Dashed rings mark branches that moved.`;
    const share = need<HTMLButtonElement>("#share");
    share.addEventListener("click", async () => {
      this.report(true);
      try {
        await navigator.clipboard.writeText(window.location.href);
        share.textContent = "Link copied";
      } catch {
        share.textContent = "Copy the address bar";
      }
      setTimeout(() => {
        share.textContent = "Copy link to this view";
      }, 2000);
    });
    window.addEventListener("hashchange", () => this.restore());
  }

  /** Go back to the old version, visit a branch there, and follow it to its new place. */
  private async replay(node: number): Promise<void> {
    const id = this.interrupt();
    const { disk } = this;
    this.setTime(0);
    await disk.flyTo(node);
    if (id !== this.activity) return;
    const follow = (time: number) => {
      this.setTime(time);
      const seen = apply(disk.view, disk.scene.position[node] as { re: number; im: number });
      disk.setView(glide(disk.view, seen, 1), time === 1);
    };
    if (!this.mayAnimate()) {
      follow(1);
      return;
    }
    await new Promise((resolve) => setTimeout(resolve, 700));
    const begun = performance.now();
    const tick = (at: number) => {
      if (id !== this.activity) return;
      const t = Math.min(1, Math.max(0, (at - begun) / FLIGHT_MS));
      follow(t * t * (3 - 2 * t));
      if (t < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  private button(node: number): HTMLButtonElement {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "link";
    b.textContent = this.data.labels[node] as string;
    b.addEventListener("click", () => {
      this.interrupt();
      void this.go(node);
    });
    return b;
  }

  private describe(node: number): void {
    const { need, tree } = this;
    const members = tree.children[node] as number[];
    const item = (i: number) => {
      const li = document.createElement("li");
      li.append(this.button(i));
      return li;
    };
    need("#path").replaceChildren(...tree.path(node).slice(0, -1).map(item));
    need("#node-name").textContent = tree.labels[node] as string;
    const count = tree.leaves[node] as number;
    const depth = tree.depth[node] as number;
    const where =
      depth === 0 ? "the root of the tree" : `${depth} ${depth === 1 ? "step" : "steps"} from the root`;
    need("#node-facts").textContent = members.length
      ? `${count.toLocaleString("en")} animals in ${members.length} branches, ${where}`
      : `One animal, ${where}`;
    need("#children").replaceChildren(...members.map(item));
  }

  /** Expose the state of the view for assistive tools, tests and the address bar. */
  private report(settled: boolean): void {
    const { disk } = this;
    const { canvas, view } = disk;
    canvas.dataset.settled = String(settled);
    if (!settled) return;
    canvas.dataset.centre = this.data.labels[disk.central()] as string;
    canvas.dataset.a = `${view.a.re},${view.a.im}`;
    if (!this.versions) return;
    const link = encode({ view, node: this.data.labels[disk.selected] as string, time: this.time });
    if (window.location.hash !== link) window.history.replaceState(null, "", link);
  }

  /** Show the view a link describes. False when the address holds none. */
  private restore(): boolean {
    const state = this.versions ? decode(window.location.hash) : undefined;
    const node = state ? this.data.labels.indexOf(state.node) : -1;
    if (!state || node < 0) return false;
    this.interrupt();
    this.setTime(state.time);
    if (!this.tree.has(node)) return false;
    this.disk.selected = node;
    this.describe(node);
    this.disk.setView(state.view);
    return true;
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
    const { map, tree_distortion } = data.now.quality;
    const nodes = data.now.parent.filter((p) => p !== -2).length;
    need("#layout-note").textContent =
      `${nodes.toLocaleString("en")} nodes; edges are hyperbolic geodesics and the faint rings are one ` +
      `unit of hyperbolic distance apart. This layout is constructed, not trained: it never lets two branches ` +
      `overlap and keeps tree distances within ${(100 * tree_distortion).toFixed(0)}% on average, ` +
      `but ranks ancestors poorly (MAP ${map.toFixed(2)}). The benchmark below uses trained embeddings.`;
  }
}
