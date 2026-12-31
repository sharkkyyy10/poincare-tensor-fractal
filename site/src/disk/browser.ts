import { fromLink, type Outline, toLink } from "../grow/outline";
import { Morph } from "./diff";
import { layout } from "./layout";
import { apply, glide, IDENTITY } from "./mobius";
import { branchColors, FAMILIES, familyColors, OTHER } from "./palette";
import { type DiskData, fold, Tree, type Version } from "./tree";
import { decode, encode } from "./url";
import { DiskView } from "./view";

const TOUR = ["Lion", "Monarch butterfly", "Common octopus", "Emperor penguin", "Blue whale", "Human"];
const FLIGHT_MS = 3200;

type Need = <T extends Element>(selector: string) => T;

/** Everything the disk shows: the bundled animals in two versions, or one tree of the reader's own. */
interface World {
  labels: string[];
  before: Version;
  after: Version;
  now: Tree;
  past: Tree;
  morph: Morph;
  color: string[];
  legend: { name: string; color: string }[];
  /** The packed text of the reader's own tree. */
  own?: string;
}

function world(labels: string[], before: Version, after: Version): World {
  const now = new Tree(labels, after.parent);
  const past = new Tree(labels, before.parent);
  const color = familyColors(now, past);
  return { labels, before, after, now, past, morph: new Morph(before, after), color, legend: FAMILIES };
}

/** Connects the disk to the page: search, breadcrumb, member list, tour, and the two versions of the tree. */
export class Browser {
  /** Told about every change of tree, with the nodes in depth-first order. */
  onTree: (parent: number[], own: boolean) => void = () => {};
  private readonly animals: World;
  private world: World;
  private readonly disk: DiskView;
  /** 0 shows the old classification, 1 the current one. */
  private time = 1;
  private activity = 0;
  /** Counts requests for another tree. Unpacking takes a moment, and only the latest request may win. */
  private request = 0;

  constructor(
    private readonly data: DiskData,
    private readonly need: Need,
    private readonly mayAnimate: () => boolean,
    private readonly versions: boolean,
  ) {
    this.animals = world(data.labels, data.past, data.now);
    this.world = this.animals;
    this.disk = new DiskView(need("#disk"), this.scene(), mayAnimate);
  }

  private get tree(): Tree {
    return this.time < 0.5 ? this.world.past : this.world.now;
  }

  private scene() {
    const { now, color, morph } = this.world;
    const moved = this.versions ? morph.status.flatMap((s, i) => (s === "moved" ? [i] : [])) : [];
    return { tree: now, color, marked: new Set(moved), ...morph.at(1) };
  }

  /** Show a tree of the reader's own. Throws when it cannot be drawn. */
  async open(outline: Outline): Promise<void> {
    const id = ++this.request;
    const packed = await toLink(outline);
    if (id === this.request) this.show(outline, packed);
  }

  private show(outline: Outline, own: string): void {
    const version = layout(outline.parent);
    const base = world(outline.labels, version, version);
    this.enter({ ...base, ...branchColors(base.now), own });
  }

  /** Return to the bundled animals. */
  close(): void {
    this.request++;
    this.enter(this.animals);
  }

  private enter(next: World): void {
    this.interrupt();
    this.world = next;
    this.time = 1;
    this.disk.scene = this.scene();
    this.disk.selected = 0;
    const own = next.own !== undefined;
    this.need<HTMLElement>("#versions").hidden = own || !this.versions;
    this.need<HTMLElement>("#tour").hidden = own;
    this.need<HTMLElement>("#own-close").hidden = !own;
    this.disk.canvas.setAttribute(
      "aria-label",
      `Poincaré disk showing ${own ? "your own tree" : "the animal taxonomy"}. Drag to move; click a node to ` +
        "centre it. The panel beside it offers the same navigation with the keyboard.",
    );
    this.legend();
    this.describe(0);
    this.disk.setView(IDENTITY);
    this.announce();
  }

  private announce(): void {
    const { own, now, after } = this.world;
    // The aligned animal list keeps removed groups, so its ids have gaps; number the present nodes afresh.
    const order: number[] = [];
    const stack = [0];
    for (let i = stack.pop(); i !== undefined; i = stack.pop()) {
      order.push(i);
      stack.push(...[...(now.children[i] as number[])].reverse());
    }
    const place = new Map(order.map((node, i) => [node, i]));
    const parent = order.map((node) => place.get(after.parent[node] as number) ?? -1);
    this.onTree(parent, own !== undefined);
  }

  async start(): Promise<void> {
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
      const id = this.interrupt();
      void disk.flyTo(0).then(() => {
        if (id === this.activity) disk.setView(IDENTITY);
      });
    });
    need("#tour").addEventListener("click", () => void this.tour());
    if (this.versions) {
      this.offerVersions();
      this.offerLinks();
    }
    this.legend();
    this.announce();
    if (!(await this.restore())) {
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
    if (!this.tree.has(node)) this.setTime(this.world.now.has(node) ? 1 : 0);
    return this.disk.flyTo(node);
  }

  private search(input: HTMLInputElement): void {
    this.interrupt();
    const hit = this.world.now.find(input.value);
    if (hit !== undefined) {
      void this.go(hit);
      return;
    }
    input.setCustomValidity(input.value.trim() ? "Nothing here has that name." : "Type a name first.");
    input.reportValidity();
  }

  /** Offer a dozen matching names instead of a list of thousands. */
  private suggest(text: string): void {
    const q = fold(text);
    const hits =
      q.length < 2 ? [] : this.world.labels.filter((label) => fold(label).includes(q)).slice(0, 12);
    this.need("#names").replaceChildren(...hits.map((label) => new Option(undefined, label)));
  }

  private async tour(): Promise<void> {
    const id = this.interrupt();
    this.setTime(1);
    for (const name of TOUR) {
      const node = this.world.now.find(name);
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
    disk.scene = { ...disk.scene, ...this.world.morph.at(time), tree: this.tree };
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
    const { need, data } = this;
    const { morph, now } = this.animals;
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
    moved
      .sort((a, b) => (now.leaves[b] as number) - (now.leaves[a] as number))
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
  }

  private offerLinks(): void {
    const { need } = this;
    const share = need<HTMLButtonElement>("#share");
    share.hidden = false;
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
    window.addEventListener("hashchange", () => void this.restore());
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
    b.textContent = this.world.labels[node] as string;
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
    const branches = `${members.length} ${members.length === 1 ? "branch" : "branches"}`;
    const one = this.world.own === undefined ? "animal" : "leaf";
    const many = count === 1 ? one : one === "leaf" ? "leaves" : "animals";
    need("#node-facts").textContent = members.length
      ? `${count.toLocaleString("en")} ${many} in ${branches}, ${where}`
      : `One ${one}, ${where}`;
    need("#children").replaceChildren(...members.map(item));
  }

  /** Expose the state of the view for assistive tools, tests and the address bar. */
  private report(settled: boolean): void {
    const { disk } = this;
    const { canvas, view } = disk;
    canvas.dataset.settled = String(settled);
    if (!settled) return;
    canvas.dataset.centre = this.world.labels[disk.central()] as string;
    canvas.dataset.a = `${view.a.re},${view.a.im}`;
    if (!this.versions) return;
    const { own, labels } = this.world;
    // Names in a pasted tree may repeat, so its nodes go by number.
    const node = own === undefined ? (labels[disk.selected] as string) : String(disk.selected);
    const link = encode({ view, node, time: this.time, ...(own === undefined ? {} : { tree: own }) });
    if (window.location.hash !== link) window.history.replaceState(null, "", link);
  }

  /** Show the view a link describes. False when the address holds none; a newer request takes precedence. */
  private async restore(): Promise<boolean> {
    const state = this.versions ? decode(window.location.hash) : undefined;
    if (!state) return false;
    const id = ++this.request;
    if (state.tree === undefined) {
      if (this.world.own !== undefined) this.close();
    } else if (state.tree !== this.world.own) {
      const outline = await fromLink(state.tree);
      if (id !== this.request) return true;
      if (!outline) return false;
      try {
        this.show(outline, state.tree);
      } catch {
        return false;
      }
    }
    const { own, labels } = this.world;
    const node = own === undefined ? labels.indexOf(state.node) : Number(state.node);
    if (!Number.isInteger(node) || node < 0 || node >= labels.length) return false;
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
    const { own, legend, labels } = this.world;
    need("#families").replaceChildren(
      ...[...legend, { name: "Everything else", color: OTHER }].map(({ name, color }) => {
        const li = document.createElement("li");
        const swatch = document.createElement("span");
        swatch.className = "swatch dot";
        swatch.style.background = color;
        li.append(swatch, name);
        return li;
      }),
    );
    need<HTMLElement>("#versions-note").hidden = own !== undefined;
    if (own !== undefined) {
      need("#layout-note").textContent =
        `${labels.length.toLocaleString("en")} nodes, laid out in your browser by the same construction. ` +
        "Nothing was sent anywhere: the tree lives in the part of the address that browsers keep to themselves.";
      return;
    }
    const { map, tree_distortion } = data.now.quality;
    const nodes = data.now.parent.filter((p) => p !== -2).length;
    need("#layout-note").textContent =
      `${nodes.toLocaleString("en")} nodes; edges are hyperbolic geodesics and the faint rings are one ` +
      `unit of hyperbolic distance apart. This layout is constructed, not trained: it never lets two branches ` +
      `overlap and keeps tree distances within ${(100 * tree_distortion).toFixed(0)}% on average, ` +
      `but ranks ancestors poorly (MAP ${map.toFixed(2)}). The benchmark below uses trained embeddings.`;
  }
}
