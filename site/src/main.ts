import "@fontsource/newsreader/400.css";
import "@fontsource/newsreader/600.css";
import "@fontsource/ibm-plex-mono/400.css";
import "@fontsource/ibm-plex-mono/500.css";
import "./style.css";
import { type Frontier, getJson, type Mbb, type Report } from "./data";
import { Browser } from "./disk/browser";
import type { DiskData } from "./disk/tree";
import { parse } from "./grow/outline";
import { GrowPanel } from "./grow/panel";
import { watchMotion } from "./motion";
import { fractionChart, select, sizeChart, summary, verdict } from "./results";

function need<T extends Element>(selector: string): T {
  const node = document.querySelector<T>(selector);
  if (!node) throw new Error(`missing element ${selector}`);
  return node;
}

const mayAnimate = watchMotion();

const EXAMPLE = `Solar system
  Inner planets
    Mercury
    Venus
    Earth
      Moon
    Mars
      Phobos
      Deimos
  Outer planets
    Jupiter
      Io
      Europa
      Ganymede
      Callisto
    Saturn
      Titan
      Enceladus
      Mimas
      Iapetus
    Uranus
      Titania
      Miranda
    Neptune
      Triton
  Dwarf planets
    Pluto
      Charon
    Ceres
    Eris`;

function ownTree(browser: Browser): void {
  const text = need<HTMLTextAreaElement>("#own-text");
  const fault = need<HTMLElement>("#own-fault");
  need("#own-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    fault.textContent = "";
    try {
      await browser.open(parse(text.value));
      need("#figure").scrollIntoView();
    } catch (error) {
      fault.textContent = error instanceof Error ? error.message : "This tree could not be read.";
    }
  });
  need("#own-example").addEventListener("click", () => {
    text.value = EXAMPLE;
    fault.textContent = "";
  });
  need("#own-close").addEventListener("click", () => browser.close());
}

async function figure(): Promise<void> {
  const data = await getJson<DiskData>("/data/disk.json");
  // Without its font the disk falls back to another serif; that is no reason to show nothing.
  await document.fonts.load('16px "Newsreader"').catch(() => []);
  const browser = new Browser(data, need, mayAnimate, __MOONSHOT__);
  const panel = new GrowPanel(need);
  browser.onTree = (parent, own) => panel.setTree(parent, own);
  ownTree(browser);
  await browser.start();
}

async function results(): Promise<void> {
  const [mbb, frontier, report] = await Promise.all([
    getJson<Mbb>("/data/mbb.json"),
    getJson<Frontier>("/data/frontier.json"),
    getJson<Report>("/data/report.json"),
  ]);
  summary(need("#summary"), mbb, frontier);
  need("#fraction-verdict").textContent = verdict(report);
  const picker = need<HTMLSelectElement>("#dataset");
  for (const [name, d] of Object.entries(frontier.datasets)) {
    picker.add(new Option(`${name} (${d.nodes.toLocaleString("en")} nodes)`, name));
  }
  picker.value = mbb.dataset;
  const draw = () => sizeChart(need("#size-chart"), need("#size-table"), frontier, picker.value);
  picker.addEventListener("change", draw);
  draw();
  fractionChart(need("#fraction-chart"), frontier, mbb.dataset, 16);
  const own = select(frontier.rows, mbb.dataset, {
    kind: "tt",
    geometry: "poincare",
    dim: 10,
    format: "int8",
    rank: 16,
  })[0];
  const shuffled = select(frontier.rows, mbb.dataset, { kind: "tt_shuffled", rank: 16 })[0];
  const bare = select(frontier.rows, mbb.dataset, { kind: "id_order" })[0];
  if (own && shuffled && bare) {
    need("#order-limit").textContent =
      `Node ids are depth-first, and that order carries information the file size does not show. With shuffled ids, ` +
      `rank 16 falls from MAP ${own.map.toFixed(3)} to ${shuffled.map.toFixed(3)}. Guessing the ids just before ` +
      `a node as its ancestors already scores ${bare.map.toFixed(3)} with no file at all.`;
  }
}

/** One part of the page may fail without taking the other along, and says so. */
async function explain(part: Promise<void>, place: string, what: string): Promise<void> {
  try {
    await part;
  } catch (error) {
    console.error(error);
    need(place).textContent = `${what} could not be loaded. Reload the page to try again.`;
  }
}

await Promise.all([
  explain(figure(), "#node-facts", "The tree"),
  explain(results(), "#summary", "The results"),
]);
