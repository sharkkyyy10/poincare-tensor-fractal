import "@fontsource/newsreader/400.css";
import "@fontsource/newsreader/600.css";
import "@fontsource/ibm-plex-mono/400.css";
import "@fontsource/ibm-plex-mono/500.css";
import "./style.css";
import { getJson, type Mbb } from "./data";
import { watchMotion } from "./motion";

watchMotion();
const select = document.querySelector<HTMLSelectElement>("#method");
const reading = document.querySelector<HTMLElement>("#reading");
if (select && reading) {
  const mbb = await getJson<Mbb>("/data/mbb.json");
  for (const run of mbb.runs) select.add(new Option(run.method));
  const show = () => {
    const p = mbb.runs[select.selectedIndex]?.points[0];
    if (p) reading.textContent = `${p.budget} bytes, fidelity ${p.quality.toFixed(4)}`;
  };
  select.addEventListener("change", show);
  show();
}
