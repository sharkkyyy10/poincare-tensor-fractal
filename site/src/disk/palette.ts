import type { Tree } from "./tree";

export const INK = "#1f2328";

/** Colour families, first match on the way up wins. Validated for colour-blind separation on the paper tone. */
export const FAMILIES: { name: string; color: string; roots: string[] }[] = [
  { name: "Mammals", color: "#0e8cab", roots: ["Mammalia"] },
  { name: "Birds", color: "#e0672f", roots: ["Aves"] },
  {
    name: "Fishes",
    color: "#6b4fd0",
    roots: ["Cyclostomata", "Chondrichthyes", "Actinopterygii", "Actinistia", "Dipnoi"],
  },
  { name: "Reptiles and amphibians", color: "#4c9a2a", roots: ["Sauropsida", "Amphibia"] },
  { name: "Arthropods", color: "#c2407a", roots: ["Arthropoda"] },
  { name: "Molluscs and worms", color: "#b98500", roots: ["Spiralia"] },
];
export const OTHER = "#5b6168";

export function familyColors(tree: Tree): string[] {
  const own = new Map(FAMILIES.flatMap((f) => f.roots.map((root) => [root, f.color] as const)));
  const out: string[] = [];
  tree.labels.forEach((label, i) => {
    out.push(own.get(label) ?? (i > 0 ? (out[tree.parent[i] as number] as string) : OTHER));
  });
  return out;
}
