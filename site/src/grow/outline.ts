/** Reads a tree that someone typed or pasted: an indented outline, the output of `tree`, or a list of paths. */

export const LIMITS = { characters: 200_000, nodes: 3000, depth: 24, label: 80 };

export interface Outline {
  labels: string[];
  /** Depth-first; the root has parent -1. */
  parent: number[];
}

interface Entry {
  label: string;
  children: Entry[];
}

/**
 * Drops list bullets, tree-drawing characters and anything invisible, but keeps the joiners inside emoji and words.
 * No decoration may survive in front: `parse` would take it for indentation when it reads the name from a link.
 */
const clean = (text: string): string =>
  text
    .replace(/[^\P{C}\u200c\u200d]/gu, " ")
    .replace(/^(?:[\s│├└─|`\u200c\u200d]|(?:--?|[*+•])\s)+/u, "")
    .trim();

/** What `tree` prints at the end: an empty line, which links never hold, then "3 directories, 10 files". */
const SUMMARY = /\n[^\S\n]*\n\d+ director(?:y|ies)(?:, \d+ files?)?\s*$/;

const entry = (label: string): Entry => ({ label, children: [] });

function fromPaths(lines: string[]): Entry {
  const root = entry("All");
  const seen = new Map<Entry, Map<string, Entry>>();
  for (const line of lines) {
    let at = root;
    for (const part of line.split("/").map(clean)) {
      if (!part || part === ".") continue;
      const known = seen.get(at) ?? new Map<string, Entry>();
      seen.set(at, known);
      let next = known.get(part);
      if (!next) {
        next = entry(part);
        known.set(part, next);
        at.children.push(next);
      }
      at = next;
    }
  }
  return root;
}

function fromIndents(lines: string[]): Entry {
  const root = entry("All");
  const open: { indent: number; node: Entry }[] = [{ indent: -1, node: root }];
  for (const line of lines) {
    // Spaces, tabs, and the box-drawing characters that `tree` prints all count as indentation.
    const lead = /^[\s│├└─|`]*/u.exec(line)?.[0] ?? "";
    const label = clean(line.slice(lead.length));
    if (!label) continue;
    const indent = lead.replaceAll("\t", "    ").length;
    while ((open[open.length - 1] as { indent: number }).indent >= indent) open.pop();
    const node = entry(label);
    (open[open.length - 1] as { node: Entry }).node.children.push(node);
    open.push({ indent, node });
  }
  return root;
}

/** Throws an error whose message can be shown as it is. */
export function parse(text: string): Outline {
  if (text.length > LIMITS.characters)
    throw new Error("This text is too long. The limit is 200,000 characters.");
  const lines = text
    .replace(SUMMARY, "")
    .split(/\r?\n/)
    .filter((line) => line.trim());
  // Drawn branches mean the output of `tree`, whose links may point to paths: "a -> ../b/c".
  const paths = lines.every((l) => !/^[\s│├└|`]/.test(l)) && lines.some((l) => /\S\/\S/.test(l));
  let root = paths ? fromPaths(lines) : fromIndents(lines);
  if (root.children.length === 1) root = root.children[0] as Entry;
  const labels: string[] = [];
  const parent: number[] = [];
  const stack = [{ node: root, up: -1, depth: 0 }];
  for (let top = stack.pop(); top; top = stack.pop()) {
    const { node, up, depth } = top;
    if (depth > LIMITS.depth) throw new Error(`This tree is too deep. The limit is ${LIMITS.depth} levels.`);
    if (labels.length >= LIMITS.nodes) throw new Error("This tree is too large. The limit is 3,000 nodes.");
    const id = labels.length;
    const letters = Array.from(node.label);
    labels.push(
      letters.length > LIMITS.label ? `${letters.slice(0, LIMITS.label - 1).join("")}…` : node.label,
    );
    parent.push(up);
    for (const child of [...node.children].reverse()) stack.push({ node: child, up: id, depth: depth + 1 });
  }
  if (labels.length < 3)
    throw new Error("Write at least three lines, one name per line, with members indented.");
  return { labels, parent };
}

/** One name per line, indented by one tab per level; `parse` reads it back unchanged. */
export function format({ labels, parent }: Outline): string {
  const depth = parent.map(() => 0);
  return labels
    .map((label, i) => {
      const p = parent[i] as number;
      if (p >= 0) depth[i] = (depth[p] as number) + 1;
      return "\t".repeat(depth[i] as number) + label;
    })
    .join("\n");
}

async function pump(data: Uint8Array<ArrayBuffer>, through: GenericTransformStream, limit: number) {
  const reader = new Blob([data]).stream().pipeThrough(through).getReader();
  const parts: Uint8Array[] = [];
  let size = 0;
  for (let next = await reader.read(); !next.done; next = await reader.read()) {
    size += next.value.length;
    if (size > limit) {
      await reader.cancel();
      throw new Error("The packed text is too long.");
    }
    parts.push(next.value);
  }
  const out = new Uint8Array(size);
  let at = 0;
  for (const part of parts) {
    out.set(part, at);
    at += part.length;
  }
  return out;
}

/** The outline as text that fits in a link. */
export async function toLink(outline: Outline): Promise<string> {
  const raw = new TextEncoder().encode(format(outline));
  const packed = await pump(raw, new CompressionStream("deflate-raw"), Number.POSITIVE_INFINITY);
  let binary = "";
  for (const byte of packed) binary += String.fromCharCode(byte);
  return btoa(binary).replaceAll("+", "-").replaceAll("/", "_").replace(/=+$/, "");
}

/** Undefined for anything that `toLink` did not write. A small link cannot unpack into endless text. */
export async function fromLink(text: string): Promise<Outline | undefined> {
  if (!/^[\w-]+$/.test(text)) return undefined;
  try {
    const binary = atob(text.replaceAll("-", "+").replaceAll("_", "/"));
    const packed = Uint8Array.from(binary, (c) => c.charCodeAt(0));
    const raw = await pump(packed, new DecompressionStream("deflate-raw"), 4 * LIMITS.characters);
    return parse(new TextDecoder("utf-8", { fatal: true }).decode(raw));
  } catch {
    return undefined;
  }
}
