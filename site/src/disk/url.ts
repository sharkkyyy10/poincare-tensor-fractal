import { abs2, type View } from "./mobius";

/** Everything a link has to restore. `time` runs from 0 (the old version) to 1 (the new one). */
export interface LinkState {
  view: View;
  node: string;
  time: number;
  /** A tree of the reader's own, packed by `toLink`; the node is then its number. */
  tree?: string;
}

/** `#n=<label>&a=<re>,<im>&r=<turn>&t=<time>[&tree=<packed>]`. Numbers use the shortest text that restores the same double. */
export function encode(state: LinkState): string {
  const { a, turn } = state.view;
  return `#n=${encodeURIComponent(state.node)}&a=${text(a.re)},${text(a.im)}&r=${text(turn)}&t=${text(state.time)}${state.tree ? `&tree=${state.tree}` : ""}`;
}

/** JavaScript prints the shortest digits that read back to the same double, except that it drops the sign of -0. */
const text = (v: number): string => (Object.is(v, -0) ? "-0" : String(v)).replace("+", "");

/** Undefined for anything that is not a complete, valid state. */
export function decode(fragment: string): LinkState | undefined {
  const fields = new URLSearchParams(fragment.replace(/^#/, ""));
  const node = fields.get("n");
  const a = (fields.get("a") ?? "").split(",").map(number);
  const turn = number(fields.get("r") ?? "");
  const time = number(fields.get("t") ?? "");
  const [re, im] = a;
  if (
    !node ||
    a.length !== 2 ||
    re === undefined ||
    im === undefined ||
    turn === undefined ||
    time === undefined
  )
    return undefined;
  const view = { a: { re, im }, turn };
  if (abs2(view.a) >= 1 || time < 0 || time > 1) return undefined;
  const tree = fields.get("tree");
  return tree ? { view, node, time, tree } : { view, node, time };
}

function number(source: string): number | undefined {
  return /^-?\d+(\.\d+)?(e-?\d+)?$/.test(source) ? Number(source) : undefined;
}
