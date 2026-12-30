import { readFileSync } from "node:fs";
import { defineConfig } from "vite";

// The preview server sends the headers that the live site sends, except the one that forces HTTPS.
const HEADERS = Object.fromEntries(
  readFileSync(new URL("_headers", import.meta.url), "utf8")
    .split("/assets/*")[0]
    ?.split("\n")
    .map((line) => line.trim().split(/:\s(.*)/s, 2))
    .filter(([name, value]) => value && name !== "Strict-Transport-Security") ?? [],
);

export default defineConfig({
  // On by default because its acceptance checks pass; MOONSHOT=0 builds the plain browser.
  define: { __MOONSHOT__: JSON.stringify((process.env.MOONSHOT ?? "1") === "1") },
  build: { target: "es2022", assetsInlineLimit: 0, sourcemap: false },
  preview: { headers: HEADERS },
});
