import { defineConfig } from "vite";

// frame-ancestors is ignored (with a console error) inside a <meta> CSP, so the preview server sends it as a
// real header. The rest of the policy lives in the <meta> tag of index.html.
const FRAME_HEADERS = {
  "Content-Security-Policy": "frame-ancestors 'none'",
  "X-Frame-Options": "DENY",
};

export default defineConfig({
  // On by default because its acceptance checks pass; MOONSHOT=0 builds the plain browser.
  define: { __MOONSHOT__: JSON.stringify((process.env.MOONSHOT ?? "1") === "1") },
  build: { target: "es2022", assetsInlineLimit: 0, sourcemap: false },
  preview: { headers: FRAME_HEADERS },
});
