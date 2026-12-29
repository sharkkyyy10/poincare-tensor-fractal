// Render public/og.png (1200x630) from the live figure. Run: npm run og
import { chromium } from "@playwright/test";
import { createServer } from "vite";

const server = await createServer({ server: { port: 4398, strictPort: true } });
await server.listen();
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1200, height: 630 }, reducedMotion: "reduce" });
await page.goto("http://localhost:4398/");
await page.addStyleTag({
  content: `
    main { max-width: none; padding: 0; height: 630px; overflow: hidden; position: relative; }
    main > section:not(#figure), footer, .controls, .panel, .legend, .note { display: none !important; }
    .hero { position: absolute; left: 64px; top: 64px; width: 500px; z-index: 1; }
    h1 { font-size: 68px; line-height: 1.04; }
    .claim { font-size: 27px; line-height: 1.4; }
    .stage { display: block; }
    #disk { position: absolute; left: 590px; top: 10px; width: 610px; max-width: none; }
  `,
});
await page.evaluate(() => {
  document.querySelector(".claim").textContent = "Then they fit in a few kilobytes.";
  document.querySelector("#search").value = "Mammalia";
  document.querySelector("#search-form").requestSubmit();
});
await page.waitForTimeout(600);
await page.screenshot({ path: "public/og.png" });
await browser.close();
await server.close();
console.log("wrote public/og.png");
