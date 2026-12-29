import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

test("home page loads with no console errors and no failed requests", async ({ page }) => {
  const problems: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") problems.push(m.text());
  });
  page.on("pageerror", (e) => problems.push(e.message));
  page.on("requestfailed", (r) => problems.push(r.url()));
  page.on("response", (r) => {
    if (r.status() >= 400) problems.push(`${r.status()} ${r.url()}`);
  });
  await page.goto("/");
  await page.waitForLoadState("networkidle");
  expect(problems).toEqual([]);
});

test("title starts with the project name", async ({ page }) => {
  await page.goto("/");
  expect(await page.title()).toMatch(/^Poincaré Tensor Fractal/);
});

test("choosing a format changes the reading", async ({ page }) => {
  await page.goto("/");
  const reading = page.getByTestId("reading");
  await expect(reading).toContainText("bytes");
  const before = await reading.textContent();
  await page.getByTestId("method").selectOption({ index: 1 });
  await expect(reading).not.toHaveText(before ?? "");
});

test("axe finds no serious or critical violations", async ({ page }) => {
  await page.goto("/");
  await page.waitForLoadState("networkidle");
  const { violations } = await new AxeBuilder({ page }).analyze();
  expect(violations.filter((v) => v.impact === "serious" || v.impact === "critical")).toEqual([]);
});

test("reduced motion switches animation off", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto("/");
  await expect(page.locator("html")).toHaveAttribute("data-motion", "off");
});
