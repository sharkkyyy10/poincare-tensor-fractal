import { readFileSync } from "node:fs";
import { expect, type Page, test } from "@playwright/test";

const disk = (page: Page) => page.getByTestId("disk");

async function openOwn(page: Page, text: string): Promise<void> {
  await page.getByText("Explore a tree of your own").click();
  await page.getByTestId("own-text").fill(text);
  await page.getByTestId("own-open").click();
}

test("the vectors grow in the browser, identical to Python's", async ({ page }) => {
  test.setTimeout(90_000);
  await page.goto("/");
  await page.getByTestId("grow-start").click();
  const panel = page.getByTestId("grow");
  await expect(panel).toHaveAttribute("data-state", "growing");
  await expect(panel).toHaveAttribute("data-state", "done", { timeout: 80_000 });
  await expect(panel).toHaveAttribute("data-identical", "true");
  await expect(page.getByTestId("grow-status")).toContainText("MAP 0.974 from a file of 566 bytes");
  const waiting = page.waitForEvent("download");
  await page.getByTestId("grow-file").click();
  const path = await (await waiting).path();
  expect(readFileSync(path).equals(readFileSync("public/data/animals.ptf"))).toBe(true);
});

test("a pasted tree opens, is searchable, travels in a link and closes again", async ({ page, context }) => {
  await page.goto("/");
  await openOwn(page, "src/app/main.ts\nsrc/app/index.ts\nsrc/lib/index.ts\ndocs/<b>note</b>");
  await expect(disk(page)).toHaveAttribute("data-centre", "All");
  await expect(page.locator("#families")).toContainText("docs");
  await page.getByTestId("search").fill("main.ts");
  await page.getByTestId("search").press("Enter");
  await expect(disk(page)).toHaveAttribute("data-centre", "main.ts");
  await expect(page).toHaveURL(/&tree=/);
  const copy = await context.newPage();
  await copy.goto(page.url());
  await expect(disk(copy)).toHaveAttribute("data-centre", "main.ts");
  await expect(copy.locator("#path li")).toHaveText(["All", "src", "app"]);
  expect(copy.url()).toBe(page.url());
  await page.getByTestId("own-close").click();
  await expect(disk(page)).toHaveAttribute("data-centre", "Animalia");
  await expect(page.getByTestId("time")).toBeVisible();
});

test("names from a link are shown as text, never as markup", async ({ page }) => {
  await page.goto("/");
  await openOwn(page, "root\n  <img src=x onerror=alert(1)>\n  b\n  c");
  await expect(page.locator("#children li").first()).toHaveText("<img src=x onerror=alert(1)>");
  await expect(page.locator("#figure img")).toHaveCount(0);
});

test("a tree that cannot be read is explained, and the disk stays", async ({ page }) => {
  await page.goto("/");
  await expect(disk(page)).toHaveAttribute("data-centre", "Animalia");
  await openOwn(page, "just one line");
  await expect(page.getByTestId("own-fault")).toContainText("at least three lines");
  await expect(disk(page)).toHaveAttribute("data-centre", "Animalia");
});

for (const hash of [
  "#n=1&a=0,0&r=0&t=1&tree=%00",
  "#n=99&a=0,0&r=0&t=1&tree=AAAA",
  "#n=../..&a=9,9&r=x&t=1",
]) {
  test(`a damaged link falls back to the animals: ${hash}`, async ({ page }) => {
    const problems: string[] = [];
    page.on("pageerror", (e) => problems.push(e.message));
    await page.goto(`/${hash}`);
    await expect(disk(page)).toHaveAttribute("data-centre", "Animalia");
    expect(problems).toEqual([]);
  });
}
