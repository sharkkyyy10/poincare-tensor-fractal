import { expect, type Page, test } from "@playwright/test";

const name = (page: Page) => page.getByTestId("node-name");
const disk = (page: Page) => page.getByTestId("disk");

async function ready(page: Page): Promise<void> {
  await page.goto("/");
  await expect(disk(page)).toHaveAttribute("data-centre", "Animalia");
}

test("dragging re-centres the disk", async ({ page }) => {
  await ready(page);
  const before = await disk(page).getAttribute("data-a");
  await disk(page).scrollIntoViewIfNeeded();
  const box = await disk(page).boundingBox();
  if (!box) throw new Error("the disk has no box");
  const [x, y] = [box.x + box.width / 2, box.y + box.height / 2];
  // Pull the lower right of the disk, where Bilateria sits, to the centre.
  await page.mouse.move(x + box.width * 0.1, y + box.height * 0.13);
  await page.mouse.down();
  await page.mouse.move(x, y, { steps: 12 });
  await page.waitForTimeout(120);
  await page.mouse.up();
  await expect(disk(page)).toHaveAttribute("data-centre", "Bilateria");
  expect(await disk(page).getAttribute("data-a")).not.toBe(before);
});

test("search animates to the node", async ({ page }) => {
  await ready(page);
  await page.getByTestId("search").fill("snow leopard");
  await page.getByTestId("search").press("Enter");
  await expect(disk(page)).toHaveAttribute("data-settled", "false");
  await expect(disk(page)).toHaveAttribute("data-centre", "Snow leopard");
  await expect(name(page)).toHaveText("Snow leopard");
  await expect(page.locator("#path")).toContainText("Felidae");
});

test("reduced motion jumps instead of animating", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await ready(page);
  await page.getByTestId("search").fill("Cetacea");
  await page.getByTestId("search").press("Enter");
  expect(await disk(page).getAttribute("data-centre")).toBe("Cetacea");
});

test("the panel navigates with the keyboard alone", async ({ page }) => {
  await ready(page);
  await page.locator("#children button", { hasText: "Bilateria" }).focus();
  await page.keyboard.press("Enter");
  await expect(name(page)).toHaveText("Bilateria");
  await page.locator("#path button", { hasText: "Animalia" }).press("Enter");
  await expect(name(page)).toHaveText("Animalia");
});

test("an unknown name is reported and moves nothing", async ({ page }) => {
  await ready(page);
  await page.getByTestId("search").fill("unicorn");
  await page.getByTestId("search").press("Enter");
  await expect(name(page)).toHaveText("Animalia");
  expect(await page.getByTestId("search").evaluate((e: HTMLInputElement) => e.validationMessage)).toContain(
    "name",
  );
});
