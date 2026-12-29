import { expect, type Page, test } from "@playwright/test";

const disk = (page: Page) => page.getByTestId("disk");

async function pickMove(page: Page, name: string): Promise<void> {
  const value = await page
    .getByTestId("moves")
    .locator("option", { hasText: `${name}: from` })
    .getAttribute("value");
  await page.getByTestId("moves").selectOption(value);
}

test("a moved branch flies to its new place", async ({ page }) => {
  await page.goto("/");
  await pickMove(page, "Cetacea");
  await expect(disk(page)).toHaveAttribute("data-time", "0");
  await expect(page.locator("#path li").last()).toHaveText("Laurasiatheria");
  await expect(disk(page)).toHaveAttribute("data-time", "1", { timeout: 15_000 });
  await expect(page.locator("#path li").last()).toHaveText("Artiodactyla");
  await expect(disk(page)).toHaveAttribute("data-centre", "Cetacea");
});

test("the slider switches versions and hands on the selection of a vanished group", async ({ page }) => {
  await page.goto("/");
  await page.getByTestId("time").fill("0");
  await page.getByTestId("search").fill("Insectivora");
  await page.getByTestId("search").press("Enter");
  await expect(disk(page)).toHaveAttribute("data-centre", "Insectivora");
  await page.getByTestId("time").fill("1");
  await expect(page.getByTestId("node-name")).toHaveText("Placentalia");
});

test("the address restores the exact view in a new tab", async ({ page, context }) => {
  await page.goto("/");
  await page.getByTestId("search").fill("Takahe");
  await page.getByTestId("search").press("Enter");
  await expect(disk(page)).toHaveAttribute("data-centre", "Takahē");
  await expect(page).toHaveURL(/#n=Takah/);
  const copy = await context.newPage();
  await copy.goto(page.url());
  await expect(disk(copy)).toHaveAttribute("data-centre", "Takahē");
  expect(await disk(copy).getAttribute("data-a")).toBe(await disk(page).getAttribute("data-a"));
  expect(copy.url()).toBe(page.url());
});
