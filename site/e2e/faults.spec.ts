import { expect, type Page, test } from "@playwright/test";

const disk = (page: Page) => page.getByTestId("disk");
const settled = (page: Page) => expect(disk(page)).toHaveAttribute("data-settled", "true");

/** The centre of the disk in page coordinates, scrolled into view. */
async function middle(page: Page): Promise<{ x: number; y: number }> {
  await disk(page).scrollIntoViewIfNeeded();
  const box = await disk(page).boundingBox();
  if (!box) throw new Error("the disk is not visible");
  return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
}

test("the disk works without its font", async ({ page }) => {
  await page.route("**/*.woff*", (route) => route.abort());
  await page.goto("/");
  await expect(disk(page)).toHaveAttribute("data-centre", "Animalia");
});

test("a part that cannot be loaded says so, and the other part works", async ({ page }) => {
  await page.route("**/data/frontier.json", (route) => route.abort());
  await page.goto("/");
  await expect(page.getByTestId("summary")).toContainText("could not be loaded");
  await expect(disk(page)).toHaveAttribute("data-centre", "Animalia");
  await page.unrouteAll();
  await page.route("**/data/disk.json", (route) => route.abort());
  await page.reload();
  await expect(page.locator("#node-facts")).toContainText("could not be loaded");
  await expect(page.getByTestId("summary")).toContainText("MAP");
});

test("a failure at the end of growing is reported", async ({ page }) => {
  await page.route("**/worker*.js", async (route) => {
    const response = await route.fetch();
    const body = `Object.defineProperty(globalThis, "crypto", { value: {} });${await response.text()}`;
    await route.fulfill({ response, body });
  });
  await page.goto("/");
  await page.getByText("Explore a tree of your own").click();
  await page.getByTestId("own-text").fill("a\n  b\n  c");
  await page.getByTestId("own-open").click();
  await expect(page.getByTestId("grow-start")).toHaveText("Grow 3 × 10 numbers");
  await page.getByTestId("grow-start").click();
  await expect(page.getByTestId("grow")).toHaveAttribute("data-state", "failed", { timeout: 25_000 });
  await expect(page.getByTestId("grow-start")).toBeEnabled();
});

test("dragging on the way back to the root is not undone", async ({ page }) => {
  await page.goto("/");
  await settled(page);
  await page.getByTestId("search").fill("Lion");
  await page.getByTestId("search").press("Enter");
  await expect(disk(page)).toHaveAttribute("data-centre", "Lion");
  await page.getByTestId("home").click();
  const { x, y } = await middle(page); // after the click, which may scroll the page
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.waitForTimeout(100);
  await page.mouse.move(x + 60, y + 10, { steps: 4 });
  await page.waitForTimeout(150);
  await page.mouse.up();
  await settled(page);
  await page.waitForTimeout(300);
  // The flight had only begun, so the view must still be far from the root; the drag itself is short.
  const [re, im] = ((await disk(page).getAttribute("data-a")) ?? "").split(",").map(Number);
  expect(Math.hypot(re as number, im as number)).toBeGreaterThan(0.5);
});

test("a second finger does not pull the disk, and a cancelled touch selects nothing", async ({ page }) => {
  await page.goto("/");
  await settled(page);
  const { x, y } = await middle(page);
  const touch = (type: string, pointerId: number, dx: number) =>
    disk(page).evaluate(
      (canvas, [kind, id, clientX, clientY]) => {
        canvas.setPointerCapture = () => {};
        const init = { pointerId: id, isPrimary: id === 1, clientX, clientY, pointerType: "touch" };
        canvas.dispatchEvent(new PointerEvent(kind, { ...init, button: 0 }));
      },
      [type, pointerId, x + dx, y] as const,
    );
  await touch("pointerdown", 1, 0);
  await touch("pointerdown", 2, 150);
  await touch("pointermove", 2, 160);
  await touch("pointerup", 2, 160);
  expect(await disk(page).getAttribute("data-a")).toBe("0,0");
  await touch("pointercancel", 1, 0);
  await settled(page);
  await expect(page).not.toHaveURL(/&a=(?!0,0&)/);
});

test("the last tree asked for wins, however long an earlier link takes to unpack", async ({ page }) => {
  await page.addInitScript(() => {
    const Native = window.DecompressionStream;
    window.DecompressionStream = class extends Native {
      constructor(format: CompressionFormat) {
        super(format);
        const slow = new TransformStream({
          start: () => new Promise<void>((resolve) => setTimeout(resolve, 800)),
        });
        const readable = super.readable.pipeThrough(slow);
        Object.defineProperty(this, "readable", { value: readable });
      }
    };
  });
  await page.goto("/");
  await settled(page);
  await page.getByText("Explore a tree of your own").click();
  await page.getByTestId("own-text").fill("first\n  b\n  c");
  await page.getByTestId("own-open").click();
  await expect(disk(page)).toHaveAttribute("data-centre", "first");
  await expect(page).toHaveURL(/&tree=/);
  const link = new URL(page.url()).hash;
  await page.getByTestId("own-close").click();
  await expect(disk(page)).toHaveAttribute("data-centre", "Animalia");
  await page.evaluate((hash) => {
    window.location.hash = hash;
  }, link);
  await page.getByTestId("own-text").fill("second\n  b\n  c");
  await page.getByTestId("own-open").click();
  await expect(disk(page)).toHaveAttribute("data-centre", "second");
  await page.waitForTimeout(1200);
  await expect(disk(page)).toHaveAttribute("data-centre", "second");
});
