import { expect, it } from "vitest";
import { motionAttribute } from "../src/motion";

it("turns animation off when reduced motion is requested", () => {
  expect(motionAttribute(true)).toBe("off");
  expect(motionAttribute(false)).toBe("on");
});
