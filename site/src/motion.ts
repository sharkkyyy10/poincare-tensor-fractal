/** Mirror the reduced-motion preference on <html data-motion>, and report whether animation is allowed. */
export function motionAttribute(reduced: boolean): "on" | "off" {
  return reduced ? "off" : "on";
}

export function watchMotion(): () => boolean {
  const query = window.matchMedia("(prefers-reduced-motion: reduce)");
  const apply = () => {
    document.documentElement.dataset.motion = motionAttribute(query.matches);
  };
  query.addEventListener("change", apply);
  apply();
  return () => !query.matches;
}
