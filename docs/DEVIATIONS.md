# Deviations from the build plan

Everything below differs from [BUILD_PLAN.md](BUILD_PLAN.md) or settles something it left open, with the reason.

## Toolkit and site

- **CSP:** the `<meta>` tag omits `frame-ancestors`. Browsers ignore that directive there and log a console
  error, which the required zero-console-errors test rejects. The preview server sends it as a header instead.
- **MBB validator:** section 12 names `scripts/validate_mbb.py`; the appendix and `check.sh` use
  `scripts/validate_mbb.mjs`, which is the one shipped.
- **Deploy script:** Cloudflare answers HTTP 202 to an asset upload that is accepted but not the last one, and
  the appendix version stopped there. `scripts/deploy.sh` now accepts 202. It also checks that
  the live site sends its security headers, which `scripts/cf-assets.mjs` now uploads from `site/_headers`, and
  saves the fallback page before searching it: `grep -q` closed the pipe early and made `curl` fail.
- **Commit `716cc0e`** contains phase 1 (hyperbolic geometry and training) but repeats the message of the
  bootstrap commit. Correcting a pushed message needs a force-push, which the project rules forbid.

## Data

- **PyYAML** is an extra dependency: the taxonomy is a YAML file, as the plan asks.
- **The taxonomy has 2,104 nodes**, not about 1,500.
- **The second release** of the taxonomy is an edit script that restores selected textbook placements from
  around 1990. It is a real change of knowledge instead of an artificial one.
- **The module tree** depends on the Python version and on this package's own files. Result files record the
  fingerprint of every hierarchy they describe. `ptf eval` refuses a file made from a different tree, and
  `ptf compress` refuses such a run.

## Method

- **Tuned trains.** TT-SVD, with or without the planned ALS refinement, loses the hierarchy at every rank up to
  16. `ptf/tune.py` retrains the cores on the hierarchy loss. The planned pipeline stays in the benchmark as
  `baseline:tt_svd`, and `ptf compress --no-tune` still runs it.
- **Grown files** (`grow.py`, version 0.2) are an addition: the file stores the tree and the reader trains the
  vectors again with exactly rounded operations. `ours:grown` is their curve in `results/mbb.json`.
- **Tuned baselines.** Retraining helps plain tables too, so the table curves use tables that get the same
  retraining. Each geometry and format has its own rate from its own sweep. The untuned tables are in
  `results/frontier.json` as `table`.
- **Tangent coordinates.** Tables and cores are stored as tangent vectors at the origin, not as ball
  coordinates. Errors near the rim are not magnified, and every reconstruction lies inside the ball by
  construction, which replaces the planned projection step.
- **Learning rate.** One over the mean depth in the ball. Flat space has its own rule from its own sweep: 3, or
  20 from dimension 20 on, over the mean depth. Rates fall linearly after the burn-in.
- **pytest-xdist** is an extra development dependency: it runs the tests in parallel.
- **The regression test** for MAP of at least 0.9 uses the balanced tree with branching 4 and depth 4 (341
  nodes). The full depth-6 tree is part of the benchmark.
- **Distortion** is reported twice: against tree distance after the best global rescaling, and against the
  distances of the uncompressed table.
- **Two extra baselines** the plan does not ask for: the bare tree in two bits per node, which is lossless, and
  the node numbering alone. A shuffled-id control measures what the depth-first numbering contributes.
- **Extra modules:** `rng.py`, `mbb.py`, `container.py` (the `.ptf` file), `succinct.py`, `tune.py`, `disk.py`,
  `align.py`, `grow.py` and `report.py`.

## Browser

- **The disk layout is constructed, not trained.** A trained two-dimensional embedding ranks ancestors better but
  distorts tree distances far more and lets branches overlap. The site states the scores of the layout it draws.
- **Trees of the reader's own** are an addition of version 0.2, with limits on size and depth.
