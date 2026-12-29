# Poincaré Tensor Fractal

> Trees fit in hyperbolic space. Then they fit in a few kilobytes.

Hierarchies embedded in the Poincaré ball, factored with tensor trains, retrained and stored in small files, with an endless disk browser for 1,626 animals and the groups they belong to.

**Live:** https://poincare-tensor-fractal.shantpaulchanditala.workers.dev

![The animal taxonomy in the Poincaré disk, with the whales moving from Laurasiatheria to Artiodactyla](docs/disk.png)

## What it is, and what it is not

A tuned hyperbolic tensor train stores the ancestor structure of 2,104 animals and groups in 5,005 bytes with a mean average precision (MAP) of 0.954. The same pipeline in flat space reaches 0.277 in 6,761 bytes. Three findings carry the project:

1. **Factoring alone destroys the hierarchy.** At the same 5,005 bytes, plain TT-SVD scores 0.234. Retraining the small factors on the hierarchy loss brings it back.
2. **Hyperbolic space is what makes low rank work.** The flat trains stay below 0.3 on three of the four hierarchies, and reach 0.509 on the smallest.
3. **The bare tree beats them all if ancestors are all you need.** It answers every ancestor query without error in 530 bytes. An embedding is for when you need distances or a differentiable table.

Novelty status: we found no defensible new technique here; this is a reproduction and benchmark study.

## Results

Every number comes from [`results/frontier.json`](results/frontier.json) and [`results/mbb.json`](results/mbb.json), written by `ptf bench --full --out results/mbb.json`. `ptf report` fills in the tables, and a test fails if they are out of date. Quality is mean average precision (MAP): for each node, all others are ranked by distance, and its true ancestors should come first. Sizes are whole files with 8-bit values, without labels.

### Size against quality on the animal taxonomy

<!-- sizes -->

| Method | Setting | Bytes | MAP | 95% interval |
| --- | --- | --- | --- | --- |
| Hyperbolic train, tuned | rank 2 | 266 | 0.055 | 0.054 to 0.057 |
| Hyperbolic train, tuned | rank 4 | 644 | 0.794 | 0.788 to 0.800 |
| Hyperbolic train, tuned | rank 8 | 2,072 | 0.920 | 0.915 to 0.924 |
| Hyperbolic train, tuned | rank 16 | 5,005 | 0.954 | 0.950 to 0.957 |
| Hyperbolic train, TT-SVD only | rank 2 | 266 | 0.036 | 0.034 to 0.037 |
| Hyperbolic train, TT-SVD only | rank 4 | 644 | 0.053 | 0.051 to 0.056 |
| Hyperbolic train, TT-SVD only | rank 8 | 2,072 | 0.089 | 0.087 to 0.092 |
| Hyperbolic train, TT-SVD only | rank 16 | 5,005 | 0.234 | 0.230 to 0.238 |
| Euclidean train, tuned | rank 2 | 286 | 0.047 | 0.045 to 0.049 |
| Euclidean train, tuned | rank 4 | 684 | 0.070 | 0.068 to 0.072 |
| Euclidean train, tuned | rank 8 | 2,152 | 0.118 | 0.115 to 0.121 |
| Euclidean train, tuned | rank 16 | 6,761 | 0.277 | 0.273 to 0.282 |
| Hyperbolic table, tuned | dim 2 | 4,255 | 0.295 | 0.290 to 0.301 |
| Hyperbolic table, tuned | dim 5 | 10,567 | 0.963 | 0.960 to 0.965 |
| Hyperbolic table, tuned | dim 10 | 21,087 | 0.969 | 0.966 to 0.972 |
| Hyperbolic table, tuned | dim 20 | 42,127 | 0.968 | 0.965 to 0.970 |
| Euclidean table, tuned | dim 2 | 4,255 | 0.070 | 0.068 to 0.072 |
| Euclidean table, tuned | dim 5 | 10,567 | 0.130 | 0.127 to 0.133 |
| Euclidean table, tuned | dim 10 | 21,087 | 0.197 | 0.193 to 0.201 |
| Euclidean table, tuned | dim 20 | 42,127 | 0.729 | 0.723 to 0.736 |
| The bare tree, 2 bits per node | lossless | 530 | 1.000 | 1.000 to 1.000 |

<!-- /sizes -->

The tuned train at rank 8 scores 0.920 in a tenth of the bytes that the tuned 10-dimensional table needs for 0.969. More bytes do buy more quality: from about 10 kB on, the plain table is ahead.

### Which embedding wins at each budget

The largest measured file of each method that fits the budget competes. "Tie" means that the winner's 95% interval touches the runner-up's.

<!-- winners -->

| Budget (bytes) | animals | catalogue | modules | balanced |
| --- | --- | --- | --- | --- |
| 512 | Hyperbolic train, tuned 0.055 | Euclidean train, tuned 0.098 (tie) | Hyperbolic train, tuned 0.953 | Euclidean train, tuned 0.071 |
| 1,024 | Hyperbolic train, tuned 0.794 | Hyperbolic train, tuned 0.769 | Hyperbolic train, tuned 0.953 | Hyperbolic train, tuned 0.501 |
| 2,048 | Hyperbolic train, tuned 0.794 | Hyperbolic train, tuned 0.895 | Hyperbolic train, tuned 0.994 | Hyperbolic train, tuned 0.501 |
| 4,096 | Hyperbolic train, tuned 0.920 | Hyperbolic train, tuned 0.895 | Hyperbolic table, tuned 0.999 | Hyperbolic train, tuned 0.723 |
| 8,192 | Hyperbolic train, tuned 0.954 | Hyperbolic train, tuned 0.951 | Hyperbolic table, tuned 1.000 | Hyperbolic train, tuned 0.837 |
| 16,384 | Hyperbolic table, tuned 0.963 | Hyperbolic train, tuned 0.951 | Hyperbolic table, tuned 1.000 (tie) | Hyperbolic train, tuned 0.837 |
| 32,768 | Hyperbolic table, tuned 0.969 | Hyperbolic train, tuned 0.951 | Hyperbolic table, tuned 1.000 (tie) | Hyperbolic table, tuned 0.941 |

<!-- /winners -->

- The hyperbolic train wins from 1 kB to 8 kB on three hierarchies, and to 2 kB on the module tree. That tree is so small that a plain table soon fits.
- At 512 bytes the flat train is nominally ahead on two hierarchies, but no method is useful there: the best score is below 0.1. The exception is the module tree, at 0.953.
- With enough bytes, tuned hyperbolic tables win on three hierarchies. The catalogue is the exception.
- **The bare tree is left out of this table because it would win every budget it fits.** It is exact in 164 to 1,370 bytes.

### Do continued fractions help?

Each value of the tuned factors is stored as a continued fraction with capped quotients, and compared with plain formats at equal quality (at most 0.002 MAP lower).

<!-- fractions -->

| To match | its bits | continued fractions need (median) | best plain format needs (median) | matched | fewer bits than the format |
| --- | --- | --- | --- | --- | --- |
| int5 | 5 | 8.2 | 5.0 | 16 of 16 | 0 of 16 |
| int6 | 6 | 10.1 | 6.0 | 16 of 16 | 0 of 16 |
| int7 | 7 | 12.2 | 7.0 | 16 of 16 | 0 of 16 |
| int8 | 8 | 12.2 | 8.0 | 16 of 16 | 0 of 16 |
| fp16 | 16 | 14.2 | 8.0 | 16 of 16 | 16 of 16 |

<!-- /fractions -->

**No.** Continued fractions never matched an integer format with fewer bits: 0 of 64 cases. They do beat fp16, but so does int8, with 8 bits instead of about 14. This is what theory predicts: for a typical number, each quotient carries 3.42 bits of precision and has an entropy of 3.42 bits, so even a perfect code only breaks even.

### What the node order contributes

Ids are depth-first, so a node's number already says something about its place. The same train with shuffled ids:

<!-- order -->

| Rank | Bytes | MAP, depth-first ids | MAP, shuffled ids |
| --- | --- | --- | --- |
| 2 | 266 | 0.055 | 0.041 |
| 4 | 644 | 0.794 | 0.639 |
| 8 | 2,072 | 0.920 | 0.714 |
| 16 | 5,005 | 0.954 | 0.801 |

<!-- /order -->

Shuffling costs 0.15 to 0.21 MAP from rank 4 on. Guessing the ids just before a node as its ancestors scores 0.099 with no file at all. If your ids are arbitrary, expect the shuffled column, or store the order and count its bytes.

## The disk browser

- Drag any branch to the centre and it opens. Search, the side panel and the tour do the same, and the panel works with the keyboard alone.
- **Two versions of the tree.** Slide between a textbook classification from around 1990 and today's, and watch the moved branches fly to their new place. Both versions share one layout, so nothing moves that did not change.
- **Exact links.** The address holds the full view: node, position, rotation and version.
- The layout is constructed, not trained; the page states its scores.

The version comparison is on by default. Build with `MOONSHOT=0` to leave it out.

## Quickstart

Needs Python 3.11 or newer and Node 22 or newer.

```bash
bash scripts/setup.sh
.venv/bin/ptf train --dataset animals --dim 10 --out runs/animals.pt
.venv/bin/ptf compress runs/animals.pt --tt-rank 8 --quant int8 --out runs/animals.ptf
.venv/bin/ptf eval runs/animals.ptf
```

| Command | What it does |
| --- | --- |
| `ptf datasets` | lists the bundled hierarchies |
| `ptf train` | trains an embedding table, hyperbolic or Euclidean |
| `ptf compress` | factors, retrains and quantises a table into a `.ptf` file |
| `ptf eval` | scores a `.ptf` file |
| `ptf bench --quick` / `--full` | runs the benchmark: seconds, or 17 minutes with 13 workers on 16 threads |
| `ptf report` | writes the conclusions, the site's copies and the tables above |
| `ptf export-disk` | builds the browser's data |

## How it works

1. **Embed.** Riemannian SGD in the Poincaré ball: every node should be closer to its ancestors than to ten sampled strangers. A Euclidean twin uses the same loss, sampler and schedule, with its own learning rate.
2. **Factor.** The table is stored as tangent vectors at the origin. Row numbers become three digits, and TT-SVD replaces the table with four small cores.
3. **Tune.** TT-SVD minimises squared error, which is the wrong goal here. Adam moves the cores to minimise the hierarchy loss instead. The plain tables in the comparison get the same retraining.
4. **Store.** Values are quantised per core and bit-packed into a `.ptf` file. Scores are computed from the decoded file.

## Builds on

- [Poincaré embeddings](https://arxiv.org/abs/1705.08039) (Nickel and Kiela, 2017) and [hyperbolic entailment cones](https://arxiv.org/abs/1804.01882) (Ganea et al., 2018).
- [Tensor-train decomposition](https://doi.org/10.1137/090752286) (Oseledets, 2011) and TT-compressed embedding tables ([Hrinchuk et al., 2019](https://arxiv.org/abs/1901.10787); [TT-Rec](https://arxiv.org/abs/2101.11714), 2021).
- Low-bit quantisation of embeddings.
- The [hyperbolic browser](https://doi.org/10.1145/223904.223956) (Lamping, Rao and Pirolli, 1995) and [Sarkar's construction](https://doi.org/10.1007/978-3-642-25878-7_34) (2011) for the disk.
- Tree-diff algorithms and hyperbolic visualisation for the version comparison. Its value is execution, not novelty.

## Honest limits

- To answer only "who descends from whom", store the tree: two bits per node, no loss. Embeddings earn their bytes when you need distances or a differentiable table.
- The trains are scored on the hierarchy they were tuned on. This is reconstruction, not prediction of unseen links.
- The hierarchies have 639 to 5,461 nodes. We make no claim about millions of rows.
- The taxonomy is a curated reading aid, not an authority. The module tree depends on the installed Python version, so its row changes from machine to machine.

## Privacy

The site is static. Searches and clicks stay in your browser; there are no cookies, analytics or third-party requests. The command line works offline.

## Development

```bash
bash scripts/setup.sh   # once: Python and site dependencies, a test browser
bash scripts/check.sh   # the quality gate: Python, benchmark schema, site, deploy dry run
```

The plan is in [docs/BUILD_PLAN.md](docs/BUILD_PLAN.md), and every departure from it is in [docs/DEVIATIONS.md](docs/DEVIATIONS.md). Part of the Meaning Budget programme. MIT licence; the taxonomy file is CC0.
