# Poincaré Tensor Fractal

> Trees fit in hyperbolic space. Then they fit in a few hundred bytes.

Hierarchies embedded in the Poincaré ball and stored in tiny files: as tensor trains, or as the bare tree from which any reader grows the same vectors, bit for bit. With an endless disk browser for 1,626 animals and their groups, or for a tree of your own.

**Live:** https://poincare-tensor-fractal.shantpaulchanditala.workers.dev

![The animal taxonomy in the Poincaré disk, with the whales moving from Laurasiatheria to Artiodactyla](docs/disk.png)

## What it is, and what it is not

The file [`animals.ptf`](site/public/data/animals.ptf) has 566 bytes. Python and your browser both grow the same 2,104 × 10 numbers from it, identical to the last bit, with a mean average precision (MAP) of 0.974. The best table that stores its numbers needs 21,087 bytes for 0.969. Four findings carry the project:

1. **The vectors of a tree need not be stored.** They say nothing that the tree does not. Training them again takes a few seconds and works everywhere, because it uses only `+ − × ÷ √`.
2. **If you do store numbers, factoring alone destroys the hierarchy.** At 5,005 bytes, a plain tensor train scores 0.234. Retraining its small factors on the hierarchy loss gives 0.954.
3. **Hyperbolic space is what makes low rank work.** The flat trains stay below 0.3 on three of the four hierarchies, and reach 0.504 on the smallest.
4. **The bare tree beats them all if ancestors are all you need.** It answers every ancestor query without error in 530 bytes. An embedding is for when you need distances or a differentiable table.

**Novelty status.** For the trains and tables we found no defensible new technique: that part is a reproduction and benchmark study. For the grown file, a search in December 2026 found the ingredients (listed under [Builds on](#builds-on)) but not the combination. A search can miss things, so treat it as unclaimed rather than proven new.

## Results

Every number comes from [`results/frontier.json`](results/frontier.json) and [`results/mbb.json`](results/mbb.json), written by `ptf bench --full --out results/mbb.json`. `ptf report` fills in the tables, and a test fails if they are out of date. Quality is mean average precision (MAP): for each node, all others are ranked by distance, and its true ancestors should come first. Sizes are whole files with 8-bit values, without labels.

### Grown, not stored

The growing recipe was tuned on `animals` and `catalogue` only; `modules` and `balanced` are a fair test of it. The other rows show where the quality comes from.

<!-- grown -->

| MAP and bytes | animals | catalogue | modules | balanced |
| --- | --- | --- | --- | --- |
| Grown from the tree | 0.973 in 566 | 0.965 in 542 | 0.990 in 200 | 0.986 in 1,407 |
| The same vectors, stored as int8 | 0.592 in 21,087 | 0.965 in 20,049 | 0.991 in 6,447 | 0.986 in 54,658 |
| Best trained and retrained table | 0.969 in 21,087 | 0.934 in 20,049 | 1.000 in 12,847 | 0.970 in 54,658 |
| Train started from the grown vectors | 0.921 in 5,005 | 0.947 in 4,863 | 0.999 in 2,900 | 0.829 in 8,117 |
| Train started from the trained table | 0.954 in 5,005 | 0.951 in 4,863 | 0.997 in 2,900 | 0.837 in 8,117 |

<!-- /grown -->

- The grown vectors beat the best stored table on all but the module tree, in a fraction of the bytes. The numbers are averages over three seeds; the committed file scores 0.974.
- **The gain comes from sprouting, not from the file format.** On three hierarchies the same vectors work just as well as a stored int8 table; they only take 32 to 39 times the space.
- On the animals the stored copy fails, and that is our table format's fault. The format keeps points 0.00001 away from the rim, and these vectors sit closer. Without that stop, 12-bit values keep 0.970 and 8-bit values 0.802.
- Tensor trains do not profit: started from the grown vectors they end up between 0.033 lower and 0.002 higher.

### Size against quality on the animal taxonomy

<!-- sizes -->

| Method | Setting | Bytes | MAP | 95% interval |
| --- | --- | --- | --- | --- |
| Hyperbolic train, tuned | rank 2 | 266 | 0.055 | 0.054 to 0.057 |
| Hyperbolic train, tuned | rank 4 | 644 | 0.794 | 0.788 to 0.800 |
| Hyperbolic train, tuned | rank 8 | 2,072 | 0.920 | 0.915 to 0.924 |
| Hyperbolic train, tuned | rank 16 | 5,005 | 0.954 | 0.950 to 0.957 |
| Grown from the tree | dim 10 | 566 | 0.973 | 0.970 to 0.975 |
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
| 512 | Hyperbolic train, tuned 0.055 | Euclidean train, tuned 0.098 (tie) | Grown from the tree 0.990 | Euclidean train, tuned 0.071 |
| 1,024 | Grown from the tree 0.973 | Grown from the tree 0.965 | Grown from the tree 0.990 | Hyperbolic train, tuned 0.501 |
| 2,048 | Grown from the tree 0.973 | Grown from the tree 0.965 | Hyperbolic train, tuned 0.994 (tie) | Grown from the tree 0.986 |
| 4,096 | Grown from the tree 0.973 | Grown from the tree 0.965 | Hyperbolic table, tuned 0.999 (tie) | Grown from the tree 0.986 |
| 8,192 | Grown from the tree 0.973 | Grown from the tree 0.965 | Hyperbolic table, tuned 1.000 | Grown from the tree 0.986 |
| 16,384 | Grown from the tree 0.973 | Grown from the tree 0.965 | Euclidean table, tuned 1.000 (tie) | Grown from the tree 0.986 |
| 32,768 | Grown from the tree 0.973 (tie) | Grown from the tree 0.965 | Euclidean table, tuned 1.000 (tie) | Grown from the tree 0.986 |

<!-- /winners -->

- The grown file wins every budget it fits on the animals, the catalogue and the balanced tree. At 32 kB on the animals its lead over the plain table is too small to call.
- On the module tree, stored numbers win from 2 kB on. That tree is so small that a plain table soon fits, and it reaches 1.000 where the grown file stops at 0.990.
- Among methods that store numbers, the hyperbolic train is best from 1 kB to 8 kB on three hierarchies; with more bytes, plain hyperbolic tables overtake it on all but the catalogue.
- At 512 bytes nothing is useful except on the module tree: the other best scores are below 0.1.
- **The bare tree is left out of this table because it would win every budget it fits.** It is exact in 164 to 1,370 bytes. A grown file is that tree plus 36 to 38 bytes.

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

## How a table grows

1. **Sprout.** Starting at the root, every child gets its parent's direction, slightly turned, and moves closer to the rim. The branches are in place before any training.
2. **Order.** 1,500 short steps of Adam, in the ball's own metric, pull ancestors ahead of strangers.
3. **No `exp`, no `log`.** Those differ between maths libraries, which is why training usually cannot be repeated exactly. With *u* = cosh *d*, the weight e<sup>−*d*</sup> equals 1 / (*u* + √(*u*² − 1)). The whole loop then needs only operations that IEEE 754 rounds identically everywhere, summed in a fixed order.
4. **Prove.** The file holds eight bytes of the table's SHA-256. A reader that rounds differently is told so instead of getting a slightly wrong table.

CI grows the file on Linux, macOS and Windows, on x64 and ARM, in Python and in JavaScript, and compares every bit.

## The disk browser

- Drag any branch to the centre and it opens. Search, the side panel and the tour do the same, and the panel works with the keyboard alone.
- **Two versions of the tree.** Slide between a textbook classification from around 1990 and today's, and watch the moved branches fly to their new place. Both versions share one layout, so nothing moves that did not change.
- **Your own tree.** Paste an indented list, file paths or the output of `tree`. It opens in the disk, grows its vectors, and downloads as a `.ptf` file that `ptf eval` reads. The text stays in your browser; a shared link carries the whole tree, compressed.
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
.venv/bin/ptf grow --dataset animals --out runs/grown.ptf      # 566 bytes
.venv/bin/ptf eval runs/grown.ptf
```

| Command | What it does |
| --- | --- |
| `ptf datasets` | lists the bundled hierarchies |
| `ptf train` | trains an embedding table, hyperbolic or Euclidean |
| `ptf compress` | factors, retrains and quantises a table into a `.ptf` file |
| `ptf grow` | writes a file that holds only the tree |
| `ptf eval` | scores a `.ptf` file; grows it first if needed |
| `ptf bench --quick` / `--full` | runs the benchmark: seconds, or about 40 minutes with 9 workers on a busy 16-thread machine |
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
- For the grown file: tree embeddings built without training ([Sala et al., 2018](https://arxiv.org/abs/1804.03329)), and training that repeats bit for bit across CPUs and GPUs ([RepDL](https://arxiv.org/abs/2510.09180), 2025).
- The [hyperbolic browser](https://doi.org/10.1145/223904.223956) (Lamping, Rao and Pirolli, 1995) and [Sarkar's construction](https://doi.org/10.1007/978-3-642-25878-7_34) (2011) for the disk.
- Tree-diff algorithms and hyperbolic visualisation for the version comparison. Its value is execution, not novelty.

## Honest limits

- To answer only "who descends from whom", store the tree: two bits per node, no loss. Embeddings earn their bytes when you need distances or a differentiable table.
- A grown file trades storage for seconds of computing, and needs the growing program. It works because these vectors describe a tree that can be stored. Vectors learned from other data cannot be regrown this way.
- The trains are scored on the hierarchy they were tuned on. This is reconstruction, not prediction of unseen links.
- The hierarchies have 639 to 5,461 nodes. We make no claim about millions of rows.
- The taxonomy is a curated reading aid, not an authority. The module tree depends on the installed Python version, so its row changes from machine to machine.

## Privacy

The site is static. Searches, clicks and pasted trees stay in your browser; there are no cookies, analytics or third-party requests. The command line works offline.

## Development

```bash
bash scripts/setup.sh   # once: Python and site dependencies, a test browser
bash scripts/check.sh   # the quality gate: Python, benchmark schema, site, deploy dry run
```

The plan is in [docs/BUILD_PLAN.md](docs/BUILD_PLAN.md), and every departure from it is in [docs/DEVIATIONS.md](docs/DEVIATIONS.md). Part of the Meaning Budget programme. MIT licence; the taxonomy file is CC0.
