# Independent G training and calibration

Both G teams started with randomly sampled movement parameters and trained solely against the three new practice Pac-Men. Each completed three generations with seven candidate screenings and 14 practice games per candidate. Training finished in 149.28 seconds. The best practice win counts across the three generations were 12, 12 and 12 for seed 31001, and 13, 13 and 14 for seed 31002. The model is a joint route controller whose parameters were learned through selection on game outcomes. [Protocol](Protocol.md)

| Ghost team | Fixed exit | Avoids traffic | Switches exit after captures or revisits | Overall wins | Clears 24-win bar |
|---|---:|---:|---:|---:|---|
| G1 benchmark | 8/10 | 2/9 | 6/9 | 16/28 | Benchmark |
| Independent G, seed 31001 | 10/10 | 5/9 | 5/9 | 20/28 | No |
| Independent G, seed 31002 | 10/10 | 5/9 | 9/9 | 24/28 | Yes |

Calibration used the exact same cases for all three ghost teams. All eight additional wins for the qualifying G over G1 came from differences across the three styles, with two more against the fixed-exit player and three more each against the other styles. The traffic-avoiding player retained four escapes against the qualifying G. All calibration results and checkpoints were verified against the locked plan. A representative seed-31002 calibration game reproduced its frame count, captures and outcome, and a rendered frame was inspected.

P0, P1 and P1-Control have not been evaluated against either G candidate. The predeclared two-team validation remains gated on two qualifiers and an explicit approval pinned by hash. The user can review a revised single-team protocol separately if they want seed 31002 to serve as the only independent opponent. That comparison would give evidence for one independent G team.

The artifacts are local under `Pivot/Runs/ValidationG/First`. Seed 31002 is `G31002.json`, SHA-256 `8642f54285ca3417fca2ba8f7771ad97dd5d748ebbbd791c67a3b4af31368df4`. The training, calibration and future validation manifests use disjoint seeds. All 115 tests passed, including the check that validation stops without approval.

## Stronger independent challengers

Two fresh populations trained on a wider practice pool, including threat reversals and traffic-aware route changes. Both completed four generations in 268.14 seconds. Seed 31003's best practice result held at 17/21. Seed 31004 improved from 12/21 to 17/21. Both final checkpoints were pinned before the new calibration.

| Frozen team | Fixed exit | Avoids traffic | Fallback exit | Wins on fresh calibration | Mean time to elimination when it won |
|---|---:|---:|---:|---:|---:|
| G1 benchmark | 5/9 | 6/10 | 5/9 | 16/28 | 11.83 s |
| Original qualified G, seed 31002 | 9/9 | 10/10 | 5/9 | 24/28 | 15.94 s |
| New G, seed 31003 | 9/9 | 10/10 | 9/9 | 28/28 | 14.50 s |
| New G, seed 31004 | 9/9 | 10/10 | 9/9 | 28/28 | 17.97 s |

Both new teams passed the 24-win threshold and eliminated all calibration Pac-Men. Their extra wins over seed 31002 were against the fallback-exit calibration style. The calibration suite contains new seeds and a rotated assignment of the same three calibration styles on familiar layouts. The win counts reached the upper limit on this suite. If all three research policies also end in elimination, the failure-inclusive objective would tie and the result should be reported as such.

The two-challenger test suite is locked in `Pivot/Runs/ValidationG/Stronger/Plan.json` and awaits explicit user approval. Neither challenger has faced P0, P1 or P1-Control. Their SHA-256 hashes are `c0b50ce0496ea54261726b52d29fa7e41a42e4260e071d8626eab61614e803c9` for seed 31003 and `7f721371059fbfc715f1ccd8e6275086204ed21bd1dcbb8ad9e7507f89a99e16` for seed 31004. All 115 tests passed.
