# Matched P1 and P1-Control after 200,000 frames each

P1-Control completed its extra 100,000 frames in 733.76 seconds. Both extended arms used 8,284 updates per block and 16,568 in total. Each started the second block from its own saved weights with fresh replay and optimizer state. The archive verified the same maze, environment and ghost seeds over all 139 shared reset records, including the final partial control episode. [Protocol](Protocol.md)

P1 completed 172 rounds in its extra block and escaped 91 of them against learned G1. P1-Control completed 138 rounds and escaped 131 against the coordinated rule-based team. These counts come from different training opponents. The fair comparison uses the same frozen test cases and opponents for both final checkpoints.

## Fresh matched results

| Pac-Man | Escapes against G1 | G1 mean objective | Escapes against coordinated ghosts | Coordinated mean objective |
|---|---:|---:|---:|---:|
| P0 | 7/28 | −183.23 | 28/28 | −15.18 |
| P1 | 19/28 | −87.21 | 28/28 | −20.04 |
| P1-Control | 13/28 | −137.56 | 24/28 | −52.56 |

On G1, P1 gained nine escapes and lost three compared with P1-Control. It was 5.84 seconds faster on the ten G1 cases both escaped. On the coordinated team, P1 gained four escapes and lost zero, with a 1.00-second slowdown on the 24 common successes. The failure-inclusive score favored P1 by 50.35 against learned G1 and 32.52 against coordinated ghosts. P0 still escaped the coordinated team 4.86 seconds faster than P1, with all 28 escapes for both.

At the original training budget and on its original evaluation suite, P1-Control led. At equal extended budgets on these fresh cases, P1 led. This comparison supports practice against learned G1 for the two evaluated opponents under this training setup. It uses one pair of training seeds and familiar layouts. Generalization to other opponents remains open.

On the prior development suite against G1, P1-Control's extra checkpoints escaped 15, 3, 13 and 12 of 28 cases, in milestone order. The primary comparison uses the full-budget endpoints of both arms. The original 28 development cases served to inspect behavior over training.

The control endpoint is `Pivot/Runs/P1ControlExtraPractice23002/Saved/Frame100000.pt`, SHA-256 `eec175a46a6753fabcee10a37d12329a09e96079d79c5ccb9e3bf9c063f2e7df`. All 168 matched evaluations and the checkpoint manifests are saved locally under `Pivot/Runs/P1ControlExtraPractice23002`. All 113 tests passed.
