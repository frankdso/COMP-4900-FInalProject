# P1 paired development run

Training seed 23001. Both arms started from P0 and used **100,000 frames and 8,284 optimizer updates each**. The evaluation took 463.8 seconds.

Evaluation used 28 matched cases per policy and opponent. The score is negative escape time, with -240 points for a failed round. Higher scores are better.

| Test opponent | Pac-Man | Mean score | Escapes | Mean time among escapes | Mean captures |
|---|---|---:|---:|---:|---:|
| G1 | P0 | -151.13 | 11/28 | 13.80 s | 4.07 |
| G1 | P1 | -161.98 | 10/28 | 21.55 s | 4.29 |
| G1 | P1-Control | -74.02 | 21/28 | 18.69 s | 2.75 |
| Handwritten | P0 | -14.44 | 28/28 | 14.44 s | 0.50 |
| Handwritten | P1 | -133.66 | 14/28 | 27.32 s | 0.61 |
| Handwritten | P1-Control | -17.81 | 28/28 | 17.81 s | 0.39 |

P1 minus P1-Control on the same cases

- **G1** · score -87.96, 3 gained and 14 lost escapes, escape time +4.35 s across 7 cases both escaped.
- **Handwritten** · score -115.85, 0 gained and 14 lost escapes, escape time +3.59 s across 14 cases both escaped.

Equal-weight mean score difference across the two opponents: **-101.91**.

P1 and P1-Control each have a separate comparison with P0 in the raw evaluation. Paired successful times describe cases that both policies escaped.

This run uses one training seed and recurring maze layouts on the known development suite. Use independent training seeds and a separate test suite before drawing a general conclusion.

## What the comparison supports

P1-Control had the higher failure-inclusive score against both ghost teams. Against frozen G1, it gained 13 escapes and lost three relative to P0, for ten additional escapes overall. It took 4.04 seconds longer on the eight G1 cases that both policies escaped. P1 escaped one fewer G1 case than P0 and took 12.84 seconds longer on the four shared successful cases. The extra practice against G1 did not improve this P1 checkpoint under either measure.

Against the coordinated rule-based team, P1-Control and P0 escaped all 28 cases, and P1-Control took 3.37 seconds longer on average. P1 escaped 14 of those cases. This run favors the rule-based training opponent under the tested conditions. The cause of the weaker P1 result and its repeatability with a second training seed remain open.

Training finished in 1,366.94 seconds. P1 made 34,435 decisions across 165 complete training episodes, and P1-Control made 34,160 across 141. Both arms matched all 142 reset entries in their common prefix, including the final partial episode of P1-Control. The evaluator verified the source archive, checkpoint hashes, update schedules, and frozen input identities. The local training and evaluation directories are `Pivot/Runs/P1CaptureQualified23001` and `Pivot/Runs/P1CaptureQualified23001Evaluation`. [Training protocol](Protocol.md)
