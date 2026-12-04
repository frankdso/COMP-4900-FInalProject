# P1 paired development run

Training seed 22001. Both arms started from P0 and used **100,000 frames and 8,284 optimizer updates each**. The evaluation took 522.7 seconds.

Evaluation used 28 matched cases per policy and opponent. The score is negative escape time, with -240 points for a failed round. Higher scores are better.

| Test opponent | Pac-Man | Mean score | Escapes | Mean time among escapes | Mean captures |
|---|---|---:|---:|---:|---:|
| G1 | P0 | -22.54 | 27/28 | 14.48 s | 1.18 |
| G1 | P1 | -30.23 | 26/28 | 14.09 s | 1.18 |
| G1 | P1-Control | -76.90 | 22/28 | 32.42 s | 2.21 |
| Handwritten | P0 | -14.44 | 28/28 | 14.44 s | 0.50 |
| Handwritten | P1 | -77.92 | 24/28 | 50.90 s | 2.68 |
| Handwritten | P1-Control | -62.48 | 24/28 | 32.90 s | 1.57 |

P1 minus P1-Control on the same cases

- **G1** · score +46.67, 4 gained and 0 lost escapes, escape time -18.83 s across 22 cases both escaped.
- **Handwritten** · score -15.43, 0 gained and 0 lost escapes, escape time +18.00 s across 24 cases both escaped.

Equal-weight mean score difference across the two opponents: **+15.62**.

P1 and P1-Control each have a separate comparison with P0 in the raw evaluation. Paired successful times describe cases that both policies escaped.

This run uses one training seed and recurring maze layouts on the known development suite. Use independent training seeds and a separate test suite before drawing a general conclusion.

## What the comparison supports

P1 outscored P1-Control against G1 and earned the higher score when averaging both opponents equally. P1-Control outscored P1 against the handwritten team. They escaped the same 24 cases on that team, and P1 was 18.00 seconds slower on those cases. This pattern is consistent with an advantage tied to the training opponent.

P0 had the best failure-inclusive score against each opponent. On G1, P1 was 0.85 seconds faster on the 25 cases both it and P0 escaped, with one gained escape and two lost escapes. The extra failure outweighed the time gain under the study score. On the handwritten team, both adapted policies escaped four fewer cases than P0.

Frozen evaluation reproduced both existing P0 baseline matchups on outcome, frames, and captures. The result is one training seed on the development suite. The original capped run and the evaluation-only pass are archived separately in the local ignored run directories.
