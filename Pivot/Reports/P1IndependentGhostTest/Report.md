# Pac-Man evaluation against an independently trained ghost team

**The winner changed with the Pac-Man training seed.** P1-Control had the highest score in seed 22001. P0 had the highest score in seed 22002. P1 beat the matched control in one seed and beat P0 in the other.

## How the opponent was trained

The new ghost team used seed 18003 and fresh network weights. Its only training opponent was time-trained Pac-Man seed 21001. The seed-21001 training manifest records its own seed, no checkpoint resume, and opponents from the previous ghost roster. Its weights are distinct from P0 seed 21000. Both policies use the same Double DQN family and training recipe.

The independent ghosts used the original G1 settings with a two-second capture penalty, zero demonstrations, and no messages. The fixed endpoint was episode 300. The run completed **98,271 simulation frames and 2,412 gradient updates**. The actor and critic weights changed from initialization. The sender and seed-21001 Pac-Man stayed unchanged. The episode-300 and final files contain identical model tensors.

| Development checkpoint | Penalized ghost delay | Time before first capture or round end | Eliminations |
|---|---:|---:|---:|
| Episode 0 | 9.33 s | 6.09 s | 0/28 |
| Episode 100 | 9.57 s | 6.21 s | 0/28 |
| Episode 300 | 11.39 s | 6.42 s | 3/28 |

The development score gained 2.06 s from initialization, with a descriptive paired interval of −5.06 to +7.46 s. Eliminations increased from zero to three. The checkpoint shows that the team updated through PPO. The development evidence for improved delay without elimination is mixed.

## Frozen comparison

Both saved adaptation seeds used the same new ghost checkpoint and the same 28 seeded cases across seven familiar maze and exit layouts. No test reset appeared in the ghost training history. P0 case records matched exactly across the two evaluations. All Pac-Man and ghost checkpoints stayed frozen. Successful escape scores negative elapsed time. Elimination and timeout score −240.

| Adaptation seed | Pac-Man | Mean score | Escapes | Mean time among successful escapes | Mean captures |
|---|---|---:|---:|---:|---:|
| 22001 | P0 | -33.74 | 26/28 | 17.87 s | 1.68 |
| 22001 | P1 | -30.97 | 27/28 | 23.23 s | 1.00 |
| 22001 | P1-Control | -9.84 | 28/28 | 9.84 s | 0.29 |
| 22002 | P0 | -33.74 | 26/28 | 17.87 s | 1.68 |
| 22002 | P1 | -37.55 | 26/28 | 21.98 s | 1.46 |
| 22002 | P1-Control | -41.79 | 26/28 | 26.54 s | 1.86 |

| Adaptation seed | P1 − P1-Control | P1 − P0 | P1-Control − P0 |
|---|---:|---:|---:|
| 22001 | -21.13 | +2.77 | +23.90 |
| 22002 | +4.24 | -3.81 | -8.05 |

In seed 22001, P1-Control escaped every round. In seed 22002, all three policies escaped 26 of 28 rounds, and P0 had the shortest mean time among successes. The rankings give no consistent advantage to either adaptation method on this opponent. This is one independently trained team, so the experiment cannot establish which policy would work best against learned ghost teams in general.

## Verification and reproduction

- Training and development wall time was 614.84 s. Frozen evaluations took 368.61 s total and logged 168 physical rounds.
- Frozen ghost SHA-256 is `12847ef349de7ec1e2a97226f493dc621bb42062f437bf3f64a472a1b66c8c25`. Locked test SHA-256 is `d84985b14fb53b70537ad9640fc7359d67b7e08cffc4a2ef4d82bb7f9943f7c5`.
- The original Pac-Man adaptation and evaluation results are preserved. The new result is a separate test. AI assistance implemented the experiment wiring and verified the saved evidence. Human review remains pending.

```powershell
python -m Pivot.ReportP1Pair --run Pivot/Runs/P1IndependentGhostTest22001
python -m Pivot.ReportP1Pair --run Pivot/Runs/P1IndependentGhostTest22002
```

[Training protocol](../../../Docs/Experiments/IndependentGhostTraining18003.json) · [Locked cases](../../../Docs/Experiments/P1IndependentGhostTestSuite.json) · [Seed 22001](Seed22001.md) · [Seed 22002](Seed22002.md).

