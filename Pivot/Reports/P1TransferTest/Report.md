# Pac-Man transfer to new adaptation opponents

**P1 scored higher than P1-Control in both training seeds when the two transfer opponents counted equally. The winner on each individual opponent changed between seeds. P0 had the highest combined score in both comparisons.**

## Design

This follow-up asks which training opponent better prepared Pac-Man for opponents it did not face during adaptation. The two adaptation arms started from the same P0 weights and each used 100,000 simulation frames and 8,284 updates. P1 trained against G1 seed 18002. P1-Control trained against the coordinated handwritten team. This evaluation used the same saved Pac-Man checkpoints as the [previous locked test](../P1LockedTest/Report.md). All policies were frozen.

- **Learned seed 18001**, episode 300. An independently trained silent PPO team from the same training procedure as G1, with the same frozen P0 as its training opponent.
- **Pursuit.** The fixed greedy pursuit baseline. Both P1 and P1-Control inherited prior pursuit experience in the same original P0 weights. Pursuit was excluded from both adaptation arms.

The opponents, score and 28 case slots were locked before either run. The test used fresh reset seeds on seven familiar maze and exit layouts, with four slots per layout. Learned ghosts played 28 separate seeded rounds per policy. Pursuit is deterministic, so we ran each of its seven layouts once per policy and recorded each outcome in its four slots. Each layout gets the same weight. [Locked test manifest](../../../Docs/Experiments/P1TransferTestSuite.json).

## Results

Higher mean scores are better. A successful round scores negative escape time. A timeout or elimination scores −240. The values in parentheses are escapes out of 28 seeded episodes for the learned team and escapes out of seven distinct layouts for pursuit.

| Training seed | Test opponent | P0 | P1 | P1-Control | P1 − Control |
|---|---|---:|---:|---:|---:|
| 22001 | Learned seed 18001 | -27.72 (27/28) | -49.74 (26/28) | -10.30 (28/28) | -39.45 |
| 22001 | Pursuit | -7.22 (7/7) | -48.69 (6/7) | -110.39 (4/7) | +61.70 |
| 22002 | Learned seed 18001 | -27.72 (27/28) | -43.15 (26/28) | -77.32 (22/28) | +34.17 |
| 22002 | Pursuit | -7.22 (7/7) | -77.83 (5/7) | -75.62 (5/7) | -2.20 |

| Training seed | P1 − Control | P1 − P0 | Control − P0 |
|---|---:|---:|---:|
| 22001 | +11.13 | -31.74 | -42.87 |
| 22002 | +15.98 | -43.02 | -59.00 |

The second table weights both opponents equally within each training seed.

- **Seed 22001.** Against learned seed 18001, the control escaped two more episodes and was 24.96 seconds faster on episodes both escaped. P1 made up that deficit against pursuit by escaping six layouts versus the control's four.
- **Seed 22002.** Against learned seed 18001, P1 escaped four more episodes and was 7.85 seconds faster on episodes both escaped. Against pursuit, each escaped five layouts and the control had a slightly better mean score.

The equal-weight result favors learned-opponent training over the matched control on this two-team panel. The combined P0 comparison shows that both adaptations regressed relative to the original Pac-Man on this panel. The prior locked test established an advantage for P1 against its own G1 in both seeds. Here, the advantage against the independent learned team occurred in one seed, and both P1 runs trailed P0 against that team. Together these results support specific adaptation to the training G1 and a relative transfer advantage averaged over the two selected opponents. Evidence for broader improvement is limited by two adaptation seeds, familiar layouts, one new independently learned team of the same family and one deterministic pursuit opponent.

## Reproduce from saved evidence

```powershell
python -m Pivot.ReportP1Pair --run Pivot/Runs/P1TransferTest22001
python -m Pivot.ReportP1Pair --run Pivot/Runs/P1TransferTest22002
```

The two evaluations took **524.63 seconds** total of a 900-second shared budget and produced 168 verified case slots per seed, including 105 physical games. The input checkpoints matched the recorded hashes and the original Pac-Man produced identical case records across seeds. The manifest SHA-256 is `30c8fc52c92a0b03442746b7c786a4ee75a0d7ebdb12da907c9a69c041045fb9`. The AI assistant adapted the evaluator, ran the tests and verified the journals. Human interpretation review remains pending.

[Seed 22001 details](Seed22001.md) · [Seed 22002 details](Seed22002.md) · [Verification manifest](../../../Docs/Version2Verification.json).

