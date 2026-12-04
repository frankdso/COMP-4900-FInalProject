# Pac-Man adaptation on the locked test suite

**Training against G1 helped Pac-Man against that same team in both seeds. The benefit came with worse performance against the handwritten team.** The overall result changed direction between seeds when both opponents counted equally.

## What we compared

- **P0** is the original time-trained Pac-Man. It received no additional training.
- **P1** started from P0 weights and trained against the frozen PPO ghost team G1.
- **P1-Control** started from the same P0 weights and trained against the fixed handwritten coordinated team.

Each training arm used fresh optimizer and replay state, 100,000 simulation frames, and 8,284 optimizer updates on the same frame numbers. The two seeds' arm configurations differed only in the seed. The 62 archived runtime files under `Source/` and `Game/` matched byte for byte between training runs. All four trained policies had finite weights and changed all six weight and bias tensors from P0. G1 was the same silent, teacher-free seed-18002 episode-300 checkpoint for both seeds.

The [locked suite](../../../Docs/Experiments/P1LockedTestSuite.json) was saved before examining either test result. It contains 28 case slots on seven existing maze and exit layouts, with four slots per layout and new reset seeds. G1 ran separately on all 28 seeds per policy. For each Pac-Man policy, the deterministic handwritten team yielded seven physical games, one per layout. The remaining 21 handwritten slots reuse those exact outcomes for equal layout weighting. The two adaptation seeds share the same test set and G1. This tests adaptation to the pinned G1 and transfer to the specified handwritten team on familiar layouts.

## Results

An escape in 20 seconds scores −20. Running out of lives or timing out scores −240. Higher scores are better. Each cell gives **mean score (escapes out of 28 slots)**.

| Training seed | Test opponent | P0 | P1 | P1-Control | P1 − Control |
|---|---|---:|---:|---:|---:|
| 22001 | Learned G1 | -59.70 (23) | -25.46 (27) | -93.63 (19) | +68.16 |
| 22001 | Handwritten | -15.18 (28) | -78.38 (24) | -65.31 (24) | -13.07 |
| 22002 | Learned G1 | -59.70 (23) | -22.30 (27) | -64.16 (23) | +41.86 |
| 22002 | Handwritten | -15.18 (28) | -112.83 (16) | -22.29 (28) | -90.54 |

| Training seed | P1 − Control, equal opponent weight | P1 − P0, equal opponent weight | Control − P0, equal opponent weight |
|---|---:|---:|---:|
| 22001 | +27.55 | -14.48 | -42.03 |
| 22002 | -24.34 | -30.12 | -5.78 |

- Against **G1**, P1 escaped 27 of 28 rounds in each seed, compared with 23 for P0 and 19 and 23 for P1-Control. P1 was also 5.29 s and 12.82 s faster than P1-Control on the 18 and 22 cases, respectively, that both policies escaped. P1 improved over P0 by 34.24 and 37.40 score points.
- Against the **handwritten team**, seed 22001 P1 and P1-Control each escaped six layouts, and P1 took 15.24 s longer on their common escapes. Seed 22002 P1 escaped four layouts while P1-Control escaped all seven. P1 was 9.78 s faster on the four layouts both escaped. Its two eliminations and one timeout outweighed those faster times. P0 scored highest against the handwritten team and across the two equally weighted opponents in both comparisons.

The earlier [development evaluation](../P1PairDevelopment22001/Evaluation.md) used a different set of seeded case slots and gave P0 the highest score against both opponents. Keep that result separate from the locked test. On the locked G1 cases, P0 escaped 23 rounds and reproduced the same case records across the two evaluations.

## What the replay added

The four shared handwritten losses in the development comparison were repeats of one maze and exit layout. On the representative replay, P0 escaped after 9.40 s. Seed 22001 P1 returned to the same capture point after each respawn. The matched control reversed direction 404 times and eventually lost all five lives. Seed 22002 P1 also ran out of lives on that layout, and its control escaped. [Replay audit](../P1PairDevelopment22001/SharedFailureAudit.md).

## Reproducibility and scope

| Item | Recorded value |
|---|---|
| Seed 22002 training time for both arms | 1,385.34 s of a 1,800 s limit |
| Locked evaluation time | 329.28 s (22001) and 262.94 s (22002), 592.22 s total of 900 s |
| Per seed | 168 verified result slots, 105 physical games and 63 deterministic reused slots |
| Locked suite SHA-256 | `c53d5af81af8731df23bc7e62975499d75a07716d803b4b26f289d0298112043` |
| P0 SHA-256 | `b009114194525291a94cad0ada168688ce22fd31e9377e8bbcd9dd6929aa6548` |
| G1 SHA-256 | `2f452e6e6f0aa6984f824518451c35f02c5aca0ba1637a1b6fa8b0de08a8fdf5` |

Per-seed reports include mean successful times, captures, and paired escape changes. Raw episode journals, training manifests, archived source, checkpoints and hashes are preserved under the local ignored run directories. The four trained checkpoint hashes are also recorded in the verification manifest. [Seed 22001](Seed22001.md), [seed 22002](Seed22002.md), [verification manifest](../../../Docs/Version2Verification.json).

To regenerate the per-seed reports from the saved evidence:

```powershell
python -m Pivot.ReportP1Pair --run Pivot/Runs/P1LockedTest22001
python -m Pivot.ReportP1Pair --run Pivot/Runs/P1LockedTest22002
```

The experiment supports opponent-specific adaptation under this matched warm-start protocol. Two adaptation seeds, one frozen G1, and seven familiar layouts give limited evidence about general escape ability. A learned team was the treatment and a coordinated handwritten team was the control. This comparison cannot isolate which ghost behaviors produced the effect or establish emergent ghost roles. The AI assistant wrote the runner changes, ran the comparison and verified the journals and checkpoints. Human review of the interpretation and presentation remains pending.

