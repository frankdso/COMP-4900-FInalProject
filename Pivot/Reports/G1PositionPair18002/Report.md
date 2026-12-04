# Did a positioning bonus help G1 delay P0?

The two frozen endpoints produced 20 escapes, eight final-life eliminations and zero alive timeouts each on the same 28 development games. Neither met the milestone of at most 14 escapes and at most one elimination. The shaped team received 12.8% more gradient updates, above our declared 5% tolerance. Treat this as a feasibility result. Keep the previous G1 and P1 experiments as the project record.

| Development result | Episode-300 parent | Original reward | Position bonus |
|---|---:|---:|---:|
| Escapes / eliminations / alive timeouts | 27 / 1 / 0 | 20 / 8 / 0 | 20 / 8 / 0 |
| Mean original penalized delay (s) | 11.61 | 7.00 | 10.00 |
| Mean captures per round | 1.18 | 2.25 | 2.71 |
| Mean time to first capture or round end (s) | 6.52 | 7.25 | 6.68 |
| Mean successful escape time (s) | 14.48 | 16.10 | 21.60 |
| Maze 0 escapes / eliminations (14 games) | 14 / 0 | 11 / 3 | 7 / 7 |
| Maze 1 escapes / eliminations (14 games) | 13 / 1 | 9 / 5 | 13 / 1 |

Six original-reward escapes became eliminations under shaping, and six eliminations became escapes. P0 escaped both teams in 14 paired cases, taking 1.99 seconds longer on average against the shaped team in that subset. The apparent 5.50-second difference between the success-only means also reflects which games ended in escape. Across all cases the shaped team scored 3.00 seconds higher than the original-reward continuation, with a descriptive paired bootstrap interval from -4.95 to +10.73 seconds. Both scored below their starting checkpoint. These results cover one training seed on familiar development layouts. We did not evaluate a final test suite.

## Training and integrity

We restored both arms from the same seed-18002 episode-300 weights, optimizer and random-generator state. Both used frozen P0, silent ghost actors, zero teacher demonstrations, four-episode PPO batches and a two-second capture cost. The Position arm added `0.5 * (nextPositionScore - currentPositionScore)` in seconds before the trainer's normal division by ten. Terminal potential was zero, including at timeout. Training checked the telescoping bonus and original task score on every complete shaped episode. An eight-second smoke run covered 668 frames, three nonfinal captures and an escape. Of 57 nonfinal training respawns in complete shaped rounds, 15 had a positive shaping increment; the mean across all 57 was -0.20 s (range -0.80 to +0.32). Neither this measurement nor the escape counts establish that the ghosts learned defensive roles.

| Training cost | Original reward | Position bonus |
|---|---:|---:|
| Environment frames | 20,000 | 20,000 |
| Completed episodes / PPO batches | 31 / 7 | 32 / 8 |
| Distinct rollout frames used in PPO | 17,688 | 19,788 |
| Gradient updates | 423 | 477 |
| Frames with a ghost movement choice | 12.70% | 12.87% |
| Pending complete-episode frames / unfinished episode frames | 2,042 / 270 | 0 / 212 |
| Training / evaluation seconds | 98.7 / 71.8 | 275.7 / 74.2 |

All 31 shared completed training resets matched in order. The schedule had zero overlap with the original development resets or the 14-case positioning replication. The run stopped at the frame cap in both arms. No incomplete trajectory was converted into a terminal PPO sample. Both endpoints passed finite-parameter and frozen-P0/sender checks. The full suite passed 103 tests on Windows. Implementation and analysis were AI-assisted; human review remains pending.

## Reproduction and next decision

Run from the repository root with the original local training state and a new output directory.

```powershell
python -m Pivot.RunG1PositionPair --output Pivot/Runs/G1PositionPair18002Recheck
```

The local original output is `Pivot/Runs/G1PositionPair18002`. Its plan and source archive record the code at execution, the parent hashes, schedule and evaluation cases. Each arm contains per-game results, training history, update diagnostics and endpoint weights. Original endpoint SHA-256 is `5469bacc972e927447db9993c059e4b7828bb344da07d9c78258f9682de0385c`; Position is `931bce8c3aeb1f23dae9c85ebf49edc58e6e9b815006bb54983a729cbb59541c`. [Positioning signal and rationale](../G1PositionSignal316/Report.md)

Inspect the 12 paired development games whose outcomes flipped. Compare the timing of first contact and the available routes before it in each maze. That can distinguish early blocking from repeated captures after respawn. Any further causal reward comparison should predeclare matched optimizer exposure as well as interactions. These endpoints do not justify switching G1 or retraining P1.

## Handwritten team on the same cases

We reran the fixed `CoordinatedGhostTeam` (`balanced-exit-reservation-teacher-v2`) against the same frozen P0 on all 28 position-pilot development cases. P0 escaped 28 times, averaged 14.44 seconds and lost 0.50 lives per game. There were zero eliminations and zero alive timeouts. The mean original ghost score was 13.44 seconds. All outcomes, frame counts, capture counts and scores reproduced the archived coordinated reference. The rerun took 38.6 seconds of case evaluation.

The handwritten team and P0 gave identical outcomes, frames and captures on repeats of each of the seven layouts. The shortest escape took 9.40 seconds on maze 1 with exits 6 and 18. The longest took 35.83 seconds on maze 1 with exits 9 and 21 and included two captures. The team assigns two ghosts per exit and avoids predicted contact. This tests one particular controller. The feasibility of holding P0 alive for 120 seconds remains open. Per-game evidence is in the local run's `HandwrittenRecheck/Cases.json`. No model or reward was changed.
