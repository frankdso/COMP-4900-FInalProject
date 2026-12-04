# G1 training budget check

Both G1 teams improved from episode 100 to episode 300 on the same 28 development cases. Both reached the numerical stopping criteria. The results support using episode-300 checkpoints as candidate opponents for a matched P1 comparison. Reliable coordination and generalization remain open questions.

| Seed | Ghost score at episode 0 | Score at episode 100 | Score at episode 300 | Time before first capture or episode end, 100 → 300 | Eliminations at 0 → 100 → 300 |
|---|---:|---:|---:|---:|---:|
| 18001 | 5.93 s | 7.29 s | 15.00 s | 5.54 → 6.26 s | 2 → 0 → 2 |
| 18002 | 5.92 s | 7.74 s | 11.61 s | 4.27 → 6.52 s | 2 → 1 → 1 |

The fixed handwritten team scored 13.44 seconds. The score gain from episode 100 was +7.71 s for seed 18001 (descriptive paired bootstrap 95% interval +3.86 to +11.57 s) and +3.87 s for seed 18002 (−0.02 to +7.97 s). These intervals describe matched cases on seven recurring layouts. They give limited information about other maps or training seeds. [Numerical results and gate checks](Summary.json)

- Seed 18001's average captures per round rose from 0.46 to 2.00. Time after the first capture rose by 12.80 s per round, including zeros for rounds without a capture. Its elimination count returned to its initialization level. This makes the high score a poor basis for choosing this seed alone.
- Seed 18002's average captures per round rose from 1.14 to 1.18. Its first-event time improved more, and its final elimination count was one lower than at initialization. The common capture-free escape subset still contained only seven cases, with a mean delay increase of 0.55 s. The corresponding subset for seed 18001 contained three cases, with a mean increase of 1.53 s.
- The selected replays reproduce the recorded outcomes, frame counts, and captures. In seed 18001 case 15, P0's first capture at 2.17 s before a 6.87 s escape became a capture-free escape in 12.93 s with more longer-route choices. In seed 18002 case 4, a capture-free escape slowed from 5.93 to 8.93 s, with one additional longer-route choice. The replay archives also include the largest first-event regression for each seed. These are illustrations chosen after evaluation. Route choices and ghost proximity leave the causes of individual delays uncertain. [Seed 18001 routes](Seed18001SelectedRoutes.json) · [Seed 18002 routes](Seed18002SelectedRoutes.json)

The two fresh starts reused the original seeds, frozen P0, reward, and training settings. Each reproduced its original actor, critic, and sender weights exactly at episode 100, as well as all matched evaluation scores for that checkpoint. Seed 18001 completed 125,434 frames and 3,042 PPO updates in 847.91 worker seconds. Seed 18002 completed 118,209 frames and 2,880 updates in 801.47 worker seconds. P0 and the silent sender passed integrity checks, and each run excluded the development reset seeds from training.

Windows denied a log-file replacement at episode 189 of seed 18001. Recovery restored the saved optimizer, random state, and pending PPO observations at the completed episode boundary, then continued to 300 under the original cap. A small controlled interruption test reproduced the uninterrupted run's training history and final weights exactly. The failed attempt and the recovery provenance are preserved in the respective local run directories. All 93 repository tests passed.

Stop G1 tuning at the agreed endpoint. Keep both episode-300 checkpoints available. Seed 18002 is a reasonable first candidate for testing the P1 runner because its delays increased before the first capture and it had fewer final-life eliminations than seed 18001. Build an equal-budget comparison against the handwritten team and decide which checkpoint or checkpoints will be used before consulting test results. The P1 runner must match interaction and optimizer budgets.
