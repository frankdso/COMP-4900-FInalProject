# G1 continuation from episode 300

**Escape count stayed at 27 of 28.** The latest evaluated checkpoint increased penalized delay. Most of the extra time occurred after the first capture.

The run restored the original G1 seed-18002 weights, optimizer, counters and random state. It retained the frozen P0 opponent, teacher-free silent PPO, and the two-second capture cost. The training limit was 100 additional episodes, 60,000 frames, or 15 minutes.

The 60,000-frame limit stopped training after **93 additional completed episodes**, with **752 frames** in the unfinished round. The development diagnostic used **episode 392**, the last saved checkpoint after a complete PPO batch. The continuation and diagnostic took 362.28 seconds in total. The episode-400 checkpoint was never reached.

| Same 28 development cases | Episode 300 | Episode 392 |
|---|---:|---:|
| P0 escapes | 27 | 27 |
| Penalized ghost delay, seconds | 11.61 | 16.55 |
| Time before first capture or round end, seconds | 6.52 | 6.65 |
| Captures per round | 1.18 | 1.89 |
| Capture-free escapes | 12 | 4 |
| Final-life eliminations | 1 | 1 |
| Alive timeouts | 0 | 0 |

P0 was **6.04 seconds slower** on the 26 cases it escaped both times. Mean time before the first capture or round end rose by 0.13 seconds, while mean time after the first capture rose by 6.03 seconds. Capture-free escapes fell from 12 to 4. The run fell well short of the five-escape readiness target.

## Reward diagnostic

We rescored the same trajectories with different capture costs. This measures how the scoring rule values the behavior already observed. Changing the learning reward could produce different trajectories.

| Cost per capture | Episode 300 score | Episode 392 score | Difference |
|---|---:|---:|---:|
| 2 s | 11.61 | 16.55 | +4.94 |
| 5 s | 8.07 | 10.87 | +2.80 |
| 10 s | 2.18 | 1.40 | -0.77 |

A controlled reward test would train matched copies from episode 300 under the current two-second cost and a higher cost, and check whether it shifts delay before the first capture or increases alive timeouts. Both should run against the same P0 under the same budget and use a shared evaluation rubric. This diagnostic uses one trained team and a familiar development suite.

The frozen diagnostic checkpoint SHA-256 is `4b67eae241bc7ef55d7db0d896c8ce3523a2e2c9921b101e1dbeeb058d22b09c`. Round logs, checkpoints and the final learning curve are under the local ignored run directory. [Approved protocol](../../../Docs/Experiments/G1Strengthening18002Through400.json).

