# G1 pilot replication

Both 100-episode G1 runs improved their mean score on the same 28 development cases. The reasons differed. Seed 18001 saved 1.43 seconds per case in capture penalties while credited delay fell by 0.06 seconds. Seed 18002 gained 1.68 seconds of credited delay and saved 0.14 seconds in capture penalties.

| Training seed | Initial ghost score | Episode 100 score | Paired change (descriptive 95% interval) | Escape time change on cases escaped by both checkpoints |
|---|---:|---:|---:|---:|
| 18001 | 5.93 s | 7.29 s | +1.36 s (−0.51 to +3.53) | −0.64 s (26 cases) |
| 18002 | 5.92 s | 7.74 s | +1.83 s (−0.92 to +4.58) | +1.81 s (25 cases) |

The handwritten coordinated team scored 13.44 seconds on that suite. Eliminations fell from two to zero cases for seed 18001 and from two to one for seed 18002. Mean score changes were positive on maze index 1 for both seeds. On maze index 0, the changes were −0.15 s and +0.32 s, respectively. Both paired intervals include zero. With two training seeds and repeated layouts in a development suite, the data leave the durability and cause of the score gains open.

The route audit reproduced all 84 logged outcomes, frame counts, and capture counts from seed 18002. Time until first capture, escape, or timeout went up by 1.22 s in seed 18001 and went down by 0.05 s in seed 18002. In seed 18002 the mean time after first capture rose by 1.24 s per round, including zero for rounds without captures. In the 11 cases with a capture-free escape against both seed 18002 checkpoints, escape took 0.28 s longer on average. That subset is defined by observed outcomes. Overall, the gains give limited evidence of repeatable blocking before the first capture. [Seed 18001 route audit](G1TeacherFreePilotSeed18001/Review/RouteReplay.md) · [Seed 18002 replay data](G1TeacherFreePilotSeed18002/RouteReplay.json)

Each run started from independently initialized ghosts and used the same frozen P0, 2-second capture cost, training settings and case seeds. Both finished 100 episodes within the 360,000-frame and 30-minute caps. Seed 18002 used 27,770 frames and 696 PPO updates in 351 seconds including evaluation. Its zero reset-seed overlaps, unchanged P0 and finite weights are recorded in the run report. [Seed 18001 report](G1TeacherFreePilotSeed18001/Review/Report.txt) · [Seed 18002 report](G1TeacherFreePilotSeed18002/Report.txt) · [Replication protocol](../../Docs/Experiments/G1TeacherFreeReplication18002.json)

To train a fresh copy under the second seed's settings, use a new output directory.

```powershell
python -m Pivot.RunG1Pilot --config Docs/Experiments/G1TeacherFreeReplication18002.json --output Pivot/Runs/G1Seed18002Reproduction
```

To watch case 3 from the first run, use the saved episode-100 checkpoint and the original development suite seed. Use a new output directory each time.

```powershell
python -m Tools.ReplayPacmanTime --checkpoint Artifacts/PacmanTimeRuns/PilotV3Seed21000/FinalPacman.pt --opponent frozenLearned --ghost-checkpoint Pivot/Runs/G1TeacherFreePilotSeed18001/Episode100.pt --seed 119000000 --case 3 --output Artifacts/VisualTests/WatchG1Case3
```

Replace `Episode100.pt` with `Episode0.pt` and use a new output folder to watch the matching round before training.
