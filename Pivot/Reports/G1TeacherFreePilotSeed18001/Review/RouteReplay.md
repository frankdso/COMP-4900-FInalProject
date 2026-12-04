# G1 route replay

The trained ghosts delayed the end of Pac-Man's first life by **1.22 seconds on average**, and captures became less frequent. On the 11 matched cases where Pac-Man escaped without a capture against either checkpoint, the mean escape delay was **0.20 seconds**. The handwritten team produced much more pre-capture delay and more choices of longer routes.

| Team | Time until first capture, escape, or timeout | Time after first capture¹ | Cases with captures | Longer junction choices per round² |
|---|---:|---:|---:|---:|
| G1 at initialization | 4.32 s | 5.48 s | 15/28 | 0.82 |
| G1 after 100 episodes | 5.54 s | 2.68 s | 9/28 | 1.32 |
| Handwritten coordinated | 10.07 s | 4.37 s | 11/28 | 5.89 |

¹ Averaged over all 28 cases, including zero for capture-free rounds. This includes everything that happens after the first capture, including later movement and any further captures.

² Counted before the first capture, escape, or timeout. A junction has at least three legal movement directions. A choice counts when the selected corridor adds at least one tile of shortest graph distance to either exit compared with the shortest legal corridor. The reset frame is omitted because the replay stores observations after each step.

Compared with the initial ghosts, the end of the first life came later in 14 cases, earlier in four, and at the same time in ten. It came later on average on both maps (+0.65 s on maze index 0 and +1.79 s on maze index 1). In the 11 cases with a capture-free escape against both checkpoints, escape took longer in three, was faster in one, and took the same time in seven. This subset depends on the observed outcomes, so it is descriptive.

Case 3 illustrates the ambiguity. Pac-Man initially escaped in 6.30 s. Against the trained ghosts, he went up and back through the same junction before his first capture at 7.50 s. At 6.70 s he paused at (144, 64) while Inky approached along that row. The replay shows hesitation and a repeated route, with a ghost approaching later in the sequence. It leaves the cause of the earlier reversals open. The handwritten ghosts held Pac-Man for 12.00 s in this case with zero captures. In case 19, Pac-Man's first capture was at 1.90 s and the initial ghosts eliminated him. He escaped against the trained ghosts in 5.00 s without a capture or a longer junction choice. This is one way first-life time can rise when blocking stays weak.

All 84 replays matched the logged frame count, outcome, and capture count. The analyzer checks P0 and ghost checkpoint hashes and reuses the original development cases and frozen policies. Choices and proximity are exploratory behavior measures. Claims about interception would require checking the timing and legal movement of both sides at the junction. The case-level results, definitions, and input hashes are in [RouteReplay.json](RouteReplay.json).

The smallest follow-up training experiment is one independent seed (18002) with the original teacher-free, silent protocol. Use the same frozen P0, 2-second capture cost, 100-episode, 360,000-frame, and 30-minute caps, and 28-case development evaluation. Compare episode 100 with that run's own initialization using the penalized score, capture rates, first-life time, and route measures. The first pilot had movement choices on only 13% of simulation frames, so it remains worth checking how much meaningful practice these short runs provide. A second seed would show whether the pattern recurs under the current setup before changing how the trainer assigns credit. This follow-up requires approval.

From the repository root with the original local pilot files available, choose a fresh output filename.

```text
python -m Pivot.AnalyzeG1Routes --run Pivot/Runs/G1TeacherFreePilotSeed18001 --output Pivot/Reports/G1TeacherFreePilotSeed18001/Review/RouteReplay.reproduced.json
```
