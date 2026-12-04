# Frozen Pac-Man policies against independent G

The user approved the two stronger G teams as the primary opponents and the original qualified G as a secondary opponent before the first game. The approval record pins the exact three Pac-Man checkpoints, ghost checkpoints, calibration records and case plan. P1 and P1-Control both used 200,000 training frames. All 252 games completed in 128.92 seconds. [Protocol](Protocol.md#approved-validation-panel)

| Opponent | P0 escapes | P1 escapes | P1-Control escapes | Mean score P0 | Mean score P1 | Mean score P1-Control |
|---|---:|---:|---:|---:|---:|---:|
| G31003, primary | 16/28 | 20/28 | 0/28 | −111.51 | −86.49 | −240.00 |
| G31004, primary | 8/28 | 0/28 | 0/28 | −174.32 | −240.00 | −240.00 |
| G31002, secondary | 4/28 | 12/28 | 4/28 | −207.67 | −148.65 | −208.40 |

Every failed game ended in elimination. The score counts negative escape time on success and −240 on failure, so higher is better.

- **G31003:** P1 gained 20 escapes over P1-Control and improved the mean score by 153.51. Compared with P0 it gained four escapes with none lost, and took 9.58 seconds longer on the 16 common successes.
- **G31004:** Both adapted models lost all games and tied at −240. P0 escaped eight games and scored higher. This matchup distinguished P0 from the adapted policies and left the two adapted policies tied on the primary score.
- **G31002:** P1 gained 12 escapes and lost four relative to P1-Control, improving mean score by 59.75. It also gained 12 and lost four relative to P0. P1 and either reference escaped different cases, so there are no common successful games for a paired time comparison.

Across the two primary opponents, P1 escaped 20/56, P1-Control 0/56 and P0 24/56. P1's advantage over the control transferred to G31003 and also appeared in the secondary matchup. The primary panel still favors P0 over P1 when averaging escape counts or failure-inclusive scores. These results support an opponent-dependent transfer advantage for P1 over P1-Control under this training setup. The evidence comes from one matched Pac-Man training pair.

Each opponent and policy combination had identical outcome, frame count and capture count across its four seed slots within each layout. The 28 slots per matchup therefore cover seven distinct maze-and-exit conditions. The raw cases and paired results are saved locally in `Pivot/Runs/ValidationG/ApprovedPanel`, with the bound approval record at `Pivot/Runs/ValidationG/ApprovedPanel.json`. All 115 tests passed.
