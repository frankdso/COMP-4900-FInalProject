# G1 pursuit learning

The capture-feedback PPO parent was the strongest checkpoint in the preceding development study, at 10 wins out of 28. This experiment compared teacher-free parameter search with imitation from an approved pursuit teacher, followed by a separate PPO fine-tuning pass. A win required all five of P0's lives. [Protocol](Protocol.md)

| Policy | Development wins | Maze 0 | Maze 1 |
|---|---:|---:|---:|
| Prior capture-feedback PPO | 10/28 | 4/12 | 6/16 |
| Teacher-free parameter search | 11/28 | 4/12 | 7/16 |
| Handwritten pursuit teacher | 20/28 | 12/12 | 8/16 |
| First imitation pass | 12/28 | 6/12 | 6/16 |
| Final imitation pass | 22/28 | 9/12 | 13/16 |
| Imitation followed by PPO | 21/28 | 8/12 | 13/16 |

The teacher-free search evaluated seven versions of the previous actor, including the unchanged parent, on 14 training cases. The selected change went from five to six training wins and from ten to eleven development wins. The imitation actor learned from 3,209 decisions over three rounds of data collection, reached 97.4% agreement on those examples and played its own moves in the last collection pass. The PPO branch trained for 20 more games, used 9,524 frames and 228 updates, and won 15 training games.

Selection used development wins before scoring the qualification cases. The selected actor combines earlier teacher-free PPO with imitation from the pursuit teacher. The final PPO fine-tuning pass is a separate comparison. The selected checkpoint runs the sampled neural policy through the normal opponent loader. Saved examples and the teacher stay on the training side. The qualification manifest also pins the PPO variant before scoring.

## Qualification for P1

| Frozen learned policy | Fresh mixed releases | Mixed Maze 0 | Mixed Maze 1 | Fresh standard releases | Standard Maze 0 | Standard Maze 1 |
|---|---:|---:|---:|---:|---:|---:|
| Selected imitation actor | 17/28 | 5/12 | 12/16 | 19/28 | 8/12 | 11/16 |
| PPO fine-tuned variant | 18/28 | 7/12 | 11/16 | 18/28 | 8/12 | 10/16 |

Both passed the predeclared 14-win threshold and won on both mazes in each suite. All other games ended in escape. The selected model remains the one pinned from development results. The fresh comparisons use distinct reset and ghost seeds with familiar layouts and release schedules. The standard comparison uses the same cases with the standard opening so it matches P1's training environment.

The selected model is `Pivot/Runs/G1PursuitLearning/Candidate.pt`, SHA-256 `f1e989c0a6988d08d02faeff2c33c1e1a65ff7df59a0f6bc78eb172088587cef`. The export adds explicit provenance while preserving all actor, critic and sender tensors from the selected model. The independent PPO variant is `Pivot/Runs/G1PursuitLearning/PPOComparison.pt`. The [new P1 profile](../../../Docs/Experiments/P1CaptureQualifiedCandidate.json) pins the selected model and explicitly declares its training history. Existing P1 profiles still require a silent teacher-free checkpoint. The P1 arm builder verified identical starting weights, and the standard opponent loader reproduced a complete qualification game. P1 and P1-Control accumulated zero training frames and updates in that check.

The capture-qualified policy is ready as a frozen opponent for the approved capture benchmark. The earlier delay-without-elimination results retain their original objective. The result measures performance against P0 and leaves the Pac-Man adaptation effect to the paired P1 experiment. All 113 tests passed on Windows. Training and evaluation records, eligibility manifests and checkpoints are saved locally under `Pivot/Runs/G1PursuitLearning`.
