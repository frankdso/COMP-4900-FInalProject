# Replication and behavior audit

The protocol was fixed before inspecting these replication outcomes: three training seeds (7000,7001,7002),1,000 episodes per seed, unchanged shared linear REINFORCE settings and reactive-risk-v3 Pac-Man, and a new balanced500-case evaluation suite with seed70000. Seed7000 reuses the previously completed final checkpoint;7001 and7002 are independently trained from zero weights. No best seed or best intermediate checkpoint is selected.

## Running

From a locally activated virtual environment on Windows or macOS:

```sh
python -m Tools.RunGhostReplication
```

Windows without activation:

```powershell
.\.venv\Scripts\python.exe -m Tools.RunGhostReplication
```

Defaults use two spawned worker processes, supported on Windows and macOS. `--workers 1` runs sequentially. `--seeds`, `--episodes`, `--eval-episodes`, `--eval-seed`, `--reuse-checkpoint` and `--output` are configurable. Reused checkpoints must match the requested training configuration, Pac-Man hash and original core environment/policy/trainer source. A smoke run can use `--seeds 18 19 --episodes 4 --eval-episodes 2 --output Artifacts/VisualTests/ReplicationSmoke`.

Outputs default to `Artifacts/GhostReplication`. `Plan.json` records settings, the explicit suite and source hashes before starting. Each new seed saves initial/latest/final checkpoints and a complete training record. Partial training/evaluation progress reports are written periodically and replaced atomically. These are progress records, not exact interrupted-training continuation: RNG state resume is not implemented. Evaluation reports are saved separately so completed comparisons remain reviewable before the aggregate report finishes.

## Fair comparison

All evaluations share the same episode IDs, maze/exit arrangements and policy sampling seeds. Solo, random, pursuit and untrained-policy baselines each run500 episodes once; each of three final checkpoints runs another500. This is3,500 evaluation episodes plus2,000 new training episodes. Reset-seed overlap with every training run is checked. Frozen source hashes are checked at completion. Evaluation never updates a checkpoint's weights.

The new suite uses the same two mazes and seven possible exit pairs. Separate seeds provide fresh stochastic draws, not unseen-maze generalization. The old checkpoint remains the default for playback; choosing a new default based on this suite would be model selection and requires separate final evaluation.

## Behavior measurements

`BehaviorMetrics` measures Pac-Man's physical travel from its pre-step state and selected action. Travel is the lesser of movement-per-step and remaining distance to the selected node, respecting reversal and node snapping. This counts movement on capture and portal-arrival frames but excludes respawn/teleport jumps. STAY at a node counts waiting; STAY mid-corridor continues moving under the existing rules. Reversals count choosing the opposite direction, including legal turns at nodes. Prefix capture-free steps stop at the first capture.

Metrics report all-episode captures and successful-episode travel, waiting and reversals. A matched subset compares time and distance only where both untrained and learned policies allowed escape with zero captures. Positive travel/time differences in that subset suggest delay without respawn effects. This conditional subset can have selection bias and does not establish coordination, optimal routes, interception roles or a causal decomposition of every episode. Claims about coordinated strategy require additional trajectory/ablation experiments.

## Statistical interpretation

Each checkpoint gets a paired learned-minus-untrained team-credit estimate and a descriptive episode bootstrap range, using the same existing method and2,000 resamples. Team credit is elapsed time on escape/timeout and zero on final-life loss. Final-life failures, timeouts and successful escape time remain separate.

The aggregate reports mean, sample standard deviation, minimum and maximum of gains **across training seeds**, and how many seeds have positive gains. Episode counts are not substituted for the number of independent training runs. Three seeds are a small replication sample, and a positive aggregate does not prove broad generalization or learned coordination. No hyperparameters are changed based on these evaluation results.

## Completed results

All three prescribed final checkpoints improved team credit on the fresh 500-case suite. Untrained credit was 7.031 seconds; final-life losses receive zero credit.

| Training seed | Mean team credit | Gain over untrained | Escapes / 500 | Final-life losses |
|---|---:|---:|---:|---:|
| 7000 | 7.709 s | +0.678 s | 489 | 11 |
| 7001 | 7.546 s | +0.515 s | 494 | 6 |
| 7002 | 7.597 s | +0.566 s | 486 | 14 |

Across training seeds, mean gain was 0.586 seconds (8.34% of untrained credit), with sample standard deviation 0.084 seconds. All policies had zero timeouts. Descriptive paired episode bootstrap ranges for the three gains were [0.325, 1.043], [0.153, 0.861], and [0.161, 0.940] seconds. These are episode-level ranges, not uncertainty estimates over a large population of training runs.

Matched zero-capture successful pairs showed mean additional escape time of 0.147, 0.197 and 0.137 seconds, and additional travel of 14.82, 19.80 and 13.72 pixels respectively. Successful episodes had zero stationary-node waiting. This supports some delay through movement without captures; the conditional subset does not explain every episode.

An exploratory ablation, designed after inspecting direction coefficients, retained only seed7000's learned up/down/left/right weights and zeroed every other feature weight. It used the same 500 cases and yielded 7.458 seconds credit, 494 escapes and six final-life losses. Its gain over untrained was 0.427 seconds, with descriptive range [0.079, 0.785]. The full seed7000 model exceeded this ablation by 0.251 seconds, with range [-0.088, 0.571], so this experiment does not establish an advantage from the state, identity or teammate features. Simple direction preferences explain substantial improvement; learned coordination remains unproven. This was not a separately trained model and was not selected as a replacement checkpoint.

Results and provenance are in `Artifacts/GhostReplication/Report.json`, per-policy evaluation files, `EvaluationDirectionOnly.json`, `Plan.json` and `ExperimentSource.zip`. This milestone completed 2,000 new training rounds and 4,000 evaluation rounds, including the exploratory ablation. The original playback checkpoint remains unchanged. Next research work should test whether state-conditioned decisions help beyond direction bias and strengthen the frozen opponent reference before increasing algorithm complexity.

## Verification

Tests cover audit-versus-normal episode equality, node/mid-corridor STAY behavior, movement rather than respawn/portal jumps, matched comparisons, capture-free subset handling and training-seed aggregation.56 tests passed; the actual spawned two-worker smoke protocol passed on Windows. macOS execution remains unverified.
