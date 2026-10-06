# First ghost-learning experiment

This spike trains four ghosts against a fixed hand-written Pac-Man opponent. It is a first learning baseline, not a completed MARL research result.

## Algorithm and separation

`Source/Policies/LearnedGhostPolicy.py` contains one linear softmax policy shared by all four ghosts. Each ghost receives its permitted full-state observation, identity, and legal-action mask. Its features describe the candidate graph endpoint relative to Pac-Man, both exits, teammates, current direction and ghost identity. Coordinates/distances are scaled by 448 pixels; identities and directions are one-hot. Feature names and weights are recorded in JSON checkpoints. Illegal actions have zero probability. A forced single action contributes zero policy gradient.

`Source/Training/GhostTrainer.py` runs episodic REINFORCE with parameter sharing and one team reward. It sums log-policy gradients across the four ghosts and all decision steps. At episode end the gradient is multiplied by shared terminal return minus a moving baseline for that maze. The baseline used for an episode comes from previous episodes, not its own reward. Gradients are averaged over batches while the policy remains fixed within each batch, then the update norm is clipped to 10 for stability. This is an on-policy policy-gradient experiment, not PPO/IPPO/MAPPO or a neural network. See [Sutton et al., Policy Gradient Methods](https://proceedings.neurips.cc/paper_files/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html) for the policy-gradient foundation.

Discount is exactly 1. The existing terminal ghost score is multiplied by the fixed horizon in seconds for numerical scale: escape or timeout earns elapsed seconds; exhausting all lives earns zero. This constant scaling preserves the objective. No capture bonus or new reward shaping is introduced. Training alternates the two mazes and samples exit placements via the unchanged environment. The initial policy has zero weights and is uniform over legal actions. There is no learned communication or adaptive Pac-Man.

## Frozen opponent

The opponent snapshot is `HeuristicPacmanPolicy.VERSION = "reactive-risk-v3"`. It plans with whole-corridor ghost proximity and can reverse mid-corridor when a short equal-speed forecast predicts danger and reversal is substantially safer. Forecasts stop at Pac-Man's next observed target, rather than assuming it waits there while ghosts approach. Ghost forecasts also stop at their observed targets; future turns are unknown. Maximum projected travel is 24 pixels; reversal triggers below 18-pixel clearance when the reverse forecast improves clearance by more than 8 pixels. All behavior uses observations, never actual future actions or opponent RNG.

A portal at the current node is never emitted as an action: arrival already teleports, and PORTAL is graph metadata. Movement rules, ghosts, exits, and rewards are unchanged. This remains a fallible heuristic, frozen as an experimental opponent rather than certified optimal or an accepted final baseline. The checkpoint records its file hash and version; training and evaluation check the hash remains unchanged.

## Running and artifacts

From an activated virtual environment on Windows or macOS:

```sh
python -m Tools.TrainGhostSpike --episodes 1000 --eval-episodes 200
```

Windows without activation: replace `python` with `.\.venv\Scripts\python.exe`.

Defaults: training seed 7000, separate evaluation suite seed 50000, 3600-step/120-second horizon, batches of 20 episodes, learning rate 0.02, moving baseline rate 0.05. `--output` changes the artifact directory, default `Artifacts/GhostLearningSpike`. `--seed`, `--eval-seed`, `--learning-rate`, `--max-steps`, and episode counts are configurable. Keep the normal horizon for meaningful comparisons; changing it changes score normalization and timeout behavior.

The tool saves initial, periodic latest, and final policy checkpoints. The report includes training episodes, exact configuration, frozen opponent hash, source hashes, evaluation suite, per-episode outcomes and returns, and summary metrics. Checkpoints are playback artifacts; exact interrupted-training continuation including RNG state is not implemented.

After all updates finish, the tool evaluates random ghosts, pursuit ghosts, the untrained softmax policy, and the trained policy on the same separate balanced suite. Evaluation samples actions but never updates weights. Both softmax policies use matched action RNG seeds. Reset-seed overlap with training is checked; separate seeds still reuse the same seven placements and are not unseen-maze testing.

Measure mean team score, escape rate, game-overs, timeouts, capture counts and time among successful escapes. A descriptive paired bootstrap compares learned versus untrained team scores; fixed layouts and one training run limit interpretation. Game-over duration must not be mistaken for rewarded delay. A successful training run, changed weights or a longer training episode does not establish useful learning. Only separate evaluation can suggest improvement, and multiple training seeds are required for a robust claim. Cooperation is not guaranteed by a shared reward or the MARL label.

## Verification

Tests cover action masks, deterministic seeds, finite-difference log-policy gradients, checkpoint round trips, unchanged weights during evaluation and reproducible actual training updates. Policy regression tests cover corridor threats, safe turn forecasts and all maze-2 pursuit placements. Windows is tested; macOS remains unverified. Both platforms use NumPy/Pygame from the shared requirements; no additional dependency is needed.

## Checkpoint playback

Watch a finished checkpoint (opens the Pygame window):

```sh
python -m Tools.ReplayGhostPolicy --maze 1 --seed 42
```

Add `--headless` to record frames and a complete state/action trace without a visible window. Artifacts default to ignored `Artifacts/VisualTests/LearnedGhostReplay`. `--ghost-seed` reproduces the policy's stochastic choices separately from the environment reset seed. The checkpoint's Pac-Man hash must match the current opponent.

## Larger evaluation without retraining

```sh
python -m Tools.EvaluateGhostCheckpoint --episodes 1000 --seed 60000
```

This runs 1,000 episodes for each of random, pursuit, untrained and learned ghosts (4,000 total), checks that training reset seeds do not overlap, and verifies the policy stays fixed. It uses the checkpoint's episode horizon and requires the matching Pac-Man source. Results default to `Artifacts/GhostLearningSpike/Evaluation1000.json`. It still reuses the same maze/exit pairs; it provides more stochastic samples, not unseen layouts or multiple training seeds.

## Recorded first training run (2026-10-06)

Seed7000: 1,000 training episodes, 235,109 simulation steps, 21 training game-overs and no timeouts. The fixed opponent was reactive-risk-v3. Training and all policy/seed/configuration records are in `Artifacts/GhostLearningSpike/Report.json`; the initial/final checkpoints are in the same directory.

The separate seed50000 suite ran200 episodes per policy (800 total):

| Ghost policy | Pac-Man escapes | Game-overs | Mean successful escape | Mean rewarded delay |
|---|---:|---:|---:|---:|
| random | 194/200 | 6 | 7.53 s | 7.30 s |
| pursuit | 200/200 | 0 | 5.75 s | 5.75 s |
| untrained | 192/200 | 8 | 7.38 s | 7.08 s |
| learned | 193/200 | 7 | 7.65 s | 7.38 s |

The paired learned-minus-initial team-credit estimate is +0.2933 seconds, with descriptive95%bootstrap[-0.3351,0.8820]. This pilot does not establish improvement. A larger frozen evaluation seed60000 was started before the pilot results were inspected; no checkpoint retuning occurred. The first rendered learned replay (maze2/reset42/ghost42) escaped at11.7333 seconds with two captures and three remaining lives. Its frames and complete trace were inspected. All51 automated tests pass on Windows; macOS remains unverified.

The exact runnable source, tests, original game assets, requirements and instructions for this experiment are preserved in `Artifacts/GhostLearningSpike/ExperimentSource.zip`, with a SHA-256 manifest verified against the training report. Extract into a separate directory and create a fresh local virtual environment to reproduce the checkpoint opponent after future code changes. Reports/checkpoints remain alongside the archive.

## Larger frozen evaluation result

Seed60000: 1,000 rounds per policy, 4,000 total, balanced across both mazes and all seven exit pairs. No training updates or hyperparameter retuning occurred. No timeouts occurred. The frozen opponent and source hashes match the training report and archived source.

| Ghost policy | Pac-Man escapes | Final-life losses | Mean successful exit time | Mean rewarded delay |
|---|---:|---:|---:|---:|
| random | 971/1000 | 29 | 7.299 s | 7.087 s |
| pursuit | 1000/1000 | 0 | 5.750 s | 5.750 s |
| untrained | 967/1000 | 33 | 7.380 s | 7.136 s |
| learned | 977/1000 | 23 | 7.665 s | 7.488 s |

The learned policy increased paired mean team credit by **0.3519 seconds (4.93%)** versus its own untrained policy. The descriptive paired bootstrap95% range is [0.1063, 0.6100] seconds. The final checkpoint also produces fewer final-life losses:23 versus33. Team credit is elapsed time on escape/timeout and zero on final-life loss, so a fast kill cannot count as useful rewarded delay.

This is encouraging evidence for one trained checkpoint on these existing layouts, not proof of optimality, generalization to new mazes, or learned coordination. Multiple independent training seeds and a richer opponent/layout suite remain necessary for a robust research claim. The final weights were chosen after the prescribed1,000 training episodes, before these evaluation results; no best-checkpoint selection used this suite.

Results: `Artifacts/GhostLearningSpike/Evaluation1000.json`. First full milestone: stronger frozen Pac-Man, four-agent shared-policy learning, checkpoint replay, separate-seed evaluation, provenance archive and51 passing tests. Windows verified; macOS remains unverified.

Replay presentation now uses the original Game spritesheet for directional ghosts, animated Pac-Man and life icons. Animation follows simulation time, not wall-clock time. Use `--wait` to wait for Space before playback and retain the final screen until closed. Presentation changes preserve seed43's377-step, two-capture escape result; a headless frame was inspected on Windows. macOS remains unverified.
