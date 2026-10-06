# Fixed-policy baseline evaluation

Run from the repository root after installing requirements. This evaluates policies; it never trains them.

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m Tools.RunBaselineEvaluation --episodes 200
```

macOS (activated virtual environment):

```sh
python -m Tools.RunBaselineEvaluation --episodes 200
```

`--episodes` is the number **per matchup**, split across both mazes: 200 means 600 total episodes. `--seed` defaults to 42; `--max-steps` defaults to 3600. `--output` defaults to `Artifacts/BaselineDevelopment.json`. For a larger evaluation use `--episodes 1000 --output Artifacts/Baseline1000.json`. Use a separate suite seed and output for later evaluation after tuning, and check layout overlap; new seeds do not create unseen mazes or exit pairs.

## Policies and movement

Pac-Man uses `HeuristicPacmanPolicy(dangerCost=48)` for all matchups, frozen within each evaluation. Its current revision is `corridor-risk-v2`; earlier recorded development results used destination-only danger. Solo disables ghost contact and ghost danger costs. The other matchups use seeded random ghosts or independent `PursuitGhostPolicy` agents.

Pursuit chooses the legal outgoing graph neighbor with minimum Euclidean distance to Pac-Man's current position. Ties follow canonical action order UP, DOWN, LEFT, RIGHT, STAY. Forced corridor or reversal actions are honored. The policy uses only observations. It does not coordinate, plan interceptions, use future positions, or implement four different personalities. It targets Pac-Man during both scatter and chase; the environment still controls mode-triggered reversals.

The [Pac-Man Dossier](https://pacman.holenet.info/#Intersections) describes arcade target-distance decisions and direction preferences. This generic baseline deliberately uses imported graph endpoints and the project's mask ordering rather than claiming arcade targeting accuracy. Classic personalities remain a separate future baseline.

## Suite and reproducibility

The suite alternates mazes and cycles through each maze's complete eligible exit-pair list. There are three pairs in maze 1 and four in maze 2. Placement counts differ by at most one per maze. The runner finds reset seeds through the same local RNG sampler used by the environment; it never mutates private state or forces actor positions. Random ghost seeds are recorded independently. Every matchup shares the same episode IDs, reset seeds, and placements.

JSON includes the explicit suite, full per-episode environment configuration, runtime/dependency versions, SHA-256 hashes of source and maze files, policies, outcomes, returns, captures, and times. Same source/configuration/seeds reproduce behavior; neither simulation timing nor rendering speed depends on wall-clock time. Windows is verified; macOS execution remains unverified.

## Metrics and interpretation

Report escape rate, final-life failures, timeouts, all-episode captures, captures among escapes, and mean/median successful escape time. Summaries include each maze and exit pair. Matched delay compares successful episodes with the solo heuristic for the same placement; this is **not** a proven shortest-time reference. Failure and timeout durations never enter successful escape time.

A descriptive 95% Wilson interval accompanies escape rates. Fixed balanced placements and deterministic repeat episodes do not satisfy a simple independent identically distributed population model: these intervals must not be presented as guarantees of generalization. Interpret random-ghost variation and placement coverage separately. Successful-delay means are conditional on escaping and can hide failures; always inspect outcome counts beside delay.

No acceptance threshold has been agreed. A development run identifies weaknesses, not an accepted strong baseline, an optimal policy, learned coordination, or a training result. Next: inspect failing placements, strengthen Pac-Man, establish a movement-faithful solo time reference, set acceptance criteria, then evaluate frozen policies on a separate suite.

## Recorded development run (2026-10-06)

200 episodes per matchup, 600 total, suite seed 42, 3600-step horizon. All seven eligible maze/exit combinations covered; no timeouts. Results: `Artifacts/BaselineDevelopment.json`.

| Matchup | Escapes | Game-overs | Mean successful exit time |
|---|---:|---:|---:|
| solo | 200/200 | 0 | 4.94 s |
| random | 184/200 | 16 | 6.83 s |
| pursuit | 100/200 | 100 | 5.13 s |

Pursuit repeats deterministically on each placement. Successful pursuit episodes have zero additional time versus their matched solo runs; its apparent overall time difference reflects which placements succeed. This baseline mainly captures Pac-Man rather than delaying successful escape. The current Pac-Man needs stronger avoidance before being accepted as a robust frozen opponent. These are development results, not a baseline acceptance decision. All 40 tests passed on Windows; macOS remains unverified.

## Corridor avoidance comparison

The first 600-episode report remains at `Artifacts/BaselineDevelopment.json`. The matched revision uses `Artifacts/BaselineCorridorAvoidance.json`, with the same suite seed 42 and all other rules fixed. The report records policy revision and source hashes. The comparison tunes on the development suite; it is not independent validation.

Regression coverage includes mid-corridor threats far from endpoints, solo/zero-risk direct navigation, portal jumps, and all four maze-2 exit placements against pursuit ghosts without a capture. A rendered maze-2 pursuit episode and its trace were inspected under `Artifacts/VisualTests/`: escape at 6.6 seconds with all five lives. Windows verified; macOS remains unverified.

### Matched revision results

| Matchup | Previous escapes | Revised escapes | Revised captures per episode | Revised mean successful exit |
|---|---:|---:|---:|---:|
| solo | 200/200 | 200/200 | 0.00 | 4.94 s |
| random | 184/200 | 188/200 | 0.94 | 6.94 s |
| pursuit | 100/200 | 200/200 | 0.00 | 5.75 s |

No timeouts. Configurations, episode suite, exits, reward code and ghost-policy hashes match the earlier run. Solo results are unchanged. Pursuit now produces safe detours and an average 0.81 seconds of matched delay versus solo; all 200 pursuit escapes preserve every life. Random ghosts still cause 12 game-overs (all on maze 2), so the revision is not accepted as a robust frozen training opponent.

Random matched outcomes improved in 12 episodes and regressed in 8 episodes; the aggregate 4-episode improvement is preliminary, not a demonstrated statistical gain. Successful-time averages describe different success subsets.

All 44 tests pass, with regression coverage and the rendered trace checked. Next: inspect remaining random-ghost failure traces, address the lack of prediction/mid-corridor replanning if evidence warrants it, and validate on separate random seeds before declaring the baseline adequate.

## Reactive opponent snapshot (2026-10-06)

A short-range mid-corridor reversal response and a portal-action guard were added after inspecting random-ghost failures. Predictions stop at the next Pac-Man node, avoiding a false assumption that Pac-Man waits there. This keeps all deterministic pursuit successes and improves development random escape count from 188 to 191.

| Matchup | Corridor v2 escapes | Reactive v3 escapes | Reactive mean successful time |
|---|---:|---:|---:|
| solo | 200/200 | 200/200 | 4.94 s |
| random | 188/200 | 191/200 | 7.31 s |
| pursuit | 200/200 | 200/200 | 5.75 s |

No timeouts. Pac-Man is frozen as reactive-risk-v3 for the first learning experiment. It is a provisional experimental opponent with nine random-ghost game-overs, not an optimal or accepted final baseline. Results: Artifacts/BaselineReactiveAvoidance.json.
