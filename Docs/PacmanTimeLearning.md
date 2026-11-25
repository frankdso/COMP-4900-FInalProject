> **Historical scope notice (2026-11-14):** Historical Pac-Man time-learning/navigation development through November11. Its navigation priorities and scope statements are not current authorization. P0 provenance remains useful; current priorities and verified integration status are in [Version2Research.md](Version2Research.md). Original results and session-specific test/platform claims are preserved.

# Time-minimizing Deep RL Pac-Man

## Scope and baseline preservation

This is a new Pac-Man experiment alongside the original heuristic, junction
Double DQN and planning-assisted Double DQN. Their source, features, reward APIs
and checkpoints are retained. Ghost policies, weights, environment movement,
capture precedence, five lives, instantaneous respawn, mode timers and exit
sampling are unchanged. `Artifacts/PacmanTimeBaseline/PreservedHashes.json`
records the original source/checkpoint hashes; training verifies them at each
checkpoint. The three prescribed V3 final models, their `Plan.json` and
`HeldOut.json` reports, `V3Qualification.json` / `.md`, `HeldOutV3.json`, and
`PreservedHashes.json` are tracked at their original paths. Training states,
intermediate checkpoints, source archives and other run artifacts remain
Git-ignored.

The objective differs from the historical life-preservation objective. Pac-Man
may accept a capture if respawning saves total escape time. Last-life loss and
timeout are failures. The environment's legacy reward dictionary is untouched;
the new trainer independently computes a Pac-Man learning reward from episode
information. Ghost learning/evaluation retains its historical rewards.

## Rewards and observation contract

Every frame costs its elapsed simulation time. Escape return is `-escapeSeconds`.
Failure return is `-2 * horizonSeconds`: at failure the additional reward is
`-(2 * horizonSeconds - elapsedSeconds)`, cancelling any benefit of dying early.
No extra nonfinal capture penalty is applied. Optimization divides these rewards
by a fixed 10 seconds; gamma is 1. This score allows risk/time tradeoffs under
uncertainty; a finite penalty cannot guarantee perfect escape probability.

Default potential shaping adds `potentialAfter - potentialBefore`, where
potential is negative observed shortest-route distance divided by movement speed
and reward scale. All terminal potentials are zero, including cutoff/failure.
Consequently the shaping telescopes to a fixed initial-state offset; captures
do not create extra total credit. It is a graph-distance estimate, not an oracle
of exact fastest escape or ghost future actions. Set `potentialWeight=0` for an
ablation through `PacmanTimeConfig`.

`PacmanTimeFeatures.py` declares all 100 float32 candidate-action features as
`FEATURE_NAMES`. Output shape is `(5, 100)` plus a Boolean legal mask `(5,)` in
the canonical `ACTION_ORDER`. Coordinates/distances use 448 pixels as scale;
route distances cap at 1792. Lives divide by five, episode time by its step
limit, life time by 120 seconds, and mode time by 20 seconds. Directions are
one-hot. The full-state observation supplies Pac-Man position, candidate
destination, exits, route distances and corridor length, remaining lives,
timing/mode, and each ghost's current position, node, target, direction,
pending reversal, and observed short-range relative-motion clearance. Ghost
features are zero when ghosts are disabled. No messages, weights, policy IDs,
future ghost actions, or private environment state enter the actor.

At nodes, legal STAY can wait. Between nodes the existing STAY aliases forward
movement, so its duplicate candidate is masked. Current game mechanics do not
permit actual mid-corridor stopping. Legal masks come from the environment.

## Control and algorithm

`PacmanTimeNetwork.py` is an independent 128/128 ReLU candidate-action Q network.
`PacmanTimePolicy.py` uses its outputs for all decisions, including corridor
reversals. There is no heuristic safety or route-planning override. Decision
interval is three simulation frames (0.1 seconds at the baseline rate), with
interruptions at arrivals, changed legal actions and life loss. A reverse action
is executed once and then held as travel in the new direction. Variable-duration
transitions sum frame rewards and bootstrap with gamma=1. Replay targets now
combine up to 32 consecutive decisions, shortening the distance that capture/
failure consequences must propagate through repeated target updates. Pending
prefixes flush at terminal; they never cross into another episode. This changes
the estimator (multi-step off-policy returns), not the actual reward objective.
Capture with lives
remaining is not terminal; future value includes the respawn opportunity.

Double DQN uses online legal argmax selection and a separate frozen target for
valuation. Replay is uniform within two pools: 75% recent rollout transitions
and 25% retained successful demonstration transitions. Adam, Huber loss, gradient clipping and periodic
target copies update only the new Pac-Man network. Heuristic demonstrations
initialize action preferences and fit measured successful demonstration returns.
Failed teacher episodes remain valid RL replay but are not expert imitation
labels. This correction followed a failed first pilot and is saved in each run's
source archive/configuration. Auxiliary
imitation weight decreases linearly to zero halfway through prescribed RL
training; the teacher is absent at evaluation. Demonstration assistance must be
reported when describing this controller.

Existing opponents: solo contact-disabled reference, seeded random, pursuit,
rule-coordinated exit guards, and frozen communicating teams 12000/12001. Every
ordinary training cycle covers each opponent on both layouts. Twenty-five percent
of RL cases replay up to 64 difficult training episode seeds; difficulty is
negative actual time-objective return. These are entire reachable episodes,
not arbitrary image states or custom reset mechanics. The rest are fresh seeded
episodes. This first curriculum does not promise coverage of all trap/tunnel or
useful-sacrifice situations; traces should identify gaps before adding more.

## Experiments, continuation and evaluation

V3 frozen evaluation protocol declared before reading held-out results: training
seeds 21000/21001/21002, 500 RL episodes each, 72 demonstration episodes, 2500
warm-start updates, 32-decision returns, final prescribed weights. Evaluate 84
cases per each of six opponents, suite seed 90000000, unchanged 120-second
horizon. Compare all three historical baselines. The junction baseline is the
primary global comparator because it escaped 81/84 development cases versus
80/84 planning and 74/84 heuristic; retain all baselines to expose its weaknesses.
For each training seed, report per-opponent escape differences and paired
successful time differences. An empirical improvement flag requires no lower
escape rate on any opponent than the primary baseline and lower aggregate
paired successful time. Report failures even if conditional timing improves.
Three seeds and two known layouts do not establish broad robustness or optimality.

Training reset seeds are in `[1000000, 2000000)`, opponent seeds in
`[3000000, 4000000)`. Default development suite starts at 80000000; reserve
90000000 for final held-out evaluation and do not tune against it. Both layouts
and all seven exit pairs are covered with 14 cases. These are unseen seeds in
known mazes, not unseen-layout generalization.

Use the same cases and horizon for every compared policy. Report escape rates,
failures, captures, successful durations, all-case time-objective scores and
paired time differences among cases where both policies escape. Successful means
alone can hide lost escapes. Development checkpoints diagnose training; the
prescribed final checkpoint is used for qualification, not a cherry-picked best
intermediate checkpoint. Full qualification requires at least three independent
training seeds and a substantially larger untouched suite. A small pilot is not
evidence of reliable superiority or intentional sacrifice.

The tool saves configuration, source ZIP/hashes, runtime versions, Git commit,
training history and per-checkpoint development results. Checkpoint paths are
versioned and never silently overwritten. `.Training.pt` stores optimizer,
target network, replay, demonstration data, curriculum cases and RNGs for exact
CPU continuation at episode boundaries. Trainer-state format is versioned; an
older experiment must be resumed using its source archive, not silently with a
new estimator/configuration. Load only locally trusted training
states; deployable policy checkpoints use `weights_only=True` and CPU tensors.
Interrupted mid-episode continuation starts a fresh episode for the unfinished
episode index, retaining already collected replay. It is not an exact
mid-episode resume. Use a new output directory on continuation.

## Running locally on Windows or macOS

Use Python 3.11 and a machine-local virtual environment. Existing
`requirements.txt` already supplies all dependencies, including platform-aware
PyTorch pins. No package was added or pin changed for this experiment. Keep
CPU as the portable default; optional CUDA/MPS require available backends.
Benchmark complete training throughput before choosing GPU acceleration.

Activated environment, from the repository root on either platform:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s Tests -p 'Test*.py'
python -m Tools.PreservePacmanTimeBaselines
python -m Tools.EvaluatePacmanTime --episodes 14 --output Artifacts/PacmanTimeBaseline/Development.json
python -m Tools.TrainPacmanTime --episodes 100 --output Artifacts/PacmanTimeRuns/PilotSeed21000
python -m Tools.ReplayPacmanTime --checkpoint Artifacts/PacmanTimeRuns/PilotSeed21000/FinalPacman.pt
```

Create the original hash manifest before training with
`python -m Tools.PreservePacmanTimeBaselines`; the initial local run already
did so. The helper verifies an existing manifest and creates a source ZIP.
Run/evaluation commands require the historical checkpoints to exist;
they fail explicitly when missing. Never substitute random untrained weights.

Resume the same prescribed run budget from a trusted saved state:

```sh
python -m Tools.TrainPacmanTime --resume Artifacts/PacmanTimeRuns/PilotSeed21000/PacmanEpisode000050.Training.pt --output Artifacts/PacmanTimeRuns/ResumedSeed21000
```

macOS activation: `source .venv/bin/activate`. Windows PowerShell activation:
`.\.venv\Scripts\Activate.ps1`. Headless screenshot capture uses SDL dummy
video/audio environment variables plus `ReplayPacmanTime --headless`. Normal
training requires no rendering/window and uses no wall-clock game timing.

Platform verification and measured results are recorded separately after runs.

## Development status (2026-10-09)

All 67 historical tests plus eleven new time-objective/learner tests passed on
macOS, and 10,000 legal random simulation steps completed over 100 episodes.
Runtime screenshots of the new learner were inspected. Windows has not been
executed in this session; code and requirements remain portable but Windows
verification is pending. The local PyTorch runtime reported MPS and CUDA
unavailable; training currently uses CPU.

The preserved baseline development suite uses 14 cases per opponent at seed
80000000 and a 120-second horizon. Planning-assisted Pac-Man escaped 14/14
solo/random/pursuit/coordinated cases, 10/14 against communicating seed 12000,
and 14/14 against seed 12001. Successful time means respectively: 4.948, 7.629,
5.755, 13.690, 17.620 and 26.131 seconds. Other baselines are recorded in
`Artifacts/PacmanTimeBaseline/Development.json`; no overall superiority should
be inferred from one small suite.

The first 100-episode pilot at `PilotSeed21000` regressed and is retained as a
failed development experiment (10,643 RL optimizer updates). Final development
escapes: 14/14 solo, 11/14 random, 2/14 pursuit, 9/14 coordinated, 9/14 and 5/14
against the communicating teams. Solo escape time was 34.802 seconds, showing
inefficient learned waiting/reversals. No deployment or improvement claim is
made. The second pilot uses 72 demonstration episodes, 2500 warm-start updates,
500 RL episodes, successful-only imitation, retained demonstration replay,
learning rate 0.00005 and initial exploration 0.08. Its final development escapes
were 14/14, 12/14, 4/14, 13/14, 11/14 and 9/14 respectively; it did not meet
the acceptance objective. The third pilot retains this setup and adds 32-decision
return targets to propagate late failure consequences faster. All three prescribed
500-episode runs and their held-out evaluations are complete. None meets the
predeclared improvement criterion; the existing baseline remains the reference.

Held-out escape counts out of 84 cases per opponent:

| Opponent | Junction baseline | V3 seed 21000 | V3 seed 21001 | V3 seed 21002 |
| --- | --- | --- | --- | --- |
| Solo | 84 | 84 | 84 | 84 |
| Random | 84 | 82 | 82 | 82 |
| Pursuit | 84 | 84 | 84 | 84 |
| Coordinated | 74 | 84 | 84 | 62 |
| Communicating 12000 | 75 | 81 | 80 | 65 |
| Communicating 12001 | 73 | 70 | 71 | 58 |

Paired successful learned-minus-junction mean times are -0.006, +0.917 and
+0.579 seconds respectively. Negative means faster. Each model loses escapes
on at least one opponent, so none qualifies even when conditional timing improves.
The planning-assisted baseline also remains in the full reports; its total
491/504 escapes exceeds junction's 474/504 on this held-out suite. Development
selection of junction was frozen before this result, and is not changed afterward.

Reports: `Artifacts/PacmanTimeBaseline/HeldOutV3.json`, each
`Artifacts/PacmanTimeRuns/PilotV3Seed2100*/HeldOut.json`, and the combined
`Artifacts/PacmanTimeRuns/V3Qualification.json` / `.md`. All three final models,
training states and source archives are retained. Do not select the best seed or
an intermediate checkpoint as a replacement. The 90000000 suite is now consumed;
a future revised protocol needs a fresh reserved test suite.

A rendered development pursuit episode on maze 2 was inspected: seed 21000's
final model escaped in 15.2 seconds after one capture. This verifies recovery,
not intentional sacrifice or counterfactual optimality. Future development should
diagnose unstable action values and communicating-team failures on development
and training cases before scaling the budget. Ghost changes remain outside scope.

Algorithm references: [Double DQN](https://arxiv.org/abs/1509.06461) and
[Rainbow's study of DQN extensions](https://arxiv.org/abs/1710.02298).
This implementation is demonstration-assisted multi-step Double DQN, not full
Rainbow: it does not implement distributional Q-learning, noisy networks, or
prioritized transition replay. Multi-step returns are off-policy without
importance correction; their bias/variance tradeoff needs empirical evaluation.

## Navigation and stability pilot (2026-11-11)

The current published build is v0.2.0. This pilot studies Pac-Man navigation
training before deciding on another release. The existing 5,000-case comparison
used the hand-written v0.1.0 controller and the three v0.2.0 checkpoints. Its
suite seed 91000000 and the earlier seed 90000000 have both been evaluated.

Four optional training settings add a navigation stage. Balanced solo teacher
episodes cover both mazes and all eligible exit pairs. Their successful
observations, legal actions and measured returns form a separate demonstration
pool. Navigation pretraining fits this pool before mixed demonstrations.
The first configured RL episodes use solo navigation. Later episodes use the
existing opponent mixture and hard-case curriculum. A constant navigation
imitation loss rehearses the solo examples during mixed warm-start and RL
updates, including after the original mixed imitation weight reaches zero.
All four settings default to zero. The deployed controller still selects every
action using its network and the existing legal mask.

Navigation supervision changes the training procedure and sampled opponent
distribution. Rewards, observations, dynamics and network architecture retain
their existing definitions. Trainer-state format 3 adds the navigation examples
and completion flag. Format 2 states load with navigation disabled. Exact
continuation applies at completed RL episode boundaries with the same budget
and settings. Warm-start interruption requires restarting that phase in a new
run directory.

The following bounded protocol is declared before running this pilot.

- Train three independent seeds 22000, 22001 and 22002 from initialization.
- Each run collects 28 balanced solo demonstrations, performs 1500 solo
  pretraining updates, then collects 72 mixed demonstrations and performs 2500
  mixed warm-start updates. Retained solo imitation weight is 1.0.
- Train 300 RL episodes, with the first 60 solo. Use the existing learning rate,
  exploration schedule, 32-decision returns and 120-second horizon.
- Evaluate the warm start and every 60 episodes on 14 development cases per
  opponent at suite seed 82000000. Report each training seed independently.
- The navigation gate requires all 14 solo cases to escape and mean paired
  solo time within 0.1 seconds of the hand-written controller at the end of the
  solo stage and every subsequent evaluation. This checks retention while
  ghost training proceeds. It concerns the two existing layouts.
- Compare the final mixed-opponent results with the hand-written controller
  and each published v0.2.0 checkpoint on the same development cases. These
  results diagnose the pilot and do not qualify a replacement model.
- Keep all three final checkpoints and all failed runs. Reserve seed 92000000
  for a later fixed-protocol qualification after development decisions.

Run each seed with a distinct output directory, for example

```sh
python -m Tools.TrainPacmanTime --seed 22000 --episodes 300 --demonstrations 72 --warm-start-updates 2500 --navigation-demonstrations 28 --navigation-warm-start-updates 1500 --navigation-episodes 60 --navigation-imitation-weight 1 --checkpoint-every 60 --eval-seed 82000000 --eval-episodes 14 --output Artifacts/PacmanTimeRuns/NavigationSeed22000
```

All three prescribed runs completed. Each final model escaped all 14 solo
cases in a mean 4.9476 seconds, matching the hand-written controller. The three
published v0.2.0 models averaged 5.9167 seconds on those same solo cases.
Every run met the navigation retention gate at episodes 60, 120, 180, 240 and
300. The largest mean excess at these checkpoints was 0.0667 seconds.

Final escape counts out of 14 cases per opponent were

| Training seed | Solo | Random | Pursuit | Coordinated | Communicating 12000 | Communicating 12001 |
| --- | --- | --- | --- | --- | --- | --- |
| 22000 | 14 | 14 | 14 | 12 | 12 | 11 |
| 22001 | 14 | 14 | 14 | 14 | 12 | 10 |
| 22002 | 14 | 13 | 13 | 8 | 14 | 8 |

The navigation intervention met its bounded development target. Every final
seed failed the development comparison gate against each published v0.2.0
reference. Ghost avoidance still varies substantially across seeds and
checkpoints. The combined intervention changes several training settings, so
this pilot cannot assign the navigation gains to a single setting. The two
known layouts and repeated deterministic solo placements limit generalization.
The reserved final suite at seed 92000000 has not been evaluated.

Complete development comparisons are in local
`Artifacts/PacmanTimeRuns/NavigationPilot20261111/Results.json` and
`References.json`. Individual run directories contain plans, source archives,
training states, all scheduled evaluations and final weights. A rendered solo
episode reproduced the saved 5.0-second escape on maze 2. A rendered
coordinated-ghost failure reproduced five captures and final-life loss at
36.7667 seconds. Frames from both episodes were inspected under
`Artifacts/VisualTests/PacmanNavigation/`.

All 83 tests passed on macOS, including navigation stage isolation,
demonstration coverage, persistent rehearsal, exact next-update continuation
and historical format-2 loading. A deterministic run with navigation disabled
matched the original trainer's complete history and weights. Windows execution
is pending. The published build is v0.2.0.

## Matched 5,000-case navigation benchmark

On 2026-11-11 the user requested a full matched comparison of the v0.2.1
navigation candidate. Reused the saved suite at seed 91000000 and the verified
v0.1.0/v0.2.0 episode logs. Ran 5,000 new candidate episodes with identical
maze, exit, environment seed, ghost seed and opponent assignments. Mapped the
old model seeds 21000/21001/21002 to final candidate seeds 22000/22001/22002,
giving 1667/1666/1667 episodes respectively. The 120-second horizon and six
opponent conditions match the earlier benchmark. These cases had previously
been evaluated. Reserved qualification suite 92000000 is outside this run.

| Version | Mean successful exit time | Escapes | Escape rate |
| --- | --- | --- | --- |
| v0.1.0 | 8.3173 s | 4474/5000 | 89.48% |
| v0.2.0 | 12.3828 s | 4650/5000 | 93.00% |
| v0.2.1 candidate | 13.0316 s | 4408/5000 | 88.16% |

The candidate had 545 final-life failures and 47 timeouts. It escaped 242 fewer
cases than v0.2.0. Among 4197 cases where both escaped, the candidate took
1.0034 seconds longer on average. Solo navigation matched the heuristic's
4.9414-second mean across all 834 solo cases. Performance against the stronger
ghost teams still prevents an overall improvement claim.

Candidate checkpoint results were 1490/1667 escapes at 14.3794 seconds for
seed 22000, 1536/1666 at 13.6900 seconds for seed 22001, and 1382/1667 at
10.8468 seconds for seed 22002. Each timing excludes that checkpoint's failures.
These are the prescribed seed assignments in the matched suite.

The plan, runner, all candidate episode rows and paired/per-opponent results
are retained locally in `Artifacts/PacmanTimeRuns/NavigationBenchmark5000/`.
Independently verified all 5000 unique cases, outcomes, times from raw step
counts, paired comparisons, cached reference hashes and frozen checkpoint
hashes. All 61 protected baseline and ghost hashes matched.
