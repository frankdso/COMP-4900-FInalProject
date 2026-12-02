# Cooperative Ghost Learning and Adaptive Opponent Training in Multi-Agent Pac-Man

## Version 2 research

**Does training Pac-Man against a learned cooperative ghost team improve its escape performance compared with equal-budget training against a fixed, rule-based ghost team?**

We train four ghosts against a fixed Pac-Man policy called P0. The ghosts share a reward and act without messages. Once we freeze that team (G1), we start two Pac-Man agents from the same P0 weights and give them the same number of training frames and updates. One trains against G1 (P1), and the other trains against ghosts that follow fixed rules (P1-Control). Our ghosts aim to delay escape while keeping Pac-Man alive. Pac-Man aims to escape quickly and can trade a spare life for time.

If you're picking this work up, start with the latest note at the top of [pickuphere.MD](pickuphere.MD). Check the experiment plan and output path with the team before starting a training run. [AGENTS.md](AGENTS.md) covers working in the repo, and [Docs/Version2Research.md](Docs/Version2Research.md) records the study design and approval status.

## Existing versus new

| Status | Component |
|---|---|
| Existing infrastructure | Two-exit environment, two mazes/seven exit pairs, five lives, legal movement, captures/respawns, portals, seeded resets and optional rendering. |
| Historical models | Heuristic, junction-DQN, planning-assisted and three time-trained Double DQN Pac-Man policies; random, pursuit, coordinated, linear learned and neural ghost teams. |
| Verified V2 infrastructure | Zero-demo silent ghost PPO against the time-trained policy, correct episode resets, explicit freezing, choice/frame/update metrics and integration smoke. |
| Verified V2 API building blocks | Specified frozen silent ghost checkpoints during Pac-Man training, identical policy-only initialization with copied target and fresh optimizer/replay/counters. |
| Completed development pilot | 100 teacher-free G1 episodes; finite updates, P0 unchanged. Score increase inconclusive; cooperation not established. [Report](Pivot/Reports/G1TeacherFreePilotSeed18001/Review/Report.txt). |
| Completed development and evaluation | Frame- and update-matched P1 and P1-Control training, followed by locked tests and transfer comparisons. See [the handoff](pickuphere.MD) for results and limitations. |

## Setup and tests

Use the `v2-research` branch. Inspect status and refs before switching an existing worktree; do not force checkout over local work. For a fresh checkout:

```sh
git clone --branch v2-research https://github.com/frankdso/COMP-4900-FInalProject.git
```

Use Python 3.11; create environments locally. [requirements.txt](requirements.txt) contains platform-aware PyTorch pins.

Windows with the existing conda environment:

```powershell
conda activate comp4900
python -m pip install -r requirements.txt
python -m unittest discover -s Tests -p "Test*.py"
```

Windows venv alternative:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s Tests -p "Test*.py"
```

macOS:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s Tests -p 'Test*.py'
```

See [the verification record](Docs/Version2Verification.json) for the latest saved test count and the Windows environment used to run it.

Run `python -m Tools.CheckVersion2Docs --check-help` to check the documentation links, P0 checkpoint and recorded test count.

## Quick G1 setup check

Run from the repository root with the environment activated:

```sh
python -m Tools.SmokeGhostV2 --pacman Artifacts/PacmanTimeRuns/PilotV3Seed21000/FinalPacman.pt --output Artifacts/VisualTests/GhostV2SmokeLocal --episodes 2 --max-steps 30
```

Choose a new output directory each time. Outputs are `SmokeReport.json`, `GhostSmoke.pt` and `SmokeSource.zip`. Inspect actor/critic changes, unchanged sender/P0, finite-parameter/reload checks, source hashes and `metrics`. These ignored local outputs are not in a fresh clone.

The verified November14 smoke used60 frames,6 movement-choice frames,10 individual ghost choices and6 optimizer updates. Actor and critic changed; sender and P0 did not; no teacher data was collected. This establishes pipeline execution, not learned cooperation. Git provenance uses only a command-local trust exception for this repository; no global Git trust setting changes.

## P0 and next work

P0 is time-trained seed21000, `time-objective-double-dqn-v1`, not the planning-assisted family. [P0Version2.json](Docs/P0Version2.json) records all three candidates, metadata, hashes and limitations. Selection retains the previously declared first seed rather than picking the strongest consumed test result. Training was demonstration-assisted; deployment has no planner/safety override. It is not proven optimal.

The [first G1 learning pilot](Docs/Experiments/G1TeacherFreePilot.json) completed on November 30: 100 episodes, 27,313 training frames, 672 PPO minibatch updates and 302.75 worker wall seconds including evaluations. Penalized score rose from 5.926 to 7.290 seconds, but the paired descriptive interval spans zero; capture penalties fell without stronger measured blocking. The rule-coordinated reference scored 13.436 seconds. [Read the full report](Pivot/Reports/G1TeacherFreePilotSeed18001/Review/Report.txt). Further training requires human review and approval. The tested runner evaluates episode 0 and references before training, saves every completed episode, evaluates 25/50/100 if reached, excludes development reset seeds from training and enforces frame/wall limits. Raw runs are local and ignored. See [the plain-language direction](Pivot/README.md).

Run from the root (same command on Windows/macOS), choosing a NEW output directory and obtaining approval for any additional training run:

```sh
python -m Pivot.RunG1Pilot --output Pivot/Runs/G1TeacherFreePilotSeed18001
```

Inspect `Plan.json`, `DevelopmentCases.json`, `Evaluations.json`, `EvaluationEpisodes.jsonl`, `TrainingHistory.json`, `PPOUpdates.json` and the final `Report.json`. A `SupervisorStop.json` instead identifies a hard wall stop; initial/per-episode checkpoints and completed-case journal survive. Interrupted recovery data is retained without claiming exact resume support. These are development results, not an untouched final test. The smoke tool is a separate infrastructure check. Do not launch historical `TrainCommunicatingGhosts` defaults: they enable teacher assistance and messages.

Use `Pivot.RunP1Pair` for the matched P1 and P1-Control comparison. It matches training frames and updates, and starts each arm from the saved P0 weights with a fresh optimizer and replay buffer. The handoff links to the completed comparisons and their saved run folders.

## Environment checks and historical evidence

```sh
python -m Tools.RunEnvironmentSpike --episodes 2 --seed 42 --output Artifacts/VisualTests/V2EnvironmentLocal.json
python -m Tools.RunRewardSpike --output Artifacts/VisualTests/V2RewardLocal.json
```

These commands were checked. The spike uses heuristic Pac-Man, not P0; the reward spike tests historical terminal scores. Add `--render` to the environment spike for a window. `Game/` remains a legacy single-exit keyboard demo, separate from the research environment.

- [Environment rules](Docs/EnvironmentSpecification.md)
- [Historical communication study](Docs/CommunicationMilestone.md)
- [Historical time-objective/navigation study](Docs/PacmanTimeLearning.md)
- [Original qualification](Artifacts/PacmanTimeRuns/V3Qualification.md)
- [Current verification](Docs/Version2Verification.json)
- [Documentation audit](Docs/Version2Research.md#documentation-reconciliation-audit)
- [Previous README, preserved verbatim](Docs/History/README.PreV2.20261114.txt)

Historical local audits, campus handoffs, design PDFs and result files are retained. Some are untracked/ignored and unavailable in a clone. They are not current experiment authorization.
