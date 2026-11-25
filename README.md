# Cooperative Ghost Learning and Adaptive Opponent Training in Multi-Agent Pac-Man

## Version 2 research

**Does training Pac-Man against a learned cooperative ghost team improve its escape performance compared with equal-budget training against a fixed, rule-based ghost team?**

The mandatory experiment is **G1 → P1 versus P1-Control**. Learn four silent, shared-reward ghosts against frozen time-trained P0; freeze G1; compare Pac-Man adaptation against G1 with identical-start, equal-budget training against a rule-coordinated team. Ghosts optimize delay without elimination. Pac-Man minimizes escape time and may sacrifice spare lives.

Start with [AGENTS.md](AGENTS.md), [pickuphere.MD](pickuphere.MD) and [Docs/Version2Research.md](Docs/Version2Research.md). Professor approval of the pivot from the communication-focused PPD is **pending**. Small engineering checks are authorized; substantial training needs a protocol, budget and explicit approval.

## Existing versus new

| Status | Component |
|---|---|
| Existing infrastructure | Two-exit environment, two mazes/seven exit pairs, five lives, legal movement, captures/respawns, portals, seeded resets and optional rendering. |
| Historical models | Heuristic, junction-DQN, planning-assisted and three time-trained Double DQN Pac-Man policies; random, pursuit, coordinated, linear learned and neural ghost teams. |
| Verified V2 infrastructure | Zero-demo silent ghost PPO against the time-trained policy, correct episode resets, explicit freezing, choice/frame/update metrics and integration smoke. |
| Verified V2 API building blocks | Specified frozen silent ghost checkpoints during Pac-Man training, identical policy-only initialization with copied target and fresh optimizer/replay/counters. |
| Planned | Measured G1 learning pilot, validated cooperation metrics, fixed-interaction/fixed-update P1/control runner, held-out comparisons and a separate capture-penalty sweep. |

No completed V2 learned strategy, P1 advantage, or instructor approval follows from the smoke test.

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

The modified suite passed **90 tests** on Windows/conda Python3.11.18, torch2.5.1+cpu, NumPy2.4.6, Pygame2.6.1. Current V2 changes have not been runtime-tested on macOS; earlier macOS results are historical.

Check current documentation links, P0 identity and recorded test count with `python -m Tools.CheckVersion2Docs --check-help`. This is a consistency check, not empirical evidence of cooperation or adaptation.

## Short G1 smoke test — not a learning experiment

Run from the repository root with the environment activated:

```sh
python -m Tools.SmokeGhostV2 --pacman Artifacts/PacmanTimeRuns/PilotV3Seed21000/FinalPacman.pt --output Artifacts/VisualTests/GhostV2SmokeLocal --episodes 2 --max-steps 30
```

Choose a new output directory each time. Outputs are `SmokeReport.json`, `GhostSmoke.pt` and `SmokeSource.zip`. Inspect actor/critic changes, unchanged sender/P0, finite-parameter/reload checks, source hashes and `metrics`. These ignored local outputs are not in a fresh clone.

The verified November14 smoke used60 frames,6 movement-choice frames,10 individual ghost choices and6 optimizer updates. Actor and critic changed; sender and P0 did not; no teacher data was collected. This establishes pipeline execution, not learned cooperation. Git provenance uses only a command-local trust exception for this repository; no global Git trust setting changes.

## P0 and next work

P0 is time-trained seed21000, `time-objective-double-dqn-v1`, not the planning-assisted family. [P0Version2.json](Docs/P0Version2.json) records all three candidates, metadata, hashes and limitations. Selection retains the previously declared first seed rather than picking the strongest consumed test result. Training was demonstration-assisted; deployment has no planner/safety override. It is not proven optimal.

The [first G1 learning pilot](Docs/Experiments/G1TeacherFreePilot.json) is **proposed, not launched**. A bounded runner with scheduled development checkpoints still needs implementation/verification after protocol approval. The smoke tool is not that experiment runner. Do not launch historical `TrainCommunicatingGhosts` defaults: they enable teacher assistance and messages.

The Pac-Man frozen-opponent and initialization API is verified, but the historical `Tools.TrainPacmanTime` CLI does not expose it yet. It is not a ready P1 experiment command. Equal120-frame integration checks produced9 vs10 DQN updates because the update clock is decision-based. A fair paired runner must match interactions and learning updates, not just episodes. No exact P0 `.Training.pt` exists locally; any paired start is a fresh-state weight-only warm-start.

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
