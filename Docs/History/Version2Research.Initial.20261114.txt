# COMP 4900 — Version 2.0 research contract (working draft)

**Status:** internal direction; professor approval for the change from the communication-focused PPD is **pending**.
**Baseline:** `main` at `b64c3e5`, Windows Python 3.11; 78/78 tests passed on 2026-11-14 in `comp4900` conda environment (reported by Francis).
**Team:** Francis owns G1 ghost learning; Khush owns Pac-Man adaptation after his midterm. Neither workstream should overwrite published baseline code/checkpoints.

## Current question

**Does training Pac-Man against a learned cooperative ghost team improve its escape performance compared with equal-budget training against a fixed, rule-based ghost team?**

Supporting analysis: Does shared-reward ghost PPO develop effective exit coverage, role differentiation or adaptive positioning beyond pursuit and handwritten coordinated baselines? Do not assume roles will emerge.

## Why this direction replaced earlier plans

1. The submitted PPD asked whether an explicit communication channel helps four ghosts delay a *frozen* Pac-Man. The professor questioned the necessity of messages with full-state observations, whether imitated teacher coordination counted as learned, capture incentives, frame-by-frame PPO feasibility, provenance and reproducibility.
2. Our initial Version 2.0 brainstorm proposed broad repeated co-adaptation `P0 → G1 → P1 → G2`, perhaps power pellets if exits became effectively blocked.
3. After evaluating feasibility and causal clarity, we intentionally **narrowed the required research** to `G1 → P1 vs P1-Control`. We retain one learned ghost team and one fair Pac-Man response comparison. `G2` is optional, and new mechanics, pellets and explicit communication are out of the core study. This reduces implementation risk, the number of claims, and defence complexity while preserving a MARL contribution.

## Current experiment and controls

- **P0**: a fixed, provenance-checked existing *time-trained* Pac-Man Double DQN policy; do not silently use the older planning-assisted controller in place of the agreed P0. Verify checkpoint, model family, evaluation and initial training opponents.
- **G1**: train cooperative ghosts with a shared actor and centralized critic (MAPPO-style PPO) against frozen P0. Start with no behaviour-cloning demonstrations and `communication=False`. Compare to random/pursuit and rule-coordinated teacher. If pure PPO does not learn usefully, transparently test teacher imitation + PPO, comparing teacher, imitation-only and post-PPO model.
- **P1**: start Pac-Man from a specified P0 checkpoint/training state, then train against frozen G1.
- **P1-Control**: same initial Pac-Man weights/state, algorithm, budgets, settings, seed protocol, but train against a frozen *rule-based* ghost opponent. Evaluate P1 and P1-Control on matched cases against BOTH G1 and the rule-based opponent to distinguish targeted adaptation from general robustness.
- **Only if time**: G2 ghost continuation with matched fixed-P0 continuation control; never claim repeated self-play as completed unless done and evaluated.

## Existing code to preserve

- Two-exit environment, two mazes and supported exit placements, 5 lives, capture/respawn, 120-second evaluation horizon, movement legality.
- `Source/Training/CommunicationPPOTrainer.py` and `Source/Policies/CommunicatingGhostTeam.py`: inherited shared actor, message actor and centralized critic. No need to redesign the maze or invent new algorithm families.
- `Source/Training/GhostTrainer.py`: older shared-policy REINFORCE, **not** G1 PPO. Do not conflate.
- `Source/Training/PacmanTimeTrainer.py`: Double DQN time objective. Check policy-only checkpoint vs exact `.Training.pt` continuation state.
- `Docs/CommunicationMilestone.md` and `Docs/PacmanTimeLearning.md`: historical experimental provenance, not Version 2.0 results.
- Any local `brain.MD` is Git-ignored: read it when present, but do not assume it exists in a remote clone.
- Follow `AGENTS.md`: PascalCase Python filenames, camelCase functions, tests/reproducibility, no advanced mechanics unless explicitly approved.

## First task — Francis (immediate)

Allow `CommunicationPPOConfig(demonstrationEpisodes=0, demonstrationUpdates=0, communication=False)` to run PPO **without calling teacher warm-start**. Preserve the previous default values and output format for old experiments. Verify silent mode's action policy truly does not consume learned message content (constant no-reservation features); the sender network may remain as an inert compatibility component but no sender-gradient contribution should be claimed. Save checkpoint metadata indicating actual warm-start status and communication configuration.

**Acceptance:**
- Old default training semantics unchanged.
- Zero-demo configuration accepted; inconsistent positive updates with zero demonstration data rejected or explicitly handled.
- No calls to the handwritten teacher in zero-demo training path.
- PPO action/critic parameter update observed in a short test; silent sender parameters unchanged or demonstrably no gradients applied.
- Frozen P0 checkpoint hash unchanged, reward sums preserved, no impact on other stored baselines.
- New tests pass plus the existing 78-suite baseline on Windows. No long training started automatically.

## First task — Khush (after midterm)

Audit `PacmanTimeTrainer` opponent-selection and checkpoint resume. Make it possible to use frozen G1 during Pac-Man *training*, not only replay. Before actual P1, ensure P1 and P1-Control begin identically; `FinalPacman.pt` may be policy-only while `.Training.pt` stores optimizer/replay/RNG. Test with an existing frozen learned ghost checkpoint first.

## Reward and evaluation controls

Ghost team score (T elapsed, C captures, H = 120s): escape `T − λC`, live timeout `H − λC`, fifth-life loss `−λC`. Test `λ = 2, 5, 10` in a separate sensitivity study. Pac-Man task score: escape `−T`; final-life loss or timeout `−2H`. Distinguish task score from learning-time shaping.

Measure ghost delay score, Pac-Man score, escape/failure/capture rates, successful escape-time distributions (with counts), last-life elimination, lives remaining, exit coverage and role changes. Use frozen policies, paired held-out cases across both mazes/seven exit placements, independent seeds where feasible, negative results, full configs and commit/checkpoint hashes. Record junction-effective decisions and PPO update/runtime cost to assess professor's frame-level training concern.

## Team/deadline gates

- Nov 15: make documented decision on pure PPO feasibility versus teacher fallback.
- Nov 23: scope cut; protect a defensible G1 study if P1 integration is not reliable.
- Dec 6: video defence deadline (confirm course details before final submission).
- Professor consultation/approval on research question and changed PPD scope required.

## Linked living documents

- [Research and experiment audit](https://docs.google.com/document/d/1RYip01l11TRF7lUNS8pFX4pwpGKc112yQmWT9ZRTP1U/edit)
- [Coding-agent handoff](https://docs.google.com/document/d/1dNVX0tZyZlLnitfXe6h5Knb8MzlF55pbScOC11oSMIk/edit)
- [20-minute defence script](https://docs.google.com/document/d/1-ONx5FIri6tNPL97n3ckjecmKWQkksD4arJinuyVah8/edit)

**Audit rule:** label historical results, development examples, smoke tests and final held-out results separately. Never present intended future training as completed evidence.
