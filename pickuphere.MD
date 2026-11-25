> Publishing update (2026-11-24): V2 engineering and documentation are being committed on `v2-research` for PR review. [Full takeover prompt](Docs/Version2TakeoverPrompt.txt) explains the pivot and the authorized but unexecuted pilot. The 90-test suite and documentation checks passed again today (21.882s for tests). The November 14 Git/run observations below are historical snapshots; inspect current HEAD/upstream. The human subsequently authorized the bounded pilot, but no pilot has run and its runner/disjointness checks remain pending. No larger sweep or Pac-Man adaptation is authorized before pilot review.

# Pick up here — Version 2, verified 2026-11-14

Read [AGENTS.md](AGENTS.md) and [Docs/Version2Research.md](Docs/Version2Research.md). Local `brain.MD` is optional, ignored context. Important decisions are tracked here and in the specification.

**Question:** Does training Pac-Man against a learned cooperative ghost team improve its escape performance compared with equal-budget training against a fixed, rule-based ghost team?

**Required:** G1 → P1 versus P1-Control. The original communication PPD and broader P0→G1→P1→G2 brainstorm are separate historical directions. We narrowed scope to reduce dependent learning stages and improve causal control. Explicit messages and power pellets are not mandatory; G2 requires separate authorization. Professor approval of the pivot remains pending.

## Git and preservation

Entry branch: `v2-research`, `6be2e6b6b067d7877b2e8f52665a28fa8d1303dc`, matching freshly fetched `origin/v2-research` with0/0 divergence. Remote V2 work was already integrated; no checkout/merge/reset was needed. Local `main` remains `b64c3e5`; `origin/main` is `1124fae`, already in V2 ancestry. Five navigation tests plus two V2 tests explain the initial85-test count.

Additional engineering/documentation changes in this session are **uncommitted** atop that revision; source hashes/diff identify the executed code. A private safety manifest records392 pre-existing untracked files. Existing audits/designs/toolchain files were not deleted or staged. Do not clean them or assume they should be committed.

## Verified now

- Unmodified branch:85 tests passed. Modified suite:90 tests passed, Windows `comp4900`, Python3.11.18 / torch2.5.1+cpu / NumPy2.4.6 / Pygame2.6.1. Current Mac verification unavailable.
- Teacher-free G1 bypasses teacher construction; old defaults remain teacher-assisted/communicating. New tests check reset calls, frozen P0 and silent feature/action invariance despite changed sender outputs/RNG.
- Required smoke:2 episodes×30 frames; actor/critic changed; sender unchanged; zero teacher data; constant delivered messages; frozen P0 file/in-memory weights unchanged; finite parameters and exact actor reload.
- Metrics:60 frames,6 movement-choice frames,10 ghost choices,6 optimizer updates. Frame-level credit assignment is still unresolved. GAE0.98 at gamma1 has an approximately50-frame decay scale, not a hard cutoff beyond which learning is impossible.
- Frozen arbitrary ghost loading and fresh-state policy initialization work at API level and preserve old rule opponents/trainer-state loading.
- Real-checkpoint API check used a historical teacher-assisted V1 ghost delivered silently, NOT trained V2 G1. Two arms started with identical P0 weights,120 frames each, parent files unchanged. DQN updates were9 vs10: fairness warning, not a P1 result.

The initial smoke failed at plain Git provenance after training because of repository ownership. A command-local safe-directory setting fixes it without global config changes. The failed attempt is recorded privately, not relabelled as successful.

## P0

`Artifacts/PacmanTimeRuns/PilotV3Seed21000/FinalPacman.pt`

SHA256 `b009114194525291a94cad0ada168688ce22fd31e9377e8bbcd9dd6929aa6548`.

Version `time-objective-double-dqn-v1`;100 candidate features;128/128 ReLU Q network. All choices learned, no planner override. Historical training:72 demonstrations,2500 warm updates,500 RL episodes against solo/random/pursuit/coordinated/two learned communicating teams. See [all-candidate provenance](Docs/P0Version2.json).

Selection retains the previously declared first seed, not a best-model ranking on consumed tests. Published485/504 escapes but failed original replacement gate; captures/waiting/placement weaknesses remain. Short repeated checks covered both mazes for legality/determinism, not new qualification. No `.Training.pt` states exist locally. P1/control must use identical weight-only initialization, copied targets and fresh optimizer/replay/RNG/counters, not alleged exact continuation.

## Next task: approve a bounded G1 pilot

[Proposed protocol](Docs/Experiments/G1TeacherFreePilot.json): seed18001;100 episodes;120-second horizon;lambda2;no teacher/messages;max360000 frames. Compare final and scheduled development checkpoints with the same initial actor, random/pursuit and coordinated references. Estimate5–20 CPU minutes with a recorded30-minute wall budget; estimate is provisional.

**Not launched.** Obtain explicit protocol/resource approval. A bounded runner with intermediate development checkpoints and interruption records still needs implementation/verification. Do not run the smoke tool for100 episodes as a substitute.

Progress needs useful penalized-delay improvement without increased elimination, with uncertainty and actual training trends. See protocol for the +0.5-second criterion and fallback decision. Diagnose inactive choices/GAE/update cadence before concluding teacher-free PPO cannot learn. Teacher fallback separately compares teacher, imitation-only and imitation+PPO; no claim that teacher roles emerged independently.

## Blockers and team dependencies

- No teacher-free learning pilot, useful G1 strategy or P1 experiment has completed.
- Full paired runner remains planned: fixed interactions, matched optimizer budget/exploration clock, same starting weights, both evaluation opponents. Current decision-clock trainer alone is insufficient.
- New API is not exposed by the old Pac-Man CLI. Its historical preservation manifest must not be overwritten to accommodate new code; create a new versioned experiment manifest/profile.
- Graph/interception-based cooperation metrics are defined in the research specification but not implemented/validated. Proximity is not effective defense evidence.
- Google Docs were inaccessible through the web tool; their contents, current final-report deadline and pivot approval were not verified.
- Nov15 feasibility decision; Nov23 scope cut; Dec6 defence video. Final-report deadline still needs course confirmation.

Francis can advance G1 and logs without waiting for Khush. The Pac-Man API/evaluator can be developed against historical checkpoints independently. Actual P1 waits for verified frozen G1 and a fair paired runner; Khush can take over those interfaces after his midterm.

## Evidence and history

[Current verification](Docs/Version2Verification.json); [documentation audit](Docs/Version2Research.md#documentation-reconciliation-audit). Private smoke artifacts: `Artifacts/VisualTests/V2GhostSmoke20261114Verified/`. Private safety/API checks: `Artifacts/VisualTests/V2Reconciliation20261114/`. They are ignored, not published experiment results.

[Previous navigation handoff](Docs/History/Pickup.PreV2.20261114.txt) is preserved verbatim. Those priorities are historical. Consumed suites include90000000,91000000,91011000,92011000. Seed92000000 was previously called reserved but needs audit before any fresh-test claim. Use a separately recorded test suite for V2.

- [Central decision log](https://docs.google.com/document/d/1RYip01l11TRF7lUNS8pFX4pwpGKc112yQmWT9ZRTP1U/edit)
- [External agent handoff](https://docs.google.com/document/d/1dNVX0tZyZlLnitfXe6h5Knb8MzlF55pbScOC11oSMIk/edit)
- [Defence script](https://docs.google.com/document/d/1-ONx5FIri6tNPL97n3ckjecmKWQkksD4arJinuyVah8/edit)

Implementation, source inspection and automated checks were AI-assisted. Human review and experiment approval are still required; test passage is not evidence that human review occurred.
