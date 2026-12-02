> **Tactical ghost pilot completed.** P0 escaped 28/28 against the initial team and both trained seeds. None achieved an alive timeout. The proposed next check is one guard and three pursuers on matched junctions. [Results and reward discussion](Pivot/Reports/G1TacticalLearning/Report.md).

> **Four-role prototype evaluated.** The two guards, pursuer and cutoff team allowed 19 escapes, caused nine eliminations and exceeded two captures in 21/28 games. Six distinct guard contacts prevented an immediate escape under every tested alternative; five came after the budget was spent. [Results and replay command](Pivot/Reports/FourRolePrototype/Report.md).

> **Two-ghost turn check complete.** In 28 development games, none of 40 alternate pairs of simultaneous early turns produced a qualifying capture-free detour. [Paired results](Pivot/Reports/G1JunctionTurns/Report.md#two-simultaneous-turns).

> **Single-ghost turn checks complete.** Nearer-exit, farther-exit and projected-junction choices yielded zero qualifying capture-free detours. In 20 alternative moves near P0, nine changed escapes into contact; the largest same-life escape delay was 0.37 seconds. No reward or G1 change. [Results and limitations](Pivot/Reports/G1JunctionTurns/Report.md).

> **Reversal audit complete.** At 14/27 sampled reversals a direct exit worked against the frozen ghosts. Both tested routes led to capture at the other 13. All 15 successful route branches had a legal interception available in hindsight. [Cases and limits](Pivot/Reports/G1StreakRescore/Report.md#route-checks-at-p0s-reversals).

> **Longest-streak reward checked offline.** It discounts rounds prolonged by respawns. The top three streak scores also featured frequent P0 reversals. [Rescore and interpretation](Pivot/Reports/G1StreakRescore/Report.md). No new training.

> **G1 positioning pilot complete.** Both endpoints allowed 20/28 escapes with eight eliminations and zero alive timeouts. The two 20,000-frame budgets produced 423 and 477 PPO updates. Neither checkpoint met the G1 milestone. [Paired results and next diagnostic](Pivot/Reports/G1PositionPair18002/Report.md).

> **G1 positioning reward candidate.** A frozen replay check flagged 13/16 open routes on the original development escapes and 4/6 on a second seed suite. Alternative legal turns changed the score in 20/28 sampled games. The live reward and PPO checkpoints are unchanged. [Evidence and proposed paired pilot](Pivot/Reports/G1PositionSignal316/Report.md).

> **Exit-approach audit complete.** Of the 22 reproducible escapes against the two-second episode-316 G1, 16 had no legal interception even starting two seconds before escape. The remaining six had one opportunity each, all gone by the final second. First milestone discussed: 14 escapes out of 28 while keeping eliminations to at most one. [Coverage audit](Pivot/Reports/G1Coverage316/Report.md).

> **G1 capture-cost pilot interrupted.** The last shared finished PPO batch was episode 316. P0 escaped 22/28 against the two-second arm and 21/28 against the five-second arm. All non-escapes were eliminations. The two-second arm reached episode 340, while the server restart ended training on the five-second arm after episode 318. [Capture-cost report](Pivot/Reports/G1CapturePenalty18002/Report.md).

> **G1 strengthening result.** The 60,000-frame cap stopped the authorized continuation after 93 complete additional episodes. The episode-392 diagnostic scored 16.55 versus 11.61 at episode 300, but P0 still escaped 27 of 28. Most extra time came after the first capture. The target remains 5 escapes out of 28. [Continuation report](Pivot/Reports/G1Strengthening18002/Report.md).

> **Current result (2026-12-01).** The independently trained ghost team completed 300 episodes against separate Pac-Man seed 21001. The saved P0, P1 and P1-Control were used only after the team was frozen. On the matched test P1-Control led in seed 22001 and P0 led in seed 22002. See [the independent-ghost report](Pivot/Reports/P1IndependentGhostTest/Report.md). All 98 automated tests passed. Raw runs are local and Git-ignored.

> **Current result (2026-12-01).** The two-seed transfer test is complete against learned seed 18001 and pursuit. P1 led P1-Control by +11.13 and +15.98 points with equal opponent weights. The winner against each opponent changed between seeds. Original P0 scored highest across both opponents for both seeds. Pursuit was excluded from the adaptation arms and was familiar to their common P0. See [the transfer report](Pivot/Reports/P1TransferTest/Report.md). Raw outputs are local and Git-ignored. All 98 automated tests passed. Earlier results below describe previous evaluations.

> **Current result (2026-11-30).** The seed 22002 replication and the locked evaluation of both seeds are complete. Each arm used 100,000 frames and 8,284 scheduled updates. P1 beat P1-Control on G1 in both seeds and trailed it against the handwritten team. The equal-weight P1 advantage was +27.55 for seed 22001 and -24.34 for seed 22002. P0 had the highest equal-weight score in both comparisons. The locked suite uses fresh seeds on seven familiar layouts. See [the combined report](Pivot/Reports/P1LockedTest/Report.md) and [the shared failure replay](Pivot/Reports/P1PairDevelopment22001/SharedFailureAudit.md). Raw outputs are local and Git-ignored. Review the two-seed result before authorizing further experiments. Earlier development entries below describe earlier stages.

> P1 development evaluation complete. The approved evaluation-only pass finished all 168 games in 522.7 seconds. P1 scored +46.67 versus P1-Control on G1 and -15.43 on handwritten ghosts, for +15.62 across the equally weighted opponents. Original P0 scored highest on both. Both training arms used exactly 100,000 frames and 8,284 updates. Results use one training seed and the same 28 development cases. [Full report](Pivot/Reports/P1PairDevelopment22001/Evaluation.md). Local raw evidence under Pivot/Runs/P1PairDevelopment22001Evaluation.

> P1 development training completed with 100,000 frames and 8,284 exact scheduled updates per arm. The 30-minute cap stopped evaluation. Both checkpoints and budgets verified; the original run saved no final evaluation. The separate evaluation command is ready and saves results by case. [Training status and evaluation-only plan](Pivot/Reports/P1PairDevelopment22001/TrainingStatus.md). The additional 15-minute evaluation budget is pending approval.

> P1 and P1-Control runner passed a short matched smoke test using the real frozen G1 seed 18002 at episode 300. Initial P0 weights and frame/update schedules matched. Both arms used 696 frames and 34 optimizer updates, with 248 versus 238 decisions. Both arms and P0 replayed the same cases on both opponents. See [P1 comparison](Docs/Version2Research.md#p1-and-p1-control-main-causal-comparison) and [proposed development profile](Docs/Experiments/P1PairDevelopment.json). 95 repository tests passed. Development training awaits budget approval.

> Both approved 300-episode G1 budget checks are complete. Scores improved from 7.29 to 15.00 s and 7.74 to 11.61 s, and time before the first capture or episode end increased in both seeds. The preregistered numerical gate passed. Seed 18001 used more captures than at episode 100 and was recovered after a Windows logging failure at episode 189. See [the budget check](Pivot/Reports/G1LongerTraining/Report.md). G1 tuning stops here. Episode-300 checkpoints are candidates for a matched P1/control runner.

> The approved G1 replication completed 100 episodes with fresh seed 18002 and matched settings. The ghost score moved from 5.92 to 7.74 s (paired descriptive interval for change ?0.92 to +4.58 s). Mean time before the first capture or escape fell by 0.05 s, while time after the first capture rose by 1.24 s across all cases. The [two-run report](Pivot/Reports/G1PilotReplication.md) has results and watch/train commands. Further training awaits human review.

> G1 route audit reproduced all 84 logged outcomes, frame counts, and capture counts. Mean time before first capture or escape rose 1.22 s from initial to episode 100. The 11 paired capture-free escapes gained 0.20 s on average, and the handwritten team still produced substantially more detours. See [the route replay report](Pivot/Reports/G1TeacherFreePilotSeed18001/Review/RouteReplay.md). The proposed next run is one independent seed (18002) under the same pilot caps, pending approval.

> Completed pilot (2026-11-30): 100 episodes, 27,313 frames, 672 updates, 302.75 worker wall seconds. P0/sender unchanged, finite networks, zero development reset-seed overlap. Initial/final score 5.926/7.290 seconds; paired descriptive95 [-0.508,3.530]. Gain is mainly reduced capture penalties; matched successful escapes were 0.642s FASTER against trained ghosts. Rule-coordinated score13.436s. No learned blocking/cooperation established. [Detailed report](Pivot/Reports/G1TeacherFreePilotSeed18001/Review/Report.txt). All checkpoints preserved locally under ignored Pivot/Runs/G1TeacherFreePilotSeed18001. Stop for human review: no sweep, teacher fallback or P1 authorized. Next: inspect matched trajectories/decision diagnostics and agree one bounded next experiment. Earlier in-progress and November 14 snapshots below are historical.

> G1 pilot update (2026-11-30): `Pivot/RunG1Pilot.py` is implemented; 93 tests and docs checks pass. Tiny infrastructure and hard-deadline checks passed. The authorized teacher-free silent pilot is RUNNING in ignored `Pivot/Runs/G1TeacherFreePilotSeed18001/`; initial/reference evaluations precede training. No result or cooperation claim yet. The original proposal is preserved in `Docs/History/G1TeacherFreePilot.Proposal.20261114.json`. New run settings remain in `Docs/Experiments/G1TeacherFreePilot.json`. Shared layouts are intentional, but training excludes all development `(mazeIndex, environmentSeed)` pairs. Positive course feedback supports the pivot; an explicit Complete mark is still unconfirmed. Earlier snapshots below do not describe the current run status.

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
