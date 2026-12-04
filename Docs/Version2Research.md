# Version 2 research contract

**Updated:** 2026-11-30. Positive course feedback supports the new question and frozen-opponent stages; the required formal Complete mark is not confirmed. **Approval:** internal direction; professor approval of the pivot is **pending**. The first G1 development pilot is completed and inconclusive; no learned-cooperation or P1/control advantage is claimed.

## Authority and current question

**Does training Pac-Man against a learned cooperative ghost team improve its escape performance compared with equal-budget training against a fixed, rule-based ghost team?**

Mandatory experiment: **G1 → P1 versus P1-Control**. Supporting analysis asks whether shared-reward ghost PPO develops useful exit coverage, pursuit/defense differentiation and responsive positioning. Four ghosts or a shared reward alone do not demonstrate cooperation.

Current explicit human instructions take precedence over older decisions. [AGENTS.md](../AGENTS.md) preserves engineering/safety/integrity rules; this document defines the research; [pickuphere.MD](../pickuphere.MD) records current engineering status. Actual code/configurations/recorded runs establish what exists. Historical documents are provenance, not authorization. Resolve material conflicts explicitly rather than using timestamps as authority.

## Background and evolution

The adapted game studies non-eliminating obstruction: four ghosts should delay a navigating Pac-Man rather than merely exhaust its lives. A virtual escape-game guard team is a motivating application; we make no untested player-enjoyment or physical-safety claim.

1. **Original PPD:** communicating versus silent ghosts against a frozen opponent; predefined exit-A/exit-B/no-reservation signals; teacher-assisted shared PPO.
2. **Broader V2 brainstorm:** P0→G1→P1→G2, possible defender/pursuer roles, and possible power pellets if exits became unreachable.
3. **Current narrowed design:** G1→P1 versus equal-budget P1-Control. Repeated adaptation would add multiple dependent learning successes, confound rewards/mechanics/opponent changes, increase compute, and weaken the causal argument. G2 is optional with explicit authorization; pellets and new mechanics are excluded.

Professor feedback requires: separate existing/new contributions; specify Pac-Man lineage; distinguish imitation from RL discovery; test2/5/10-second capture penalties separately; remove mandatory messages under full visibility; measure meaningful choices versus30Hz frames/credit assignment; use matched controls, reproducible artifacts and transparent AI assistance. This feedback motivates the pivot but is not evidence that it was approved.

## Existing versus new inventory

| Component | Origin and current status |
|---|---|
| Two-exit maze dynamics, legal masks, five lives, captures/respawns, portals | Existing V1; retained and covered by tests. No new maze, speeds or collision mechanics. |
| Time-trained Pac-Man Double DQN and three final policies | Existing V1; inherited, not a new V2 contribution. |
| Shared movement actor, centralized critic, joint PPO/GAE | Existing V1 infrastructure in `Source/Training/CommunicationPPOTrainer.py`. Not a new PPO algorithm. |
| Sender/bus, teacher demonstrations, communication benchmarks | Historical V1; retained but inactive in mandatory V2 G1. |
| Teacher-free configuration and compatible time-policy loading/reset | Remote V2 work at6be2e6b, inspected and verified locally. |
| Frozen in-memory P0, decision/frame/update accounting, stronger smoke assertions | Current V2 engineering changes, verified by tests/short runs. |
| Arbitrary frozen ghost loading and P0 weight-only initialization APIs | Current V2 integration building blocks, tested; not actual P1 results. |
| Teacher-free G1 pilot | Completed100episodes; positive score point estimate but inconclusive interval, gain mainly reduced capture cost. No useful cooperation established. |
| Valid cooperation metrics, matched P1/control experiment | Planned. No adaptation improvement established. |

## Environment and scores

See [EnvironmentSpecification.md](EnvironmentSpecification.md). Two existing mazes/seven supported maze/exit combinations; two top gaps sampled at reset and fixed across respawns; five lives;30Hz; equal100px/s research speeds. No pellets/fruit/frightened mechanics. Legal node-based ghost movement prohibits arbitrary stopping/reversal; mode/dead-end restrictions remain. Contact precedes escape; time continues across immediate respawn. Full-state observations are permitted. H=120s is the research horizon; the one-second smoke is not that experiment.

Ghost task score, with captures C and lambda initially2 seconds:

- Pac-Man escape: `T - lambda*C`.
- Pac-Man alive at timeout: `H - lambda*C`.
- Last-life loss: `-lambda*C` (all elapsed delay forfeited).

`getGhostLearningReward` emits elapsed frame time minus capture costs, and cancels elapsed time on last-life loss. Its undiscounted sum equals this score. Tests now check lambda2/5/10 and all outcomes. Lambda is a soft cost, not a safety guarantee. Sensitivity runs must be separate from the main treatment/control comparison; do not select a cost using final test results.

Pac-Man task score: escape `-T`; timeout or last-life loss `-2H`; no extra nonfinal capture cost. Scaling and terminal-zero potential shaping are optimization details, not alternate evaluation objectives. `RewardManager` still contains the legacy life-priority Pac-Man dictionary; the time trainer uses `PacmanTimeRewards.py`, not that legacy Pac-Man score. Neither historical score is silently rewritten.

## P0: selected frozen existing policy

[P0Version2.json](P0Version2.json) records all three candidate metadata/configurations, original source-manifest paths and SHA256 values.

- Selected: `Artifacts/PacmanTimeRuns/PilotV3Seed21000/FinalPacman.pt`.
- SHA256: `b009114194525291a94cad0ada168688ce22fd31e9377e8bbcd9dd6929aa6548`.
- Family: `time-objective-double-dqn-v1`, 100 candidate features →128 ReLU→128 ReLU→1 Q value, legal five-action masking.
- Deployment: neural node/corridor actions with three-frame bounded intervals and event interruptions; no planning or safety override. Engineered route/motion features are still used.
- Training:72 heuristic demonstrations,2500 warm-start updates,500 RL episodes,32-decision returns, gamma1, Adam learning rate0.00005. Mixed solo/random/pursuit/rule-coordinated/two historical communicating ghost teams; difficult training-seed replay. Demonstration assistance is disclosed.
- Provenance: Plan records Git52215e7 plus working-tree source hashes; commit identity alone does not specify uncommitted training code. Published final-policy hashes match bytes locally.
- Selection rationale: preserve the previously declared first seed, not a retrospective ranking of held-out performance. All three models are retained; none passed the original replacement gate. Historical escape counts were485/504,485/504,435/504; local earlier audit and navigation reports are separate historical evidence.
- Known limitations: captures, waiting/reversals and placement-specific failures; not optimal or unbeatable. Stronger planning-assisted policy is a named historical reference, not silently substituted P0.
- Two short repeated checks with actual P0 covered both layouts for legal/deterministic evaluation and unchanged weights; not new performance qualification.
- Policy-only checkpoint exists; exact optimizer/replay `.Training.pt` states do not exist in this checkout. P1/control must start identically via fresh-state weight initialization, not claimed exact continuation.

## G1: silent cooperative PPO

Use `CommunicationPPOTrainer` and `CommunicatingGhostTeam`, not the older REINFORCE `GhostTrainer`. Shared46-feature movement actor and44-feature centralized critic use64/64 tanh networks. The historical29-feature sender network remains for checkpoint compatibility.

Core configuration: zero demonstration episodes AND zero demonstration updates, `communication=False`, shared reward, frozen P0. The zero path never constructs the coordinated teacher. Time-policy state resets at every episode; loaded P0 network is eval-mode and gradients disabled.

Silent compatibility behavior: all delivered intents equal2/no reservation; actor/critic receive no learned sender content, and sender log-probability/entropy terms are gated off. The sender is still computed/sampled internally; it is not an architecture with no sender. Sender weights/RNG changes were tested not to affect movement inputs/actions. Silent-mode sender weights do not update. Load/evaluate G1 explicitly with `communicationMode='silent'`; the historical loader default remains normal for compatibility.

Initial PPO settings remain frame-level: gamma1, GAE0.98, clip0.2, entropy0.005, learning rate0.0003, four-episode batches, three epochs, minibatch128. Defaults still enable historical teacher/messages; Version2 must explicitly disable both. This is shared-actor, centralized-critic joint PPO, not claimed exact published MAPPO or decentralized local sensing.

Metrics now distinguish simulation frames, frames with at least one legal movement choice, individual ghost choices, message decision frames, optimizer steps and actor/critic update batches. The verified60-frame smoke had only6 movement-choice frames and10 individual choices. At30Hz, GAE0.98 has a roughly50-frame/1.67s decay scale; value bootstrapping can propagate information beyond it. This is an unresolved feasibility concern, not a proof of failure or an event-based fix. Measure pilot trajectories and propose a one-variable event/junction change only if evidence justifies it.

## P1 and P1-Control: main causal comparison

Treatment trains Pac-Man against frozen G1; control trains against fixed `CoordinatedGhostTeam` (balanced rule-based exit reservation). This is the predeclared stronger control, not chosen after final scores. Freeze both opponents. Evaluate both resulting policies on BOTH opponents and compare with starting P0. Additional opponents measure bounded transfer only.

Independent variable: training opponent. Hold starting online/target weights, fresh optimizer/replay state, architecture, reward/shaping, exploration schedule, training RNG protocol, interaction budget and optimizer budget fixed. Disable additional teacher/navigation stages and set hard-case curriculum to zero in the proposed paired protocol to keep reset sampling comparable. Check those choices before the final runner is approved.

Verified API: `makeOpponent('frozenLearned', seed, checkpoint=...)` loads a specified silent ghost and disables gradients on actor/sender/critic. `PacmanTimeConfig.frozenGhostCheckpoint` records the exact path/hash; a new opponent object resets each episode. `initializeFromPolicyCheckpoint(path)` requires a fresh, demo/navigation-disabled trainer, copies online and target weights and retains fresh configured RNG/optimizer/replay. Checkpoints/states record both parent identities; changed frozen checkpoint bytes fail validation. Old rule opponents and format2/3 state loading remain tested.

**The paired runner has passed its integration smoke test.** The earlier 120-frame integration produced 9 versus 10 DQN optimizer steps because the historical trainer updates by decision count. `Pivot.RunP1Pair` uses a frame clock for exploration and optimizer updates, and draws maze and ghost reset seeds by training seed and episode index, independently of replay sampling. At a study cutoff it bootstraps pending returns from the final observed board. Natural escape, elimination, and timeout keep their usual targets.

The smoke run used the pinned episode-300 G1 from seed 18002 and the handwritten coordinated team. P0 starting weights matched. Each arm used 696 frames and 34 updates on the same frame numbers, despite 248 versus 238 decisions. Both policies changed and evaluated on matched cases against both opponents, with P0 included. This verifies the comparison machinery. The approved development run completed 100,000 frames and 8,284 optimizer updates per arm. The combined 30-minute cap expired during evaluation, and the original runner buffered all evaluation cases in memory. The trained checkpoints passed integrity checks. A separate evaluation command now persists each completed case. The approved evaluation-only pass finished all 168 games in 522.7 seconds. P1 scored 46.67 points above P1-Control on G1 and 15.43 points below it on the handwritten team. The equally weighted advantage was 15.62 points. P0 outscored both on each opponent. This is one development seed. See [the paired evaluation report](../Pivot/Reports/P1PairDevelopment22001/Evaluation.md). The development comparison used 28 known cases and assessed failure-inclusive score, escape rate, and time on common successful cases.

**Verified locked-seed test.** The replication completed the same 100,000 frames and 8,284 updates per arm in training seed 22002. The two adaptation seeds were evaluated on the same 28 newly seeded case slots across seven familiar layouts. P1 beat P1-Control against G1 by 68.16 and 41.86 points. It trailed P1-Control against the handwritten team by 13.07 and 90.54 points. The equal-weight advantage changed from +27.55 to -24.34. P0 scored highest across the two equally weighted opponents for both seeds. The evidence supports adaptation to the pinned G1 and shows a transfer cost. [Locked test report](../Pivot/Reports/P1LockedTest/Report.md).

**Verified transfer follow-up.** Both frozen Pac-Man pairs faced the alternate learned team from seed 18001 at episode 300 and deterministic pursuit ghosts. Neither adaptation arm trained against either evaluation opponent. Their common P0 had prior pursuit exposure. P1 led the matched control by 11.13 and 15.98 points with equal opponent weights. Rankings on each individual opponent varied by seed. P0 had the highest combined score for both seeds. This was a follow-up on seven familiar layouts. [Transfer report](../Pivot/Reports/P1TransferTest/Report.md).

**Verified independent-ghost follow-up.** A new seed-18003 PPO team trained from scratch for 300 episodes against separately trained Pac-Man seed 21001. The evaluated P0, P1 and P1-Control were excluded from ghost training. Every policy faced this frozen team on the same 28 fresh reset cases across seven familiar layouts. P1-Control led in seed 22001 and P0 led in seed 22002. P1 trailed the control by 21.13 points in the first seed and led it by 4.24 in the second. This one independently trained team gives no consistent winner across adaptation seeds. [Independent-ghost test report](../Pivot/Reports/P1IndependentGhostTest/Report.md).

**Proposed stronger G1.** P0 escaped 27 of 28 development cases against the original G1. The proposed continuation retains PPO and the reward. The readiness target is at most five escapes out of 28, with at least one escape and at most one final-life elimination. A separate matched suite would confirm readiness before training a new P1 pair. The approved first block adds at most 100 episodes, 60,000 simulation frames, or 15 minutes. [Continuation protocol](Experiments/G1Strengthening18002Through400.json).

**G1 continuation result.** The approved run hit 60,000 additional frames after 93 completed episodes. The last full PPO batch, episode 392, was evaluated on the same 28 development cases. P0 still escaped 27 of 28. Penalized delay rose from 11.61 to 16.55 seconds, and captures per round rose from 1.18 to 1.89. Time before first capture or round end rose by 0.13 seconds. Mean time after the first capture rose by 6.03 seconds. This checkpoint missed the five-escape target. [Continuation report](../Pivot/Reports/G1Strengthening18002/Report.md).

**Capture-cost pilot, interrupted.** Both arms restored episode 300. The two-second arm completed its planned 40 episodes. A server restart interrupted the five-second arm after episode 318. The last shared completed PPO batch, episode 316, was evaluated on the same 28 cases at a common two-second scoring cost. P0 escaped 22 cases versus 21, and was eliminated in six versus seven, for the two- and five-second training costs, respectively. Both had zero alive timeouts. This early diagnostic does not establish an episode-340 result or a reward winner. [Capture-cost report](../Pivot/Reports/G1CapturePenalty18002/Report.md).

**Exit-approach audit.** On the two-second episode-316 checkpoint, frozen P0 reproduced all 22 recorded escapes. From the factual ghost positions, a legal interception on P0's recorded route was possible in six cases at two seconds before escape, and in none at one second or half a second. This is evidence of late positioning on the chosen approach, with no direct measure of the unused exit or clustering. [Coverage audit](../Pivot/Reports/G1Coverage316/Report.md).

```powershell
python -m Pivot.RunP1Pair --config Docs/Experiments/P1PairSmoke.json --output Pivot/Runs/P1PairSmokeRecheck
```

## Cooperation and counterstrategy metrics (planned, not yet validated)

- Performance: shared score, all-case Pac-Man score, escape/elimination/alive-timeout rates, captures/lives, duration median/tails and per-maze/exit/opponent breakdowns.
- Effective coverage: define exit-approach corridors on the graph. A coverage candidate must have a plausible interception time under current edge direction, permitted turns, access/release restrictions, portals, speeds and mode timing—not just small Euclidean exit distance. Validate candidate interception with legal replay from an episode prefix before counting it as effective defense. This measures a specified route opportunity, not a universal unbeatable blockade.
- Simultaneous coverage requires distinct ghosts with validated opportunities for the two exits at the same sample; do not double-count one nearby ghost as a two-exit strategy.
- Role analysis: report time-varying verified coverage versus pursuit/closing-distance behavior by ghost, with clustering/dispersion on graph distances. Exclude spawn/release artifacts and do not impose two-defender/two-pursuer assignments.
- Route response: relate ghost repositioning to recorded Pac-Man junction/route changes. Different trajectories and position correlations alone are not causal evidence of cooperation or counterstrategy.
- Pac-Man: paired lost/gained escapes, overall score including failures, successful timing with counts, captures, detours/reversals and route selection on both opponents. Fast successful cases cannot conceal more failures.

Implement/test definitions before final holdout evaluation. Initial G1 pilot may report performance/choice metrics while these behavioral measures remain planned. No role-shaping rewards or claims from a single replay.

## Pilot, controls and fallback gates

[G1TeacherFreePilot.json](Experiments/G1TeacherFreePilot.json) is the authoritative bounded development protocol. Explicit human approval was given; the pilot completed on November 30 using tested `Pivot/RunG1Pilot.py`. Initial/reference evaluations preceded training. The [report](../Pivot/Reports/G1TeacherFreePilotSeed18001/Review/Report.txt) records100episodes/27,313frames/672updates/302.75worker seconds. Final-minus-initial score is+1.364s with descriptive paired95[-0.508,3.530]; maze0 regressed0.150s while maze1 gained2.879s. Reduced capture penalties explain the score gain; matched successful escapes became0.642s faster. The rule-coordinated score13.436s exceeds final G1 score7.290s. Improvement remains inconclusive, no cooperation claim is supported. No larger training or P1 begins before human review. The original proposal is archived in `Docs/History/G1TeacherFreePilot.Proposal.20261114.json`. Training excludes development reset seeds, while all seven maze/exit layouts remain shared. This is not unseen-maze generalization. Initial question: can teacher-free PPO improve over its own initial policy, not can it beat every reference?

Compare the same initialization at0/25/50/100 episodes and fixed random/pursuit/coordinated references on a declared28-case development suite. Preserve all outcomes/checkpoints. Three training seeds are the target for the main study; the first one-seed pilot is feasibility evidence only. A point gain at least0.5 seconds in penalized delay with no higher elimination rate is the proposed practical progress criterion, accompanied by paired differences/uncertainty and both-maze breakdowns. An interval spanning zero is inconclusive, not success.

If no progress, audit choice density, update counts/gradients, exploration, feature/reward scales, GAE and opponent difficulty. Propose one justified correction or a second bounded independent-seed check; obtain approval rather than launch a sweep. Teacher assistance is a separately approved fallback after stable but unsuccessful predefined feasibility work, not an automatic switch. It must compare handwritten teacher, imitation-only checkpoint and PPO after imitation with matched evaluation; teacher roles are not independently discovered PPO strategies. G2 requires explicit authorization and equal-budget fixed-P0 continuation control.

## Reproducibility, scope and deadlines

Record hypothesis/owner/date, Git base plus actual source hashes/diff, configs, starting/opponent hashes, seeds, environment/rewards, frames/choices/updates, runtime, checkpoints, evaluation cases and negative/interrupted results. Document AI-assisted changes and actual human checks; automated tests do not imply human review.

Keep development separate from fresh final suites. Historical consumed seeds include80000000,82000000,90000000,91000000,91011000,92011000 and local initial reference seeds. Seed92000000 was described as reserved in navigation history; that claim needs audit, not automatic reuse. The consumed first G1 development suite seed is119000000; it is not untouched final evidence. Final suite identity is deliberately not declared untouched until the experiment history has been checked. Report per-training-seed variation; repeated deterministic maze/exit cases are not independent environments and episode bootstrap intervals do not establish multi-seed robustness.

Capture sensitivity2/5/10 is a SEPARATE experiment holding other factors fixed. No cost sweep, new reward, learning rate or observation change inside the main P1/control contrast. Preserve failed/interrupted runs and historical checkpoint bytes.

Excluded unless separately authorized: explicit learned communication, power pellets/vulnerability, new mazes, partial observability, recurrent policies, forced roles, endless self-play, new algorithm families and mandatory G2.

Nov15: assess teacher-free feasibility/fallback, not assume learning. Nov23: scope cut; prioritize a rigorous G1 study if adaptation is unreliable. Dec6: defence video deadline supplied by the team. Final-report deadline and scope approval require course confirmation; older October/November10 schedules are historical.

## Documentation reconciliation audit

| File | Action | Reason | Verification |
|---|---|---|---|
| AGENTS.md | Updated | Current question/hierarchy/scope; original numbered engineering rules retained; old roadmap labelled historical | Source/diff reviewed; section-preservation check |
| README.md | Updated; old text archived | Current entry point and executable smoke/tests, no fictitious P1 command | Commands checked; local links checked |
| pickuphere.MD | Updated; old text archived | Current refs,90 tests, P0, actual checks, blockers and next task | Git/source/run records checked |
| brain.MD | Updated locally | Current status before older history; ignored, not assumed available remotely | Local existence/read/write checked |
| Docs/Version2Research.md | Updated; initial contract archived | Authoritative current scope, controls, provenance and planned work | Compared with current human specification/code |
| Docs/P0Version2.json | Added | All-candidate provenance and selected time-policy identity | Checkpoint/metadata/hash/legality/repeat checks |
| Docs/Version2Verification.json | Added | Concise measured status and links to ignored local evidence | Recorded runs, not intended experiments |
| Docs/Experiments/G1TeacherFreePilot.json | Updated after explicit human approval; proposal archived | Same pilot settings, new Pivot output location and tested runner | 93 tests, short runner checks; completed pilot report and source hashes verified |
| EnvironmentSpecification.md | Clarified | Correct stale implementation statements; distinguish legacy reward dictionary | Actual environment/feature/reward sources |
| CommunicationMilestone.md, PacmanTimeLearning.md, CourseConcepts.md | Historical notices added | Preserve results/conditions; prevent obsolete priorities overriding V2 | Original body retained |
| Docs/History/ | Original guidance snapshots | Preserve navigation/communication planning history | Byte copies of pre-edit text |
| Docs/Architecture.md; CLAUDE.md; .claude/; .github/copilot-instructions.md | Missing, not invented | No such guidance found | File discovery/existence checks |
| Additional AGENTS.md / tool-specific instruction trees | None found outside root in project source | No hidden repository instruction conflicts discovered | Hidden/nonignored file discovery; .agents/.codex absent |
| Local audits/campus handoff/preliminary design | Historical, untouched | Private/untracked evidence, not current authority | Pre-existing file-hash manifest |

Documentation consistency is not empirical correctness. The status source is [Version2Verification.json](Version2Verification.json); underlying smoke artifacts are ignored and not published results. The original November14 audit performed no long experiment or push. On November30 the explicitly authorized bounded pilot completed; no historical output was overwritten and no destructive Git operation was performed.

## Living references and access limitations

- [Central decision log](https://docs.google.com/document/d/1RYip01l11TRF7lUNS8pFX4pwpGKc112yQmWT9ZRTP1U/edit)
- [Updated agent handoff](https://docs.google.com/document/d/1dNVX0tZyZlLnitfXe6h5Knb8MzlF55pbScOC11oSMIk/edit)
- [20-minute defence script](https://docs.google.com/document/d/1-ONx5FIri6tNPL97n3ckjecmKWQkksD4arJinuyVah8/edit)

All three were inaccessible through the web tool on2026-11-14. Their contents were not read or modified; professor approval was not verified. Current written human instructions and repository evidence were used. The defence must discuss actual G1/P1/control results, including negative findings, rather than fictional successes.
