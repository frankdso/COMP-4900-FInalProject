> **Historical scope notice (2026-11-14):** Historical Version1 communication/teacher-assisted experiment. Current mandatory research is G1 -> P1 versus P1-Control, without explicit messaging; see [Version2Research.md](Version2Research.md). Original results and conditions below are retained, not reclassified as Version2 evidence.

﻿# Life-preserving learning and communication milestone

## Authorized scope and exit variation

The user requested the reward comparison, trained escaping Pac-Man, stronger ghost learning, and explicit ghost communication/blocking. Exits are sampled using the episode seed at reset and stay fixed through life-loss respawns. The next episode can change exits. Current coverage is two mazes and seven exit pairs, not unseen-maze generalization. No mid-episode moving-exit mechanic is introduced.

The imported side tunnels also remain active for Pac-Man and ghosts. The first maze has one left/right tunnel pair at tile row17; the second tutorial layout has two pairs at rows4 and26. These are graph connections, not winning exits or unrestricted wall traversal. Classic Pac-Man has a wraparound side tunnel ([Dossier glossary](https://pacman.holenet.info/#Glossary)); the second layout is not an exact reproduction of the original arcade maze. Ghost route features include the tunnel connections. Learning to intercept Pac-Man on the landing side is a specific behavior to test, not an assumed consequence of having those features. The replay inspector now records observed tunnel uses, landing proximity and subsequent avoidance; these are descriptive checks rather than proof of learned interception.

## Capture-cost comparison: complete

Two training seeds9000/9001,1000 episodes per reward variant,0 versus2-second cost per capture; evaluation200 fresh matched cases per variant. Both policies were evaluated using the SAME2-second cost.4000 training and800 evaluation rounds completed. The baseline default remains0 to preserve old experiments; new training uses2 seconds. A final-life loss forfeits elapsed delay and also pays capture costs.

| Seed | Training capture cost | Penalized team score | Escapes /200 | Final-life losses | Mean captures |
|---|---:|---:|---:|---:|---:|
|9000|0s|6.001s|191|9|1.12|
|9000|2s|6.442s|197|3|0.63|
|9001|0s|5.984s|193|7|0.76|
|9001|2s|6.614s|199|1|0.60|

Paired score gains were0.441167s, descriptive episode bootstrap95%[-0.119529,1.030717], and0.629833s [0.119650,1.221792]. Captures and last-life failures decreased in both seeds. Raw successful time changed8.629->7.819s and7.777->7.853s, so longer raw time was not consistent. This is a measured survival/delay tradeoff, not proof that intentional sacrifices are impossible. Results in Artifacts/CapturePenaltyExperiment.

## Pac-Man learner and opponent qualification

Modern CPU PyTorch implementation, no upstream PacmanDQN code copied. Double DQN uses a separate target network, replay, epsilon-greedy exploration, legal masks, and full-state29-feature candidate-action inputs. Expert demonstrations and an auxiliary margin imitation loss come from our existing handwritten policy. This is demonstration-assisted learning.

The initial per-frame exploratory development run was interrupted before qualification because exploration could reverse on every frame and produced inefficient training. Artifacts/PacmanDQN preserves its plan, partial checkpoint, source archive and interrupted Status.json; it is not a completed experimental result.

The corrected v2 learner chooses actions at junctions and uses fixed handwritten reactive avoidance between junctions. Replay transitions are variable-duration options ending at a node, capture or terminal state. Undiscounted gamma1 means accumulated rewards and target bootstrapping need no duration discount. The safety controller is an explicit part of this opponent; do not call it a fully learned controller. Its protocol is100 demonstration episodes,1500 reinforcement-learning episodes,1500 imitation warm-start updates, final checkpoint only. Training horizon60s; qualification uses the unchanged120s comparison horizon. Failure training score includes an extra-10 penalty, and maze-distance potential differences telescope. Successful score preserves escape/lives/time priority.

Predeclared observed qualification gates: solo100% escapes and mean<=6s; random>=98% escapes with mean<=0.5 captures; pursuit>=98% escapes with mean<=0.5 captures. Separate qualification seed110000,100 episodes per matchup. These are operational acceptance criteria, not proof of optimality or an absolute upper bound on opponent strength.

The completed v2 run escaped all 300 qualification rounds but failed the solo-speed gate: 11.473s mean with 9.85 reversals per solo round. Random-ghost rounds averaged 8.255s/0.22 captures; pursuit rounds 6.546s/zero captures. This failed report is retained at Artifacts/PacmanDQNJunction/Report.json.

The explicitly named v3 planning-assisted deployment uses those same frozen final weights, with a fixed route-planning controller when ghosts are disabled or all are farther than 96 pixels. Near ghosts, the learned junction policy remains active; the original fixed corridor avoidance remains active between junctions. This is a hybrid opponent, not a fully learned Pac-Man. Its qualification uses fresh seed150000 and the same gates. Source weights, the controller and its source archive are recorded at Artifacts/PlanningPacman; no intermediate checkpoint was selected. All six gates passed: solo 100/100 escapes, 4.943s mean; random 100/100, 6.952s, 0.23 captures; pursuit 100/100, 5.751s, zero captures. This operational qualification is limited to these matchups and layouts.

## Communication and stronger MARL: implemented, not yet qualified

Each ghost can choose one of three semantic intent symbols: cover exitA, cover exitB, or no reservation. A MessageBus publishes all four simultaneously every15 simulation steps(0.5s). Movement decisions consume the delivered intents. Messages reset on life loss, use explicit seeds, and never alter the game state. These are learned choices over supplied meanings, not emergent language or a reproduction of RIAL/DIAL.

Shared neural movement and message actors use a centralized team-value critic. PPO uses clipped joint-action/message probability ratios, episodic GAE, gamma1, and a60s horizon. Dense ghost learning reward sums exactly to elapsed delay minus2s per capture, forfeiting elapsed delay on last-life loss; training applies a constant10s return scale. Legal masking retains the established movement restrictions. Actors retain full-state execution observations: do not claim a local-observation CTDE architecture.

A balanced-exit planner provides a rule-based communicating baseline and demonstration warm start. It assigns two ghosts to each exit by route costs and discourages clumping/contact. Its programmed tactics must be distinguished from learned refinements. Both communicating and separately trained silent controls receive corresponding demonstrations. Planned training: seeds12000/12001,1000 episodes per variant plus20 demonstration episodes,500 warm-start updates. Evaluation200 fresh cases per variant plus muted/shuffled same-model interventions, planner and historical learned reference. No best-seed/checkpoint selection. Ghost training refuses an unqualified opponent unless --allow-unqualified is explicitly supplied for a labeled debug run.

Acceptance evidence must include frozen-opponent delay, captures/failures, message-ablation effects, matched capture-free trajectories, and visible playback. Nearby ghost presence at both exits is only a proxy, not proof of blocked routes. An ablation can suffer input-distribution shift; the separately trained silent baseline helps interpret it. No claim of successful learned blocking is made before results exist.

### Intermediate development replay

The first seed's 800-round checkpoint reproduced a capture-free example on maze1/reset130008/ghost1130017, exits at columns6 and18. Normal messages: 9.667s, 940.667 traveled pixels, one reversal. The same checkpoint with messages muted: 5.3s, 514 pixels, zero reversals. Ghosts disabled: 5.0s, 482 pixels. Six avoidance-associated events were recorded. At 9 of 44 ghost movement decisions, replacing the message input with silence changed the preferred action; mean probability total variation was0.17665. The original-sprite live replay reproduced the normal result. This is an explicitly selected development example, not a final-checkpoint selection or an average performance claim. It demonstrates message-dependent movement and clean delay on this case; broad reliability remains to be evaluated.

### Matched simple references

An additional fixed-opponent reference protocol uses the communication experiment's 200-case suite and 60s horizon. Its solo, random and pursuit policies each completed200 rounds. Mean penalized team scores were4.941s,6.706s and5.749s respectively. These simple-policy references involve no training or opponent selection. Artifacts/NeuralReferences records the protocol and source archive; only random/pursuit have matching enabled-ghost configurations for paired team-score comparisons. Solo is a descriptive navigation reference.

## Running and portability

Use Python3.11 with separate local virtual environments. Requirements pin PyTorch2.5.1 on Windows/Apple Silicon and2.2.2 on Intel macOS because official macOS x86 binaries stopped after2.2.x: https://discuss.pytorch.org/t/why-no-macosx-x86-64-build-after-torch-2-2-2-cp39-none-macosx-10-9-x86-64-whl/204546. Tensor construction uses lists to avoid depending on the older NumPy bridge. All neural work runs on CPU; GPU/MPS is not required. Windows verified; both Mac variants remain runtime-unverified.

Activated environment, Windows or macOS:

```sh
python -m pip install -r requirements.txt
python -m Tools.RunCapturePenaltyExperiment
python -m Tools.TrainPacmanDQN
python -m Tools.QualifyPlanningPacman
python -m Tools.TrainCommunicatingGhosts
```

Windows CPU PyTorch installation can first use `.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu`; remaining requirements use the ordinary index. On macOS use `python -m pip install -r requirements.txt` in the activated local environment.

After qualified checkpoints exist:

```sh
python -m Tools.ReplayCommunicatingGhosts --ghosts Artifacts/CommunicatingGhosts/Seed12000/Communication/FinalGhosts.pt --wait
```

The UI shows original sprites, exitA/B labels and the four messages. Space starts each round and advances after results; the next round changes the seed and alternates mazes. Five rounds by default. This is frozen playback, not training.

67 tests passed on Windows, including masks, frozen checkpoints, message immutability/timing, silence, dense-return identity, GAE, agreement between rollout and PPO joint log probabilities, and a real PPO update. The v2 spawned-process communication smoke protocol and headless sprite playback completed. The movement actor has 46 candidate-action features, including relative-motion contact forecasts. The demonstration planner also checks projected corridor contact. These small checks establish working infrastructure; they do not establish learned blocking. The planning-assisted opponent qualified; full communicating/control training and evaluation are running at Artifacts/CommunicatingGhosts. Its 67-file source archive and runtime versions were saved before results were inspected.

## Completed frozen evaluation

All four prescribed models completed 1,000 RL episodes each (4,000 total), plus demonstration warm starts. The unchanged final checkpoints completed 2,000 held-out evaluation rounds. Evaluation resumed with eight workers; source and checkpoint hashes were verified. An additional 600 matched solo/random/pursuit reference rounds completed.

| Variant | Delay score (s) | Successful escape time (s) | Captures/round | Last-life kills / 200 | Timeouts / 200 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0-legacy | 7.045 | 7.623 | 0.270 | 1 | 0 |
| 0-teacher | 13.834 | 14.334 | 0.250 | 0 | 0 |
| 12000-muted | 9.153 | 11.097 | 0.750 | 8 | 0 |
| 12000-noCommunication | 10.730 | 11.838 | 0.495 | 2 | 0 |
| 12000-normal | 11.797 | 14.435 | 0.850 | 13 | 0 |
| 12000-shuffled | 10.728 | 12.840 | 0.735 | 10 | 0 |
| 12001-muted | 7.055 | 14.270 | 1.895 | 48 | 0 |
| 12001-noCommunication | 9.656 | 10.186 | 0.265 | 0 | 0 |
| 12001-normal | 17.283 | 19.438 | 1.050 | 11 | 5 |
| 12001-shuffled | 13.593 | 14.571 | 0.530 | 2 | 1 |

Score subtracts two seconds per capture and forfeits elapsed delay on last-life kills. Successful escape time excludes failures; it must not be interpreted alone.

Communication versus separately trained silent controls gained 1.067 s for seed 12000 (episode bootstrap 95% interval -0.244 to 2.351 s) and 7.627 s for seed 12001 (5.672 to 9.531 s). These intervals describe episodes within each model, not uncertainty over training seeds. Two training seeds are insufficient for a broad robustness claim.

The communicating teams exhausted all five lives in 24/400 rounds, versus 2/400 for separately trained silent teams. Their 0.850 and 1.050 captures per round also exceed the rule teacher at 0.250. Seed 12000 scores below the rule teacher; seed 12001 scores above it. Keep the teacher as a strong reference. Communication is functional and promising, but reliable life-preserving delay is not established.

Final selected illustration: first prespecified model, maze 1, environment seed 120027, ghost seed 1120039, exits columns 9 and 21. Normal 20.267 s; muted 6.133 s; separately trained silent 11.233 s; solo 4.500 s. All four are capture-free escapes. The illustration maximizes the minimum clean time gain over both controls among eligible held-out cases and therefore is not average-performance evidence. Muting changed the preferred ghost action at 4/92 variable-action decisions in a same-observation diagnostic. Tunnel interception is still unproven.

Artifacts: CommunicatingGhosts/Report.json, ReferenceComparisons.json, Summary.csv; VisualTests/LearnedCommunicationBlocking/Summary.json and AnalysisSource.zip; VisualTests/FinalCommunicationReplay original-sprite screenshots and trace.

The baseline is the qualified planning-assisted Double DQN Pac-Man, fixed rules and seeded two-exit environment, with random, pursuit, rule-coordinated and learned silent ghost comparisons. Pac-Man is a hybrid, not a purely learned or proven optimal policy. Next research milestone: reduce last-life kills while retaining clean delay, then replicate over more training seeds and unseen layouts. Windows verified; macOS runtime remains unverified.
