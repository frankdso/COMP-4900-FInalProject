# Checking a positioning reward before training G1

We froze the two-second-cost ghost team at episode 316 and replayed P0. The candidate scores which team positions give two different ghosts enough time to reach the two exit approaches. Both exit estimates use only the current observation. The replay auditor separately checks whether any ghost could physically have intercepted the route P0 actually took. [Scoring rule and screening criteria](Protocol.md)

| Two seconds before P0 escaped | Actual opportunity | Actually open |
|---|---:|---:|
| Predicted possible interception | 4 | 3 |
| Predicted open | 2 | 13 |

On the original 28 development rounds, all outcomes, frame counts and captures reproduced. Of the 22 escapes, the score flagged 13 of 16 open routes and detected 4 of 6 interception opportunities. Balanced accuracy was 74%. The labels describe feasible contact on the recorded route, including contact before the exit approach. They do not measure whether G1 could hold both exits. The six eliminations belong in the full evaluation but do not have an escape route to label.

At a fixed two seconds from reset, both exits individually looked reachable in time for a ghost in 14 of 22 eventual escapes and 5 of 6 eliminations. This illustrates why the score cannot certify that the defense is working. A ghost has to keep moving and P0 can change course.

Changing a single legal ghost turn at the first available choice after two seconds changed the team score in 20 of 28 games and 20 of 30 individual decisions. Every tested decision had at least two comparable, nonterminal alternatives. This establishes sensitivity to some ghost actions. It does not establish that increasing the score improves delay or reduces elimination.

## Second development check and decision

The unchanged rule detected all 3 legal opportunities and flagged 4 of 6 open routes across 9 escapes in the 14 separately seeded games. The other 5 games ended in elimination. Balanced accuracy was 83%. This meets the small screening gate, with two false coverage calls and only three positive labels. These are development replays on the same seven layouts, P0 and ghost checkpoint. The first replication command stopped after a JSON key-type error. The retry used the original seed list, checkpoint and scoring rule. Local evidence is in `PositionReplication316Retry`; the partial first attempt is in `PositionReplication316`.

### Proposed paired pilot

Keep the historical G1 and its results. Branch two new runs from the same resumable seed-18002 episode-300 training state. Freeze P0, the two-second capture penalty, PPO settings, silent channel and zero demonstrations. Precompute the same disjoint training reset schedule for both arms so changes in trajectory length cannot alter maze assignments. Use a proposed budget of 20,000 training frames and ten minutes per arm, with an equal frame cap, counts of full PPO batches, frames actually used by the optimizer, update counts and a separate evaluation budget of five minutes per arm. Treat a wall-limited or materially update-mismatched pair as feasibility evidence. Confirm source compatibility and measure scoring cost on a short rollout before authorizing that budget.

At reset, twenty repeated calls per maze on this machine took a median 2.58 ms and 2.94 ms per score. At that rate one additional score per frame would cost about 52 to 59 seconds per 20,000 frames. These are reset-state timings; representative rollout cost still needs a smoke check.

The proposed single change is a shared training increment of `0.5 seconds * (gamma * nextPotential - currentPotential)`. The coefficient is an initial design choice. Use the bounded team score defined above, zero potential at escape, timeout and elimination, and carry the transition through nonfinal respawns. Verify that the increments telescope for complete trajectories at the current gamma of one, and measure the size of respawn jumps separately. Record the exact potential implementation and its cost if a faster version is needed for frame-level training.

Judge both arms at their fixed endpoint on the same development rounds using the original penalized delay, escapes, eliminations and alive timeouts. The first milestone is at most 14 escapes and at most one elimination in 28 games. Any benefit belongs to an explicitly designed positioning incentive; independently discovered exit defense requires different evidence. The update to the live reward, the paired training run and evaluation on final test cases have not been performed.

## Reproduction

Run from the repository root with the local frozen checkpoints and the original escape audit present. Choose new output directories on each run.

```powershell
python -m Pivot.AuditG1PositionSignal --run Pivot/Runs/G1CapturePenalty18002 --output Pivot/Runs/PositionSignalRecheck
python -m Pivot.AuditG1PositionSignal --run Pivot/Runs/G1CapturePenalty18002 --output Pivot/Runs/PositionChoicesRecheck --choices-only
python -m Pivot.AuditG1PositionSignal --run Pivot/Runs/G1CapturePenalty18002 --output Pivot/Runs/PositionReplicationRecheck --replicate
```

The original local outputs are under `Pivot/Runs/G1CapturePenalty18002`. Directories `PositionSignal316` and `PositionChoices316` contain the original predictions and the one-move alternatives. [Frozen checkpoint hashes and source of the original interception labels](../G1Coverage316/Report.md)
