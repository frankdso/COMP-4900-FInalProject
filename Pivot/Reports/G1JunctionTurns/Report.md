# Can one ghost turn make P0 take a longer route?

P0 and all four ghosts continued reacting normally after one legal move by one ghost. Each counterfactual started with copies of the simulator, Pac-Man's current action state, ghost policy and random generators. The reference clone reproduced the original time and outcome of the life. We compared the distance P0 traveled, distinct nodes it visited, time before first contact or round end, and whether it escaped. Both branches had to escape on the same life for a clean detour, with at least one extra second, 64 extra pixels and one additional distinct node. This strict definition can miss useful delays, including a hypothetical alive timeout; it gives a specific meaning to an observed detour. [Protocol and decision criteria](Protocol.md)

## Previously identified long rounds

We tried steering one ghost toward P0's nearer exit and toward the other exit, at one, three and five seconds into the long life in each of the three prior games. Neither intervention produced a clean detour. Across nine trigger slots each, the mean time to first contact or round end fell by 9.51 s for the nearer exit and 7.23 s for the farther exit. The farther-exit rule also added three net captures as the next event. Some overlapping trigger windows selected the same decisions. These games were selected for unusually long factual delays, so they are unsuitable for estimating the average effect on ordinary starts.

We also tried every legal single-ghost alternative at the first available choice in each of those nine windows. None of the 17 distinct branches produced a clean detour. No exit rule qualified for a separate check.

## Ordinary starts with a projected junction target

On a separate balanced 28-case development panel, we steered one ghost toward the next junction on P0's projected route. P0 chose its own actions throughout. Of 28 slots, 27 triggered and none yielded a clean detour. Average time before first contact or round end changed by +0.19 s over all slots. In four cases an escape became a capture; in four a capture became an escape. Only three changed cases ended in escape in both branches.

The arbitrary legal alternative agreed with the targeted move in all 27 interventions. In 26 cases there were only two legal directions, and 19 forks were at two ghost-house nodes. A factual first-life inventory found at least one outside-house junction with three legal ghost directions in 19 of 28 games (10 on maze 0 and nine on maze 1). Those junctions also occurred in the early decision window in all 19 games. This inventory measured opportunities, without choosing a new targeting rule from outcomes.

## Three genuinely different directions

The separate 28-case panel yielded 12 eligible outside-house interventions, all on maze 0. All 12 controls took different legal turns from both the learned and the junction-directed move. The directed move produced zero clean detours, reduced mean time to first contact or round end by 1.30 s over all 28 slots and added two net captures as the next event. Against the distinct arbitrary move, the mean time difference was -0.43 s. Six directed and reference branches both escaped: all six visited identical sets of graph nodes and five had identical elapsed time and travel distance. Sixteen slots had no qualifying directed change. This test gives no evidence of a useful junction-targeting rule, and supplies no estimate for that rule on maze 1.

## What happens when a ghost actually gets close?

We selected two factual episode-300 escapes per layout and enumerated all legal single-ghost alternatives at the first two qualifying decisions on each escape life, at least one second apart. A ghost had to be within an estimated 128 graph pixels of P0. Ten of 14 games had opportunities: 16 distinct decision frames and 20 alternate turns. Nine alternatives made contact before P0 escaped. The remaining 11 ended in escape, with nine matching the original escape time exactly. None met the clean-detour definition; the largest capture-free delay was 11 frames (0.37 s). Because the reference lives were selected for ending in escape, the nine captures are evidence of possible contacts, not an estimate of capture frequency in ordinary play.

Across these checks we found turns that change who gets caught and little evidence that any single tested turn reliably redirects P0. We have not shown that single turns can never work. The next different hypothesis is cooperative: from one state, compare no change, a change by ghost A, a change by ghost B and both changes together. Record the return to normal policies, capture-free time, actual route and contact separately. That comparison could identify an effect requiring both ghosts. No reward or candidate G1 was promoted from this work.

## Two simultaneous turns

On suite seed 417527000 we replayed the frozen episode-300 team against P0 in 28 development games, four per layout. Starting at frame 30, we took the first frame with two ghosts outside the house that both had a legal movement choice. We enumerated all pairs of alternate turns at that frame. For each we compared the original moves, A alone, B alone and both together from cloned simulator and policy states. Every reference branch reproduced the factual event and time. No ghost received an assigned role or an altered reward.

All 28 games qualified, giving 40 paired alternatives. Zero pairs produced a clean detour versus the original moves, zero beat all three comparison branches, and zero intact pairs beat all three altered branches by that criterion. In eight comparisons the joint change turned an escape into contact, and in eight it turned contact into escape. Seventeen ended in contact either way. In the seven in which P0 escaped both ways, six had the exact same escape time and the seventh escaped 18 frames (0.60 s) sooner. These are alternative actions in shared states, not 40 independent games.

In 24 of 28 games, the first eligible decision fell within two seconds of the start. This checks early simultaneous turns. It leaves open whether keeping two exit approaches covered across successive junction decisions can produce a sustained detour. That longer intervention is a separate proposed feasibility check, not an established cooperative behavior. The full suite passed 105 tests. Case records, checkpoint hashes and the criteria saved before rollouts are in the local `Pivot/Runs/G1TurnPairs18002` directory.

## Reproduction

Run each command from the repository root with a new output directory. They require the frozen local checkpoints and the original streak audit. Files include every explored turn and the paired per-life evidence.

```powershell
python -m Pivot.AuditG1JunctionTurns --pair Pivot/Runs/G1PositionPair18002 --output Pivot/Runs/G1JunctionTurnsRecheck
python -m Pivot.AuditG1JunctionTurns --pair Pivot/Runs/G1PositionPair18002 --output Pivot/Runs/G1ForwardJunctionRecheck --junction-check
python -m Pivot.AuditG1JunctionTurns --pair Pivot/Runs/G1PositionPair18002 --output Pivot/Runs/G1DistinctJunctionRecheck --distinct-check
python -m Pivot.AuditG1JunctionTurns --pair Pivot/Runs/G1PositionPair18002 --output Pivot/Runs/G1NearbyTurnsRecheck --nearby-examples
python -m Pivot.AuditG1TurnPairs --output Pivot/Runs/G1TurnPairsRecheck
```

The original local output directories are `Pivot/Runs/G1JunctionTurns18002`, `Pivot/Runs/G1ForwardJunction18002`, `Pivot/Runs/G1DistinctJunction18002` and `Pivot/Runs/G1NearbyTurns18002`. No training or final-test evaluation formed part of these checks.
