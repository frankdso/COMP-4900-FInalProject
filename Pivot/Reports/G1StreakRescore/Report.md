# Would the longest uninterrupted delay reward the behavior we want?

We compared four frozen ghost teams against the same frozen P0 on the position pilot's 28 development cases. The parent is G1 seed 18002 at episode 300. Original and Position are the two 20,000-frame continuation endpoints. Handwritten is the fixed coordinated controller. We reconstructed every capture boundary from changes in lives, then checked each replay's scenario, outcome, captures, elapsed frames and original score against the saved evaluation.

The proposed score counts the longest life segment in seconds and subtracts two seconds per capture. A final elimination forfeits the time credit and scores minus ten. The transition that ends a life belongs to that life. Both scores treat a capture-free escape identically. As a movement check we counted direction reversals and stationary frames within each segment, omitting comparisons across resets. Seven additional solo episodes provide a reference for P0's behavior on the same layouts with ghost interaction disabled. The solo runs start from reset, so they cannot identify the cause of a particular turn later in a multi-life game.

## What changed

All 112 replays reproduced their saved outcomes. None ended in an alive timeout. The solo reference escaped all seven layouts in 4.50 to 5.93 seconds with zero reversals.

| Ghost team, 28 games each | Mean original score (s) | Mean streak score (s) | Games scoring lower |
|---|---:|---:|---:|
| Episode-300 parent | 11.61 | 6.07 | 15 |
| Original-reward continuation | 7.00 | 2.20 | 12 |
| Position-shaped continuation | 10.00 | 1.52 | 16 |
| Handwritten coordinated team | 13.44 | 10.04 | 11 |

Position case 25 was third under the original scoring. Four captures stretched the game to 46.03 seconds, but its longest life was 10.40 seconds. Its score fell from 38.03 to 2.40. The handwritten team still ranked first on average despite allowing every escape.

Original case 5 ranked first under the candidate. P0's lives lasted 3.30, 3.20 and 25.33 seconds, ending in escape. The score was 21.33 after capture costs. During the longest spell P0 reversed 171 times, was stationary for 57 of 759 within-life motion samples and was within 32 pixels of any ghost on nine frames. Solo P0 escaped that layout in 4.50 seconds with zero reversals. The next two highest-scoring cases had 143 and 133 reversals during their longest spells.

An exploratory follow-up sampled the top spell once per second. On 22 of 25 samples the previously screened arrival-time estimator placed two distinct ghosts early enough to reach the two exit approaches. On all 25 it marked at least one approach reachable. These are arrival estimates, and earlier checks found false coverage calls. The local file `TopSpellCoverage.json` records those samples separately from the rescore. Neither estimated coverage nor the reversal counts establish whether a viable escape route remained at a particular turn.

Keep the streak score as a diagnostic for repeated captures. Before adopting it as the PPO reward, test whether both routes were physically contestable when P0 repeatedly reversed in the three highest-ranked spells. This suite contains no examples of the target 120-second outcome and provides no training-effect estimate.

## Route checks at P0's reversals

From the longest life in each of the three highest-scoring games, we sampled nine reversal decisions, evenly spaced by reversal index from first to last. We reconstructed the game and the frozen team's random state just before each turn. In two separate branches Pac-Man declined the reversal, finished its chosen corridor, then took legal moves toward one specified exit using graph distance. The ghost policy reacted on every frame. We stopped at first contact, escape or eight seconds. We reproduced the original round, reversal count, factual prefix and the first ghost moves at each fork.

| Game | Reversals sampled / recorded | At least one direct escape | Both direct routes ended in capture | Direct escape before the factual life ended |
|---|---:|---:|---:|---:|
| Original 5 | 9 / 171 | 3 | 6 | 2 |
| Parent 1 | 9 / 143 | 6 | 3 | 5 |
| Parent 13 | 9 / 133 | 5 | 4 | 5 |
| Total | 27 / 447 | 14 | 13 | 12 |

Of 54 attempted routes, 15 reached the intended exit without contact and 39 ended in capture. Both exits succeeded at one sampled moment. In Original case 5 at frame 217, P0 actually took another 738 frames (24.60 s) to escape. Declining the turn and heading for the left exit took 163 frames (5.43 s) without losing a life. The right-exit branch ended in capture.

For each of the 15 successful routes, a separate legal-movement search found a move sequence by one ghost that could have intercepted Pac-Man along that fixed route. We replayed every witness in the actual environment, with the other three ghosts following their recorded branch actions, and verified contact at the predicted frame. These hindsight witnesses establish physical opportunities. P0 could react differently to the changed ghost, and a capture alone earns no claim of sustained defense. The 13 double captures describe the two direct routes tested; detours, waiting, other random draws and other Pac-Man policies may yield different outcomes. The sample consists of related decisions in three deliberately high-scoring games on maze 1.

A long streak can accompany both a genuine threat and a missed exit. Keep it as a diagnostic. A useful next test would change a ghost's junction move in one missed opportunity, then return control to P0 and measure whether the move buys time before any capture.

The branch actions and validated contact witnesses are in `Pivot/Runs/G1PositionPair18002/ReversalAudit`. Reproduce with a new directory using `python -m Pivot.AuditG1Reversals --pair Pivot/Runs/G1PositionPair18002 --output Pivot/Runs/G1ReversalRecheck`. The full test suite passed 103 tests. No reward or policy weights were changed.

## Reproduction

```powershell
python -m Pivot.RescoreG1Streaks --pair Pivot/Runs/G1PositionPair18002 --output Pivot/Runs/G1StreakAuditRecheck
```

Use a new directory. Original case-level evidence is local under `Pivot/Runs/G1PositionPair18002/StreakAudit`. [Training conditions and checkpoints](../G1PositionPair18002/Report.md)
