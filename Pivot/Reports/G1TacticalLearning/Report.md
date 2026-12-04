# Did shared tactical learning improve the four-role team?

P0 escaped every development game against both trained teams. Keep the previous G1 as the reference opponent for the completed P1 experiment. These tactical teams used scripted roles and learned junction choices. The roles themselves were supplied by the experimenter.

| Frozen opponent on the same 28 cases | P0 escapes | Eliminations | Alive timeouts | Games over two captures | Mean successful escape time |
|---|---:|---:|---:|---:|---:|
| Two-guard script | 19 | 9 | 0 | 21 | 17.43 s |
| Initial tactical team | 28 | 0 | 0 | 3 | 13.01 s |
| Tactical seed 48101, pass 8 | 28 | 0 | 0 | 3 | 9.22 s |
| Tactical seed 48102, pass 8 | 28 | 0 | 0 | 3 | 14.28 s |

Both seeds completed 56 training episodes. Each experienced 47 escapes and nine stops at the third capture. Seed 48101 used 14,758 frames, 307 updates and 44.61 seconds. Seed 48102 used 18,695 frames, 465 updates and 56.86 seconds. All 28 evaluation games continued to natural termination. They cover seven familiar layouts. Escape times moved in opposite directions across seeds and the escape and violation counts matched the untrained controller. Neither seed met the qualification criteria. [Pilot protocol](Protocol.md)

![Mean training return and P0 escapes for each pass over the seven layouts](TrainingCurve.png)

Each pass produced five or six escapes. All remaining training episodes stopped at the third capture. The changes in mean training return include time earned before escape and the fixed charge for exceeding the capture budget.

## What to test before tuning again

Freeze P0 and replay the same junction with alternative legal decisions. First test whether P0 could avoid a contact and still escape sooner overall. P0's task score charges time and terminal failure, so a spare-life loss can be worth taking. At a second set of junctions, compare the current scripted formation to one guard and three pursuers. Log whether P0 had another reachable exit, took a longer path and stayed on the same life. Separate delays created by respawning. One designated guard can still leave pursuers blocking the other approach.

If same-life detours are reproducible, test one reward change with the formation, opponent, starting weights and budget held fixed. One candidate pays for seconds on the longest uninterrupted life in the round. A capture starts a new streak and the team only earns additional time after exceeding its previous best. A third capture still fails the budget. Prior replay analysis found long streaks driven partly by P0 reversing repeatedly, so compare to controls and audit routes before attributing the score to defense. [Earlier streak analysis](../G1StreakRescore/Report.md)

Record learning curves against training frames with separate panels for escapes, compliant alive timeouts and capture-budget violations. The first milestone requires P0 to escape in at most 14 of 28 development cases. The one-guard formation and reward comparison above are proposals. This pilot supplies no held-out evidence about them.
