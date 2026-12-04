# Four scripted roles with a shared two-capture budget

The formation held off a few imminent escapes but routinely exceeded its budget before the decisive guard turn. No game ended with Pac-Man alive at 120 seconds.

| Same 28 development games against frozen P0 | Escapes | Eliminations | Alive timeouts | Games over two captures | Mean time to escape among successes | Mean time to first contact or round end |
|---|---:|---:|---:|---:|---:|---:|
| Existing coordinated handwritten team | 28 | 0 | 0 | 0 | 14.44 s | 10.07 s |
| Frozen episode-300 G1 | 27 | 1 | 0 | 5 | 14.48 s | 6.52 s |
| New scripted formation | 19 | 9 | 0 | 21 | 17.43 s | 5.30 s |

All seven budget-compliant formation games ended in escape without contact. All other games had three to five captures. The nine eliminations account for every prevented escape. The success-only time averages describe different subsets of games. Under the historical delay score, the three means in table order were 13.44, 11.61 and 5.54 seconds. Movement, collision handling and the frozen checkpoint stayed the same. The capture budget governs the scripted policy's choices; the simulator still executes forced contacts. [Protocol](Protocol.md)

## Which captures stopped an escape?

The 28 games contained 88 contacts across seven distinct deterministic traces. We audited all 21 contacts on those distinct traces. For each, we reproduced the contact from the last legal choice of the contacting ghost, then changed that one move and let P0 and all four ghosts react normally.

- At six contacts, **every other legal turn** let P0 escape within two seconds after the recorded contact time. All six involved a guard. Five occurred after the team had already spent both captures. The emergency-distance rule was inactive at the preceding choice in all six.
- At 13 contacts, every tested alternative still produced contact. At two, P0 stayed alive without escaping through the follow-up window. This test cannot say what a different move at an earlier junction would have done.
- In case 0 the guard's third capture happened at frame 416. Either alternate turn at frame 402 let P0 escape at frame 436. This is a concrete reason to conserve captures earlier in the round.

Before spending the first or second capture, the team faced ten distinct contact events. Only one of those ten had a demonstrated imminent escape at the tested junction. The strongest next diagnostic is to move the intervention one junction earlier for the nine other early contacts and check whether P0 can remain alive in the maze without spending a capture. These observations concern the scripted prototype. They do not establish learned coordination.

## Watch or reproduce

```powershell
python -m Pivot.EvaluateFourRoles --watch-case 0
python -m Pivot.EvaluateFourRoles --output Pivot/Runs/FourRoleBudget2Recheck
```

Use a new output path for evaluation. The completed local run is in `Pivot/Runs/FourRoleBudget2` with the case manifest, source and P0 hashes, per-game records and alternative-turn outcomes. It took 56.2 seconds including the contact audit. Two representative gameplay frames were saved for case 0; the three-second frame was inspected. All 107 repository tests passed on Windows. No learning run or final-test evaluation was performed.
