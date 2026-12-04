# G1 coverage at P0 escape

In 16 of the 22 recorded escapes, no ghost had a legal route to intercept Pac-Man on the path it took during the final two seconds. The other six each had one ghost that could intercept, but the opportunity was gone by the final second.

| Time before escape | Escapes with a legal interception | Escapes with an open route for that window |
|---|---:|---:|
| 0.5 s | 0/22 | 22/22 |
| 1 s | 0/22 | 22/22 |
| 2 s | 6/22 | 16/22 |

The audit replayed the 22 escapes from the frozen two-second episode-316 checkpoint and matched every recorded outcome, frame count and capture count. At each lookback, the search held P0 to its recorded route and explored each ghost's legal moves using the same movement and collision rules, including automatic reversals, release restrictions and portals. Every successful alternative was replayed in the actual environment with only that ghost's actions replaced.

The six two-second opportunities were cases 3, 4, 5, 8, 10 and 27. The results point toward earlier positioning on the approach that P0 eventually chose. They cover the recorded routes in 22 development escapes. The counterfactual search can use P0's future moves and the audit does not establish whether both exits were covered or whether the ghosts clustered.

```powershell
python -m Pivot.AnalyzeG1Coverage --run Pivot/Runs/G1CapturePenalty18002 --output Pivot/Runs/G1CapturePenalty18002/ExitCoverage316Recheck
```

P0 SHA-256 is b009114194525291a94cad0ada168688ce22fd31e9377e8bbcd9dd6929aa6548. The G1 checkpoint SHA-256 is facdd05a25aa9dfc72230fa6fd2a4edd8380848227fac83ca7331b0fe0de9d5e.

Case-by-case evidence is saved locally in Pivot/Runs/G1CapturePenalty18002/ExitCoverage316/Escapes.json. [Capture-cost pilot](../G1CapturePenalty18002/Report.md).
