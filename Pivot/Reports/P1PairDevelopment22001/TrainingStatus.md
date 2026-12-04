# P1 development training and evaluation status

Both Pac-Man policies finished training from identical P0 weights. P1 faced the frozen episode-300 ghost team from seed 18002. P1-Control faced the handwritten coordinated ghosts. The approved 30-minute combined wall budget expired during evaluation.

| Policy | Game frames | Optimizer updates | Pac-Man decisions | Completed training rounds |
|---|---:|---:|---:|---:|
| P1 | 100,000 | 8,284 | 34,492 | 148 |
| P1-Control | 100,000 | 8,284 | 34,229 | 162 |

The exact update frame numbers match. Both arms used the same reset seeds for the 149 rounds in their shared prefix. Source, input, and output checkpoint hashes were verified, along with finite saved weights. The raw training artifacts are in the local ignored directory `Pivot/Runs/P1PairDevelopment22001`.

The timed-out runner kept evaluation cases in memory. The comparison therefore still needs the 168 planned frozen games, covering P0, P1, and P1-Control against both opponents on all 28 development cases. Neither training arm needs to be repeated. The separate evaluation tool saves each full case as it finishes and can reuse saved cases in a subsequent evaluation. Its interruption/reuse test passed, and the saved-checkpoint path was verified with existing smoke data.

The proposed follow-up budget is up to 15 minutes for frozen evaluation only. After approval, run the following commands from the project root.

```powershell
python -m Pivot.EvaluateP1Pair --run Pivot/Runs/P1PairDevelopment22001 --output Pivot/Runs/P1PairDevelopment22001Evaluation --wall-seconds 900 --run-approved
python -m Pivot.ReportP1Pair --run Pivot/Runs/P1PairDevelopment22001Evaluation
```
