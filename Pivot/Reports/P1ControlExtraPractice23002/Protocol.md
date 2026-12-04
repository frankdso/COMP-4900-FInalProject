# Equal-budget comparison after extra practice

Give P1-Control 100,000 additional frames against the coordinated rule-based team. Warm-start from its original 100,000-frame checkpoint, with the same fresh optimizer, target copy, replay reset, exploration schedule, learning rate and seed 23002 used for P1's extra block. Save the full trainer state and policy at each quarter of the budget. The original study pair started from identical P0 weights.

Compare the fixed 200,000-frame endpoints. Reserve 28 fresh cases using seed 645000000 with four cases for each of seven maze and exit layouts. Match all three Pac-Man policies and both ghost opponents on those cases. Score escape rate, paired time among common successful cases, and the original failure-inclusive objective. The cases are disjoint from the preceding development and extra-practice evaluations. The familiar layouts and single pair of training seeds limit generalization.

```powershell
python -m Pivot.RunP1ExtraPractice --control --output Pivot/Runs/P1ControlExtraPractice23002
```

For the fresh comparison, run the same module with `--stage matched` for each `--label` of `p0`, `p1` and `control`, and each `--opponent` of `frozenLearned` and `coordinated`. Then run `--stage compare-matched` for the paired summary. Reuse the recorded G1 and Pac-Man hashes.
