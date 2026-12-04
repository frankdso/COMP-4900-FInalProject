# Independent validation ghost teams

Train G in this package with no weights, demonstration actions or rollouts from earlier ghost teams or Pac-Man checkpoints. The trainer uses three newly implemented practice Pac-Man controllers. They take direct routes, avoid nearby threats, or switch exits. The ghost controller assigns legal interception routes using learned pursuit and spacing parameters. Each run starts with an independent randomly sampled population. Select parameters by full eliminations on the practice games, then capture count and time. This fits parameters for an explicit joint route model. All rounds use the existing five-life, two-exit environment with standard release timing.

Two seeds each get three generations of seven candidate evaluations on 14 practice games. Freeze the final winner from each seed before calibration. Calibration has 28 cases over seven layouts and three separate route-planning Pac-Men. Benchmark G1 on the same calibration cases after the two G checkpoints are frozen. G1 supplies reference scores only. Qualification requires at least 24 wins and a win count at least as high as G1's if G1 exceeds 24. Report outcomes by style and include both G seeds, including failures.

The final evaluation has 28 separately seeded matched cases. It stays unopened until the user explicitly approves the calibrated G teams. The approval must pin the plan, frozen checkpoints and calibration decision by hash. The evaluator also verifies both teams qualified before it loads either earlier Pac-Man training artifacts or the three networks.

```powershell
python -m Pivot.ValidationG.Train --output Pivot/Runs/ValidationG/First
python -m Pivot.ValidationG.Calibrate --run Pivot/Runs/ValidationG/First
```

## Stronger independent challengers

Keep seed 31002 frozen. Start seeds 31003 and 31004 with independently sampled movement parameters. Add two training-only Pac-Man styles that reverse away from a threat or change routes based on traffic ahead. Each challenger sees 21 practice games per candidate, uses eight candidates per generation, and trains for four generations within a 650-second cap. Keep the two best candidates each generation, mutate them and introduce one fresh candidate. Use only practice-game outcomes to select the final checkpoints.

Score both challengers, G1 and frozen seed 31002 on a new matched 28-case calibration set. Rotate the assignment of calibration styles to cases. Keep the 24-win threshold and compare per-style performance with seed 31002. The three learned Pac-Man checkpoints remain outside all these stages. Preserve the first calibration report and keep the final validation gated on explicit user approval.

```powershell
python -m Pivot.ValidationG.TrainStronger --output Pivot/Runs/ValidationG/Stronger
python -m Pivot.ValidationG.Calibrate --run Pivot/Runs/ValidationG/Stronger
```

## Approved validation panel

The user approved seeds 31003 and 31004 as the primary independent test and the original qualified seed 31002 as the secondary matchup. All nine policy and ghost matchups use the same locked 28 cases from the Stronger plan. Freeze the P0 checkpoint and both 200,000-frame Pac-Man endpoints. Pin calibration and checkpoint hashes in the approval record before running validation.

Report the failure-inclusive Pac-Man score and the paired P1 versus P1-Control comparison for each G separately. Include escapes, paired times on common successful cases and each adapted model's comparison with P0. The secondary result adds evidence at a different calibration difficulty. Its inclusion was decided before opening any Pac-Man validation games.

```powershell
python -m Pivot.ValidationG.EvaluatePanel --run Pivot/Runs/ValidationG/Stronger --original Pivot/Runs/ValidationG/First --approval Pivot/Runs/ValidationG/ApprovedPanel.json --output Pivot/Runs/ValidationG/ApprovedPanel
```
