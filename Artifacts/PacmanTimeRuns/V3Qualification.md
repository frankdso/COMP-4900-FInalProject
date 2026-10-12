# Frozen time-objective Pac-Man results

All prescribed final checkpoints are included. No best-seed selection.

| Training seed | Escape rate maintained on every opponent | Paired successful time change (s) | Empirical improvement |
| --- | --- | --- | --- |
| 21000 | False | -0.006 | False |
| 21001 | False | 0.917 | False |
| 21002 | False | 0.579 | False |

Negative time change means faster on cases where both escaped. Failures remain in the escape-rate gate.
Primary comparator: preserved junction Double DQN; full comparisons include heuristic and planning-assisted baselines.
Known layouts and three training seeds limit generalization claims. Windows execution has not been verified.
