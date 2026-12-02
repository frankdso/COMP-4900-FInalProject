# Working on the Pac-Man experiments

Start with [the handoff](../pickuphere.MD). The December 2 snapshot includes the saved models, run plans, case results and tactical pilot histories under `Pivot/Runs`. New run outputs are still ignored by default. Use a fresh output directory for each run.

Our question is whether practice against learned ghosts helps Pac-Man more than the same amount of practice against ghosts that follow fixed rules. The ghosts are trying to keep Pac-Man in the maze while keeping him alive.

| Name | What it means |
|---|---|
| P0 | The saved Pac-Man that stays fixed while we train G1 |
| G1 | The ghost team trained against P0, without examples or messages |
| P1 | The copy of P0 that practices against frozen G1 |
| P1-Control | The copy of P0 that practices against the rule-based team |

P1 and P1-Control start from the same saved weights. They get the same number of frames and updates, then we test them on the same cases. Before starting another run, agree on the checkpoints, budget and output folder. Use a new folder each time so a teammate can still find the earlier run.

We originally studied whether messages helped ghosts coordinate. The [research specification](../Docs/Version2Research.md) explains why we changed the question and records the controls for the current study.
