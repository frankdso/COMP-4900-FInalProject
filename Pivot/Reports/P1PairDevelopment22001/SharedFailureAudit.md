# Shared Pac-Man regression on the development suite

Cases 1, 9, 17, and 25 use the same maze and exit columns (maze index 1, columns 6 and 18). The handwritten opponent is deterministic on this layout. Each policy produced the same outcome, frame count, captures, and movement summary across the four reset seeds. One representative replay per policy reproduced the logged results exactly.

| Policy | Result | Time | What the replay shows |
|---|---|---:|---|
| P0 | Escaped | 9.40 s | Lost one life at 2.70 s, then found an exit. |
| P1 | Lost all lives | 17.67 s | First differed from P0 at 0.53 s by moving down where P0 moved up. Returned to the same capture point every 3.53 s after respawning. |
| P1-Control | Lost all lives | 109.63 s | First differed at 0.13 s by moving right where P0 moved left. Recorded 404 direction reversals and captures spread across the round. |

The four lost case slots expose one layout weakness with two distinct trajectories. The replay establishes where the policies differ and what happened next. It leaves open whether the same choices generalize to other layouts or training seeds.

[Case IDs, capture positions, and checkpoint hashes](SharedFailureAudit.json). Full frame traces are saved locally under `Pivot/Runs/P1SharedFailureAudit22001/`.
