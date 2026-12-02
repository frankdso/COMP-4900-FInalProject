# G1 capture-cost pilot

The five-second cost did not show the behavior we wanted at the last shared checkpoint. It produced one fewer escape and one more final-life elimination than the two-second control. No round timed out alive.

## Protocol and interruption

Both PPO arms branched from the same frozen G1 episode-300 checkpoint, optimizer and random state. They trained against the same frozen P0, with the capture penalty as the only different configuration setting. The registered target was 40 additional episodes per arm, at most 30,000 frames and 7.5 minutes per arm including evaluation. The two-second arm reached episode 340. A server restart interrupted the five-second arm after the last saved episode 318. The matched comparison uses episode 316, the last checkpoint both saved after a complete PPO batch.

| Training cost | Additional episodes evaluated | Training frames at compared checkpoint | PPO gradient updates | Frames with a movement choice | Individual ghost choices | Evaluation wall time |
|---|---:|---:|---:|---:|---:|---:|
| 2 s | 16 | 8,256 | 198 | 1,059 | 1,336 | 65.5 s |
| 5 s | 16 | 9,082 | 219 | 1,158 | 1,418 | 87.5 s |

Eight of the 16 training reset cases matched. The arms used the same initial RNG state. Different episode lengths changed the PPO batch sizes and subsequent reset draws. The saved training progress logged 23,826 frames in the two-second arm and 11,339 completed frames in the interrupted five-second arm. The latter figure excludes any in-flight frames lost at the restart.

## Matched evaluation

All checkpoint evaluations used the same 28 development cases and a two-second scoring cost.

| Checkpoint and training cost | P0 escapes | Eliminations | Alive timeouts | Captures per round | Time before first capture or round end | Score at common 2 s cost |
|---|---:|---:|---:|---:|---:|---:|
| Episode 300 parent | 27/28 | 1 | 0 | 1.18 | 6.52 s | 11.61 s |
| Episode 316, 2 s | 22/28 | 6 | 0 | 2.46 | 5.94 s | 10.92 s |
| Episode 316, 5 s | 21/28 | 7 | 0 | 3.00 | 7.10 s | 13.35 s |

The five-second arm delayed the first capture or round end by 1.16 seconds on average relative to the two-second arm, while captures and eliminations were higher. Its +2.43-second paired score difference had a descriptive 95% bootstrap interval of −5.02 to +9.28 seconds. The early result is inconclusive for the registered endpoint, and both arms are far from five escapes with at most one elimination.

The completed two-second episode-340 checkpoint is recorded for reference. It had 23 escapes, five eliminations and zero alive timeouts. There is no episode-340 comparison with the five-second arm.

The actor and critic changed in both arms, and the silent sender stayed fixed. Checkpoint identities, case journals and the evaluation summary are in the local ignored `Pivot/Runs/G1CapturePenalty18002` directory. All 99 automated tests passed.

[Two-second protocol](../../../Docs/Experiments/G1CapturePenalty2Seconds.json) · [Five-second protocol](../../../Docs/Experiments/G1CapturePenalty5Seconds.json).

