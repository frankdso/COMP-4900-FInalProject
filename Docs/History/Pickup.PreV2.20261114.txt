# Pick up here

Saved on 2026-11-11. These are proposed next steps for the next session.

## Current position

The published build is v0.2.0. The navigation experiment is the v0.2.1
candidate. The matched benchmark used the same 5,000 cases per version.
Average exit times include successful escapes.

| Version | Average exit time | Escape rate |
| --- | --- | --- |
| v0.1.0 | 8.32 s | 89.48% |
| v0.2.0 | 12.38 s | 93.00% |
| v0.2.1 candidate | 13.03 s | 88.16% |

The candidate matched efficient solo navigation, but its performance against
ghosts regressed. The last experiment also changed several training settings
and the training budget. v0.2.0 received 500 episodes of the full opponent
mixture. The candidate received 240 mixed episodes plus 60 solo episodes.
The effect of the navigation changes has yet to be isolated.

## Four ideas for the next experiment

1. **Start from all three saved v0.2.0 models.** Each run begins with its
   existing experience against ghosts.
2. **Compare two treatments with equal training budgets.** One continues
   ordinary training. The other adds a weaker reminder of efficient solo
   routes. Keep the opponent mixture and other training settings matched.
3. **Check progress against every ghost team.** Track captures, timeouts,
   escape rate and exit time, alongside solo navigation.
4. **Accept a candidate only when it preserves escape performance and improves
   matched exit time.** Use development cases during experimentation, then a
   fresh test suite for the final comparison. Suite seed 92000000 is reserved
   for later qualification. Previously evaluated suites include 90000000 and
   91000000.

## Additional topics to explore

- Explore a new base for Pac-Man.
- Explore navigation software for Pac-Man.
- Explore speed prioritization, particularly reducing total time to a
  successful maze exit while preserving escape performance.

## Where the results are saved

The complete matched comparison is in
`Artifacts/PacmanTimeRuns/NavigationBenchmark5000/Results.json`. The navigation
pilot results are in
`Artifacts/PacmanTimeRuns/NavigationPilot20261111/Results.json`.
`Docs/PacmanTimeLearning.md` records the protocol and results. `brain.MD`
contains the broader session context.
