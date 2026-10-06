# Exit-navigation task

This document describes the legacy `Game/run.py` single-exit demo. The current headless two-exit spike and its intentional differences are specified in [EnvironmentSpecification.md](EnvironmentSpecification.md).

The research task is to reach an exit quickly as Pac-Man, while a future MARL ghost team attempts to delay completion. This intentionally replaces the classic pellet-clearing objective. No training or rewards are implemented in this change.

The [Pac-Man Dossier](https://pacman.holenet.info/#Home_Sweet_Home) describes classic pellet-dependent ghost-house release. Since this task removes pellets, release deliberately uses active simulation time instead.

## Maze and exit

- Both active maze files contain no ordinary or power pellets. Former pellet symbols become empty corridor symbols; existing corridors are preserved, with an added passage through the top wall.
- `E` marks a walkable exit node. Maze 1 uses column 12, row 3; maze 2 uses column 9, row 3. Coordinates are zero-based. Each exit connects downward to an entry junction with two approach routes and is reachable from Pac-Man's start without entering the ghost house.
- Exit coordinates are configured per maze in `Game/mazedata.py`. The outer wall has a visible gap aligned with the exit node. Pac-Man completes the round when his center enters the exit tile's half-open bounds, after moving upward from the entry junction. There is no colored marker.
- Ghost contact in the same simulation step takes precedence over exit completion.
- Completion immediately starts the next maze in the existing alternating maze sequence, preserving remaining lives. New-round time resets to zero, and the player does not need to press Space again.

## Collisions, timing, and release

- Normal collisions cost one life. Life-loss respawns preserve the round and elapsed time. Final-life loss retains the imported game-over/restart flow with five lives and round 1.
- Active time advances by fixed 1/30-second steps during ordinary play, independently of rendering speed. Pauses and death animations do not contribute. The controller accepts explicit time steps for deterministic tests.
- Blinky and Pinky retain their existing initial release behavior. Inky's house movement unlocks at 3 active seconds and Clyde's at 6, configured in `Game/constants.py`. These are research defaults, not arcade timings.
- Life-loss resets restart the house-release delays and restrictions, while preserving total round time.
- Power-up and fruit triggers, collectible rendering, scoring, and pellet-based completion are disabled. Legacy modules remain unused; power pellets may be reintroduced in a later experiment.
- Full RL episode outcomes, reward definitions, and time limits remain future work.

## Verification

`Tests/TestExitRound.py` checks both exits' reachability and approach routes, completion through actual movement, immediate round progression, timed release, paused time, collision priority, life-loss persistence, and game-over restart. Tests use SDL's dummy driver so they do not require an interactive window.

Windows execution and rendered output were checked during implementation. macOS execution remains unverified; paths and test commands support both platforms.
