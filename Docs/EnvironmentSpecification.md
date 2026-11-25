# Two-exit environment spike

## Purpose and boundaries

`Source/Environment/PacmanEnvironment.py` owns one finite episode of the exit-navigation task. `Game/` supplies the existing maze graph and assets; its original keyboard controller remains a separate legacy demo with one fixed exit. The new spike has two randomized exits. Policies receive immutable observations; they cannot modify live actors. The optional `Source/Presentation/GameRenderer.py` displays snapshots and does not change state. `Tools/RunEnvironmentSpike.py` coordinates baseline runs and writes JSON results.

The original shared linear REINFORCE spike is documented in [GhostLearningSpike.md](GhostLearningSpike.md). Neural Pac-Man and centralized-critic ghost PPO were added later; current research scope is [Version2Research.md](Version2Research.md). Gymnasium/PettingZoo adapters are not part of the verified implementation.

## API

```python
environment = PacmanEnvironment(EnvironmentConfig())
observations, info = environment.reset(seed=42)
observations, rewards, terminated, truncated, info = environment.step(
    pacmanAction, [blinkyAction, pinkyAction, inkyAction, clydeAction]
)
state = environment.getGlobalState()
actions = environment.getValidActions("blinky")
environment.close()
```

Reset is required before stepping. Escape and final-life loss terminate an episode; the step limit truncates it. `info.outcome` is `escaped`, `lives_exhausted`, `timeout`, or `None`. No automatic reset occurs after an episode finishes. Invalid or illegal actions raise before state advances. `close()` invalidates the episode but does not affect another environment or an independently owned renderer.

Actions use the imported encoding: UP=1, DOWN=-1, LEFT=2, RIGHT=-2, STAY=0. Callers must supply `Action` enum values. Mask order is **UP, DOWN, LEFT, RIGHT, STAY**, not numeric indexing. Exactly four ghost actions are supplied every step, even in the ghost-disabled navigation test configuration.

## Exits and reproducibility

Two top-wall openings are sampled from eligible corridor nodes, separated by at least eight columns. Both exits are visible to every agent and remain fixed during the episode, including life-loss respawns. Either exit completes the episode. Episode-local `random.Random` controls placement; resetting with the same integer seed reproduces placement. Random baseline policies have separate seeds. Resetting without a seed continues the local generator rather than reseeding it.

Maze selection is explicit: index 0 or 1. Asset paths resolve against the source file location, so the environment and runner work from the repository root without changing the working directory.

## Movement and collisions

The [Pac-Man Dossier](https://pacman.holenet.info/#Reversal_Of_Fortune) is the behavioral reference for prohibited voluntary ghost reversals and mode-triggered reversals. This spike reuses the imported ghost-house and restricted-node access rules. Ghosts choose directions at graph nodes; between nodes only their current direction is legal. They cannot voluntarily stop or reverse, except that a dead end permits reversing. STAY is legal for a trapped ghost with no available edge. Pac-Man can reverse between nodes; STAY between nodes holds the current movement rather than braking. At a node STAY stops Pac-Man.

The environment advances fixed 1/30-second steps. Movement snaps to an arrived node and discards unused distance in that step, matching the imported node-based movement simplification. Actions for the next edge are sampled on the following step. Portal arrivals teleport across the paired endpoints. Collision detection checks relative swept movement, including crossing paths; portal teleports are checked at endpoints rather than through the maze interior. Contact radius sums to 10 pixels.

A capture removes one life. With lives remaining, actors immediately respawn, preserving exits, episode time, and step count. Release and mode timers restart. There are no animation delays in training. Contact takes precedence over escape. Final-life loss ends the episode.

The first-level Dossier scatter/chase durations are 7,20,7,20,5,20,5 seconds, then indefinite chase. The environment signals reversals on mode changes and executes them at the next graph node. MARL policies choose directions in either mode; classic corner targeting is not forced. Inky's house access unlocks immediately and Clyde's after one active second by default, configurable as `inkyReleaseSeconds` and `clydeReleaseSeconds`. These shorter delays ensure four-agent participation in short navigation episodes and deliberately differ from the legacy demo's 3/6-second defaults.

This is **not an arcade-accurate simulator**: speeds are uniform (100 pixels/second), there is no tunnel slowdown, arcade cornering, frightened mode, pellet-dependent release, or one-tile-ahead decision timing. Ghosts turn at imported graph nodes rather than every arcade tile. The mode timing and reversal mechanism are implemented, but full Dossier compliance remains an audit task before research claims.

## Observations

Raw observations are frozen dataclasses, not tensors. Separate neural encoders now exist in PacmanTimeFeatures.py and Source/Communication/GhostFeatures.py; their versioned shapes must match checkpoints. All agents receive the same permitted full state, with an individual ID and a length-five Boolean action mask.

- Actor order: Pac-Man, Blinky, Pinky, Inky, Clyde.
- Actor fields: ID, position, origin node, target node, direction, legal actions, decision-ready flag, pending system reversal.
- Position coordinates are `(x, y)` in pixels, floating point, with x increasing right and y down. They are unnormalized. Tile sizes are 16 pixels. Node centers use the imported coordinate convention.
- Global fields: both exit positions, lives, step count, elapsed episode seconds, current ghost mode, elapsed life/mode seconds, mode index, step limit, ghost-enabled flag, termination/truncation flags, outcome.
- Immutable directed maze connections declare origin, destination, direction, and permitted agent IDs. Direction 3 identifies a portal; it is topology metadata, not a selectable action.

House-access changes appear in the returned topology. Policies can plan using their observations rather than reading private environment state. `getGlobalState()` and `getMazeData()` return snapshots, not mutable internals.

## Historical reward-design spike and baseline

This section records the original life-priority RewardManager dictionary, not the Version2 Pac-Man time objective. The time trainer uses PacmanTimeRewards.py; ghost PPO uses GhostLearningRewards.py with the configured capture cost. These learning-time rewards are separate from the dictionary returned by environment.step.

Legacy rewards are terminal-only. Intermediate steps, including ordinary captures, give zero to both sides. Let `L` be initial lives, `C` captures, and `f = stepCount / maxEpisodeSteps`.

- Pac-Man escape: `2 * (L - C) - f`. Timeout or final-life loss: zero.
- All four ghosts share `f` on escape or timeout; final-life loss gives zero.

Every successful escape scores at least 1, so it beats failure. Saving one life improves the score by 2 while the entire time range is at most 1. With equal lives, faster escape wins. Ordinary ghost captures carry no direct bonus or penalty; they can contribute to delay but exhausting all lives forfeits the team's delay credit. Timeout is maximum bounded obstruction and is reported separately from escape duration. This permits blockade strategies; their prevalence and suitability still need behavioral evaluation.

These are explicit experimental defaults, not empirically validated training settings. The ordering holds for individual completed episodes and **undiscounted returns (gamma=1)**. A finite scalar expected return does not strictly enforce lexicographic success probability across stochastic policies. Evaluate escape rate first, then deaths among escapes, then successful exit time. Sparse terminal rewards may make learning difficult; any later shaping must preserve and re-test the objective. Final-life failure and Pac-Man timeout are deliberately tied at zero, avoiding a reward advantage from ending failure early.

`python -m Tools.RunRewardSpike` writes constructed reward comparisons plus real ghost-disabled waiting episodes to `Artifacts/RewardSpike.json`. Constructed sacrifice comparisons verify scoring, not whether a policy discovers a physical respawn shortcut. Repeated capture, exit camping, actual sacrifice routes, shortest-time navigation references, stronger opponents, and acceptance thresholds remain open benchmarks.

`HeuristicPacmanPolicy` plans toward either exit using graph distance plus a whole-corridor nearby-ghost penalty. `RandomGhostPolicy` samples seeded legal moves. These are smoke baselines, not a strong opponent or coordinated ghost strategy. `RunEnvironmentSpike` records per-agent returns alongside outcome, duration, captures, seed, and exits. No training occurs.

## Verification and platform support

Run `python -m unittest discover -s Tests -p 'Test*.py'` inside an activated virtual environment. Tests cover fresh-process headless execution, immutable observations, deterministic trajectories, both exits on both mazes, invalid actions, wall/edge constraints, reversal masks, portals, swept contact, life resets, terminal guards, and time limits. Legacy game scenarios remain covered separately.

The environment requires no window, event loop, wall-clock delays, or Pygame initialization. Pygame is still a dependency of the imported graph module. The renderer initializes Pygame only when requested. Windows was tested; macOS remains unverified.

## Pac-Man corridor avoidance revision

The `corridor-risk-v2` revision checks each ghost's distance to the entire candidate graph-edge segment (clamped to its endpoints), rather than only the destination. Each ghost within 48 pixels contributes the unchanged `dangerCost=48`. Portal edges use destination proximity because teleportation must not create a dangerous segment across the maze interior. Planning uses only the immutable observations. Ghost-disabled navigation and zero danger cost retain shortest graph-distance behavior.

This fixes a visible head-on capture on maze 2: the former policy entered a corridor containing Clyde because Clyde was far from its destination node. In that revision replanning occurred only at graph nodes. The current `reactive-risk-v3` adds short-range mid-corridor reversal checks; its frozen opponent and forecast limits are specified in [GhostLearningSpike.md](GhostLearningSpike.md). This is an improved heuristic, not a trained or optimal opponent. Movement, rewards, ghost policies, and exit placements are unchanged.
