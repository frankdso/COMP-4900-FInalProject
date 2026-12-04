# AGENTS.md

## Session Context

At the start of every new session, read the repository-root `brain.MD` if it exists before planning or modifying this project. It records local session context, agreed decisions, scope restrictions, completed work, and next steps. Treat it as context, not authorization to implement a pending plan; current user instructions take precedence. Update it when material decisions or work status change. This file is intentionally Git-ignored and may be absent on another checkout; do not invent missing context.

## Current research contract (Version 2.0, updated 2026-11-14)

Every future coding agent MUST read Docs/Version2Research.md before implementing research changes and pickuphere.MD for the latest verified engineering handoff.

**Research question:** Does training Pac-Man against a learned cooperative ghost team improve its escape performance compared with equal-budget training against a fixed, rule-based ghost team?

**Mandatory experiment:** G1 -> P1 versus P1-Control. Start G1 with teacher-free, communication-free shared-reward PPO and a centralized critic against a frozen, provenance-checked time-trained P0. Freeze G1; compare Pac-Man adaptation against G1 with equal-budget training against the predeclared rule-coordinated control. Identical initial Pac-Man weights/state and matched evaluation are mandatory. If only policy weights exist, label continuation as a fresh-state matched warm-start, not exact resume.

**Scope:** The original communicating-versus-silent PPD, the broader proposed P0 -> G1 -> P1 -> G2 cycle, and historical navigation optimization are distinct previous phases. Explicit learned messaging is not mandatory and must remain inactive for the core study. G2 is optional and requires separate explicit authorization. No power pellets, hardcoded ghost roles, new mazes, partial observability, recurrent policies, or endless self-play. The current bounded opponent-adaptation study is explicitly requested; the general prohibition on unrequested advanced modifications still applies outside that scope.

**Approval:** Revised scope is internally agreed, but professor approval is pending unless documentary evidence establishes otherwise. Engineering audits, targeted tests and short integration smoke checks are authorized. Expensive learning runs require a concrete protocol/resource budget and explicit human approval. A smoke test is not evidence of learned cooperation.

**Instruction hierarchy:**
1. Current explicit human instructions supersede older planning decisions.
2. AGENTS.md preserves engineering conventions, Git safety and research integrity.
3. Docs/Version2Research.md specifies the current question, controls, milestones and exclusions.
4. Actual code, experiment configurations and recorded verification establish implementation/run status.
5. Historical documents provide provenance, not authorization to resume superseded plans.

Resolve material conflicts against actual evidence and human decisions; do not pick the newest file by timestamp. Label status as Verified, Implemented but unverified, Planned, Historical, or Blocked. Preserve original experiment results/checkpoints. Record original environment, reward and training conditions; do not rewrite history as Version 2 results. Identify AI-assisted implementation and the human verification still required.

**Repository safety:** Inspect status, local/remote refs and upstream divergence before integrating. Preserve user untracked work and private local evidence. Prefer reviewed fast-forwards. Never force checkout/reset/clean/push or overwrite experiment outputs without explicit authorization. Do not merge unrelated main changes blindly. A directory name or trainer file is not proof that an experiment completed.

**Controls:** Use a frozen time-objective P0, not an unlabelled planning-assisted replacement. G1 capture cost starts at 2 seconds; the 2/5/10-second sensitivity study is separate from the main opponent-treatment comparison. Pac-Man task score is negative escape time, or negative twice the horizon on failure; nonfinal captures have no extra task cost. Measure meaningful ghost choices, simulation frames, gradient updates and runtime. Retaining frame-level PPO does not resolve the professor's credit-assignment concern.

---

## Project Overview

This repository implements a research-oriented Pac-Man environment designed for Reinforcement Learning (RL) and Multi-Agent Reinforcement Learning (MARL).

The existing Pac-Man foundation is retained; the current objective is the controlled Version 2 opponent-training study defined above. The list below records the original broad foundation roadmap, not a claim that every item is implemented or currently in scope.

The system should eventually support:

- Pac-Man
- Multiple Ghost agents
- Classic Pac-Man Ghost AI
- RL-controlled Pac-Man
- MARL-controlled Ghosts
- Maze mechanics
- Pellets
- Power pellets
- Ghost modes
- Collision handling
- Rewards
- Training
- Evaluation
- Visualization
- Reproducible experiments

Advanced research modifications must NOT be implemented unless explicitly requested.

Examples include:

- Fog-of-war
- Learned communication
- Ghost failures
- Specialized learned Ghost roles
- Energy systems
- Recurrent memory
- Adaptive opponent training
- Dynamic teams
- Custom experimental mechanics

The immediate goal is:

> Review the first bounded teacher-free silent G1 pilot (November 30; results in Pivot/Reports), then agree the smallest next experiment. No larger training, teacher fallback or P1 run before explicit human review/approval. Preserve baselines and matched controls.

---

# 1. Primary Pac-Man Behavioural Reference

The **Pac-Man Dossier** at:

`pacman.holenet.info`

is the primary external behavioural reference for classic Pac-Man mechanics.

It should be consulted when implementing or modifying:

- Pac-Man movement
- Ghost movement
- Maze movement restrictions
- Ghost targeting
- Ghost modes
- Scatter behaviour
- Chase behaviour
- Frightened behaviour
- Ghost reversals
- Tunnel behaviour
- Pellet interactions
- Power pellet behaviour
- Ghost house behaviour
- Speed behaviour
- Level behaviour
- Collision behaviour
- Original Ghost personalities

Do not silently invent classic Pac-Man behaviour when the Pac-Man Dossier documents the behaviour.

---

# 2. Local Specifications

External documentation should not be the only specification used by the codebase.

Relevant behaviour from the Pac-Man Dossier should be summarized into local project documentation.

Recommended:

```text
Docs/
    Architecture.md
    PacmanSpecification.md
    GhostSpecification.md
    MazeSpecification.md
    TestingSpecification.md
```

The relationship should be:

```text
Pac-Man Dossier
       ↓
Local Specifications
       ↓
Implementation
       ↓
Automated Tests
       ↓
Runtime / Visual Verification
```

The local specification should describe only behaviour relevant to this project.

Do not unnecessarily reproduce every hardware quirk or historical bug from the original arcade implementation.

---

# 3. Intentional Deviations From Original Pac-Man

This project is a research environment, not an arcade emulator.

Therefore, some original Pac-Man behaviour may intentionally be simplified.

Any intentional deviation must be:

1. documented,
2. configurable when appropriate,
3. tested,
4. clearly distinguished from accidental incorrect behaviour.

For example:

```text
Original arcade behaviour
vs
Research-friendly simplified behaviour
```

should never be confused.

Do not reproduce original arcade bugs unless:

- they affect the research problem,
- they are explicitly required,
- or they are explicitly requested.

A configuration such as:

```python
arcadeAccurate = False
```

may be introduced later if supporting both behaviours becomes valuable.

Do not create this configuration prematurely unless both modes are actually needed.

---

# 4. Development Priorities

When making engineering decisions, prioritize:

1. Correctness
2. Research validity
3. Reproducibility
4. Clear separation of responsibilities
5. Testability
6. Maintainability
7. Readability
8. Performance
9. Convenience

Do not sacrifice correctness for shorter code.

Do not sacrifice simplicity merely to introduce design patterns.

Do not sacrifice research validity to make training easier.

---

# 5. Engineering Principles

All production code should follow:

- SOLID
- DRY
- KISS
- YAGNI
- Separation of Concerns
- Dependency Inversion
- Composition over inheritance where appropriate
- Explicit interfaces
- Type safety
- Reproducible experimentation

Prefer:

> Simple, explicit, tested code.

Avoid:

> Clever, highly abstract, difficult-to-debug code.

---

# 6. Naming Conventions

## Python Files

All project-created Python files MUST use PascalCase.

Correct:

```text
PacmanTrainer.py
PacmanEvaluation.py
GhostTrainer.py
GhostEvaluation.py
PacmanAgent.py
GhostAgent.py
PacmanEnvironment.py
GameState.py
Maze.py
MazeLoader.py
CollisionManager.py
ObservationManager.py
RewardManager.py
EpisodeManager.py
GameController.py
GamePresenter.py
GameRenderer.py
TrainingController.py
ExperimentConfig.py
```

Incorrect:

```text
pacman_trainer.py
pacmanTrainer.py
ghost_trainer.py
pacman_environment.py
```

Third-party files are not renamed.

---

## Classes

Classes use PascalCase.

```python
class PacmanTrainer:
    pass
```

---

## Functions and Methods

Project-defined functions and methods use camelCase.

```python
def calculateReward():
    pass
```

```python
def getValidActions():
    pass
```

```python
def selectAction():
    pass
```

---

## Variables

Variables use camelCase.

```python
ghostPosition = None
episodeReward = 0
currentObservation = None
```

---

## Constants

Constants use UPPER_SNAKE_CASE.

```python
MAX_EPISODE_STEPS = 1000
NUM_GHOSTS = 4
DEFAULT_SEED = 42
```

---

# 7. Architecture

Use an MVC/MVP-inspired architecture adapted for RL/MARL.

Do not force traditional web MVC concepts onto components where they do not naturally apply.

Conceptually:

```text
                 Configuration
                       │
                       ▼
                 Controllers
                       │
              ┌────────┴────────┐
              ▼                 ▼
            Model           Presenter
              │                 │
              │                 ▼
              └──────────────► View
```

---

# 8. Model Layer

The Model owns:

- Game state
- Maze state
- Pac-Man state
- Ghost state
- Pellet state
- Movement
- Collisions
- Ghost modes
- Observations
- Rewards
- Episode termination
- Policies
- Neural networks
- RL/MARL algorithms

The Model must NOT:

- draw graphics,
- format reports,
- parse CLI arguments,
- create matplotlib plots,
- contain UI logic.

---

# 9. View Layer

The View only visualizes existing state.

Examples:

```text
GameRenderer.py
TrainingPlotter.py
EvaluationPlotter.py
```

The View may:

- display the maze,
- display Pac-Man,
- display Ghosts,
- display pellets,
- display score,
- render videos,
- create graphs.

The View must NEVER modify game state.

Incorrect:

```python
renderer.moveGhost(...)
```

Correct:

```python
renderer.render(gameState)
```

Training must work without rendering.

Headless training is mandatory.

---

# 10. Controller Layer

Controllers coordinate workflows.

Examples:

```text
GameController.py
TrainingController.py
EvaluationController.py
ExperimentController.py
```

Controllers may:

- initialize environments,
- initialize policies,
- run episodes,
- coordinate training,
- coordinate evaluation,
- trigger rendering,
- save checkpoints,
- collect results.

Controllers should remain thin.

Game rules do not belong in Controllers.

Neural-network internals do not belong in Controllers.

---

# 11. Presenter Layer

Presenters transform internal results into human-readable representations.

Examples:

```text
GamePresenter.py
TrainingPresenter.py
EvaluationPresenter.py
```

Presenters may produce:

- console summaries,
- tables,
- experiment summaries,
- plot-ready data,
- JSON summaries,
- CSV outputs.

Presenters do not:

- modify the environment,
- update networks,
- select actions.

---

# 12. Separation of Pac-Man and Ghost Systems

Pac-Man and Ghosts are intentionally separate concepts.

Do not prematurely force them through one generalized abstraction merely because both are agents.

Pac-Man is initially a single controlled entity.

Ghosts form the future MARL team.

Therefore, separate files such as:

```text
PacmanTrainer.py
GhostTrainer.py

PacmanEvaluation.py
GhostEvaluation.py

PacmanAgent.py
GhostAgent.py
```

are preferred.

A shared abstraction should only be introduced where behaviour is genuinely shared.

---

# 13. Core Agent Interface

Agents consume observations and select actions.

Conceptually:

```python
action = agent.selectAction(observation)
```

The environment determines the result of the action.

Agents must not modify environment state directly.

---

# 14. Pac-Man Policies

Pac-Man behaviour must remain separate from the environment.

The environment defines:

> What Pac-Man can do.

A Pac-Man policy defines:

> What Pac-Man chooses to do.

Initial Pac-Man policies should include:

```text
RandomPacmanPolicy.py
HeuristicPacmanPolicy.py
```

Future possibilities may include:

```text
LearnedPacmanPolicy.py
HumanPacmanPolicy.py
```

Do not hard-code Pac-Man decision-making into `PacmanEnvironment.py`.

---

# 15. Classic Ghost AI

Classic Pac-Man Ghost behaviour must be implemented separately from MARL Ghost behaviour.

Recommended:

```text
Policies/
    Ghosts/
        BlinkyPolicy.py
        PinkyPolicy.py
        InkyPolicy.py
        ClydePolicy.py
```

The four classic Ghost policies should follow the project specification derived from the Pac-Man Dossier.

Their behaviour must not be embedded into the environment.

The environment defines legal Ghost movement.

The policy chooses the Ghost action.

---

# 16. Classic Ghost Personalities

The classic Ghost implementations serve two purposes:

1. reproduce a recognizable Pac-Man baseline,
2. provide a meaningful research baseline for future MARL Ghosts.

Conceptually:

```text
Blinky
    direct pursuit

Pinky
    anticipatory targeting

Inky
    targeting influenced by Pac-Man and Blinky

Clyde
    distance-dependent pursuit / retreat
```

The exact implementation must follow the local Ghost specification.

Do not rely on vague descriptions when implementing behaviour.

Create deterministic tests for important targeting behaviour.

---

# 17. Classic Ghosts vs MARL Ghosts

These systems MUST remain separated.

```text
Classic Ghost Policies
        │
        ├── BlinkyPolicy
        ├── PinkyPolicy
        ├── InkyPolicy
        └── ClydePolicy

MARL Ghost System
        │
        ├── GhostAgent
        ├── GhostPolicy
        ├── GhostTrainer
        └── GhostEvaluation
```

Do not overwrite classic Ghost logic when introducing MARL.

Future experiments should be able to compare:

```text
Random Ghosts
        vs
Heuristic / Classic Ghosts
        vs
MARL Ghosts
```

using the same environment and evaluation system.

---

# 18. Environment Architecture

The environment owns the authoritative state of the game.

Recommended:

```text
PacmanEnvironment.py
```

The environment controls:

- Maze
- Positions
- Movement execution
- Pellet consumption
- Power pellet effects
- Ghost state transitions
- Collision detection
- Episode progression
- Termination
- Rewards

Agents only propose actions.

---

# 19. Environment API

Where practical, remain conceptually compatible with Gymnasium / PettingZoo-style APIs.

Expected operations include:

```python
reset()
step(actions)
render()
close()
getObservation()
getGlobalState()
getValidActions()
```

Exact interfaces may evolve.

Do not modify internal positions directly from training code.

Incorrect:

```python
environment.ghosts[0].x += 1
```

Correct:

```python
environment.step(actions)
```

---

# 20. Game State

Maintain one authoritative representation of game state.

Recommended:

```text
GameState.py
```

Conceptually:

```python
@dataclass
class GameState:
    pacmanPosition: Position
    ghostPositions: tuple[Position, ...]
    pelletPositions: frozenset[Position]
    powerPelletPositions: frozenset[Position]
    score: int
    stepCount: int
```

Additional state may later include:

- Ghost modes
- timers
- lives
- level
- Ghost house state
- frightened timer

Do not place:

- neural networks,
- optimizers,
- renderers,
- filesystem paths

inside GameState.

---

# 21. Maze Architecture

Maze functionality should remain isolated.

Recommended:

```text
Maze.py
MazeLoader.py
MazeValidator.py
```

Maze responsibilities may include:

- Walls
- Walkable tiles
- Spawn positions
- Pellet locations
- Power pellet locations
- Tunnels
- Ghost house
- Valid neighboring tiles

Agents should not implement maze legality themselves.

---

# 22. Action Representation

Actions must have one canonical representation.

Recommended:

```python
class Action(Enum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    STAY = 4
```

Do not assign inconsistent numeric meanings in different modules.

Movement translation must have one authoritative implementation.

---

# 23. Collision Architecture

Collision handling belongs in one dedicated subsystem.

Recommended:

```text
CollisionManager.py
```

It should handle concepts such as:

- Pac-Man vs wall
- Ghost vs wall
- Pac-Man vs Ghost
- Pac-Man vs pellet
- Pac-Man vs power pellet

Do not duplicate collision logic inside policies or trainers.

---

# 24. Ghost Modes

Ghost modes must be represented explicitly.

Examples may include:

```text
CHASE
SCATTER
FRIGHTENED
EATEN
```

Mode transitions must be controlled by game/environment logic.

Policies may respond to modes but must not secretly modify mode state.

---

# 25. Reward Architecture

Reward logic must be centralized.

Recommended:

```text
RewardManager.py
```

Do not scatter reward constants throughout:

```text
PacmanAgent.py
GhostAgent.py
PacmanEnvironment.py
GhostTrainer.py
PacmanTrainer.py
```

Reward parameters should eventually be configurable.

Example only:

```yaml
captureReward: 10
pelletReward: 1
deathPenalty: -10
```

These are examples, not final research parameters.

---

# 26. Observation Architecture

Observation creation must be centralized.

Recommended:

```text
ObservationManager.py
```

Policies should receive observations rather than read environment internals.

Observation definitions must document:

- shape,
- dtype,
- coordinate representation,
- normalization,
- categorical encodings.

Future observation changes must not require rewriting the environment.

This will be important for later research extensions.

---

# 27. No Information Leakage

Policies may only receive information explicitly permitted by their observation.

Do not allow a policy to access hidden environment state as a shortcut.

For example:

```python
ghostAgent.environment.pacmanPosition
```

should not be used unless Pac-Man's position is explicitly part of that Ghost's allowed observation.

Training-only information must be clearly separated from execution-time information.

---

# 28. Training Architecture

Training logic must remain separate from game mechanics.

Recommended:

```text
Training/
    PacmanTrainer.py
    GhostTrainer.py
    TrainingController.py
```

Pac-Man training and Ghost training should remain distinct.

Training may handle:

- rollout collection,
- batching,
- gradient updates,
- checkpoints,
- training metrics.

Training code must not contain Pac-Man movement rules.

---

# 29. Evaluation Architecture

Training and evaluation are separate workflows.

Recommended:

```text
Evaluation/
    PacmanEvaluation.py
    GhostEvaluation.py
    EvaluationController.py
```

Evaluation:

- must not update parameters,
- must support deterministic execution where appropriate,
- must support explicit seeds,
- should load saved checkpoints,
- should record reproducible metrics.

Do not use training episodes as the only evaluation result.

---

# 30. MARL Architecture

Keep these concepts separate:

```text
Agent
Policy
Network
Algorithm
Trainer
Environment
```

They are not synonyms.

## Agent

Entity participating in the environment.

## Policy

Maps observation to action.

\[
\pi(a|o)
\]

## Network

Function approximator.

## Algorithm

Defines how model parameters are updated.

Examples:

```text
PPO
IPPO
MAPPO
```

## Trainer

Coordinates rollout collection and learning.

## Environment

Defines world dynamics.

Do not place optimizers inside environment classes.

Do not place game transitions inside algorithms.

---

# 31. Algorithm Organization

Recommended:

```text
Algorithms/
    PPO/
        PPOAgent.py
        PPONetwork.py
        PPOBuffer.py
        PPOConfig.py
```

Potential later additions:

```text
Algorithms/
    IPPO/
    MAPPO/
```

Do not implement multiple algorithms before one baseline works correctly.

Start simple.

---

# 32. Neural Networks

Neural networks should live outside Trainer classes.

Correct:

```text
PPONetwork.py
PacmanNetwork.py
GhostNetwork.py
```

Avoid:

```python
class GhostTrainer:

    class HugeNetwork(nn.Module):
        ...
```

Networks define architectures.

Trainers define training procedures.

---

# 33. Baselines Are First-Class Components

At minimum, aim to support:

```text
RandomPacmanPolicy
HeuristicPacmanPolicy

RandomGhostPolicy
SimpleChaseGhostPolicy

BlinkyPolicy
PinkyPolicy
InkyPolicy
ClydePolicy
```

Eventually:

```text
LearnedPacmanPolicy
MARLGhostPolicy
```

All baselines should use the same environment and evaluation infrastructure.

Do not create special evaluation rules to favor learned agents.

---

# 34. Configuration

Avoid magic numbers.

Recommended:

```text
Config/
    EnvironmentConfig.py
    PacmanTrainingConfig.py
    GhostTrainingConfig.py
    EvaluationConfig.py
```

Configuration may contain:

```text
learningRate
gamma
batchSize
numEpisodes
maxEpisodeSteps
seed
mazeName
numGhosts
checkpointInterval
evaluationInterval
```

Use one consistent configuration approach.

---

# 35. Reproducibility

Every experiment must support explicit seeds.

Seed:

- Python
- NumPy
- PyTorch
- Environment randomness
- Action sampling where relevant

Each experiment should ideally record:

```text
Experiment name
Git commit
Configuration
Seed
Algorithm
Environment version
Number of training steps
Checkpoint
Evaluation metrics
```

---

# 36. Logging

Use structured logging.

Preferred:

```python
logger.debug(...)
logger.info(...)
logger.warning(...)
logger.error(...)
```

Avoid persistent debugging:

```python
print("here")
print("test")
print("why is ghost broken")
```

Important training information may include:

```text
episode
reward
episodeLength
score
pelletsCollected
policyLoss
valueLoss
entropy
checkpoint
seed
```

---

# 37. Checkpoints

Recommended:

```text
Checkpoints/
    Pacman/
    Ghosts/
```

Examples:

```text
PacmanPPO_Episode10000.pt
GhostPPO_Episode5000.pt
```

Do not silently overwrite valuable checkpoints.

---

# 38. Experiment Organization

Reusable implementation belongs under source directories.

Experiment entry points belong separately.

Recommended:

```text
Experiments/
    TrainPacman.py
    TrainGhosts.py
    EvaluatePacman.py
    EvaluateGhosts.py
```

Experiment files should configure reusable components.

Do not duplicate algorithms inside experiment scripts.

---

# 39. Metrics

Possible baseline metrics include:

- Episode reward
- Episode length
- Pac-Man score
- Pellets collected
- Power pellets collected
- Pac-Man survival time
- Ghost capture count
- Pac-Man win rate
- Ghost win rate
- Average steps per episode

MARL-specific metrics may be introduced later.

Do not collect meaningless metrics merely because they are available.

---

# 40. Automated Testing Strategy

Use:

```text
Unit Tests
Integration Tests
Simulation Tests
Smoke Tests
Runtime Visual Tests
```

Passing only unit tests is not enough for game-related changes.

---

# 41. Unit Tests

Unit tests should cover isolated behaviour.

Examples:

- Maze parsing
- Legal actions
- Wall collisions
- Pac-Man movement
- Ghost movement
- Pellet consumption
- Power pellet consumption
- Ghost targeting
- Ghost mode transitions
- Capture detection
- Rewards
- Episode termination
- Observation dimensions
- Seed determinism

---

# 42. Classic Ghost Behaviour Tests

Classic Ghost behaviour must use deterministic tests.

For example, tests should be able to construct a known state and ask:

```text
Given:
Pac-Man position
Pac-Man direction
Ghost position
Ghost mode

Expected:
Target tile
Chosen direction
```

When implementing the classic Ghost policies, test their targeting behaviour directly.

Do not rely only on watching gameplay.

---

# 43. Integration Tests

Integration tests should verify multiple components together.

Examples:

```python
def testEpisodeCanRunToCompletion():
    ...
```

```python
def testPacmanCanClearSimpleMaze():
    ...
```

```python
def testGhostCanCapturePacman():
    ...
```

---

# 44. Simulation Tests

The environment must support automated simulation without rendering.

Example goals:

```text
Run 100 episodes with random policies.

Run 10,000 environment steps.

Assert:
- no illegal states,
- no entities inside walls,
- no exceptions,
- valid observations,
- valid actions,
- episodes terminate correctly.
```

Simulation tests are especially important before RL training begins.

---

# 45. Smoke Tests

Training must have a tiny configuration capable of verifying:

```text
environment initializes
policy initializes
episodes collect
buffer collects
optimizer executes
checkpoint writes
checkpoint reloads
evaluation executes
```

Smoke tests should complete quickly.

They are not intended to produce strong agents.

---

# 46. Deterministic Scenario Testing

Create small predefined scenarios for debugging important mechanics.

Recommended:

```text
Tests/
    Scenarios/
        WallCollisionScenario.py
        PelletScenario.py
        GhostCollisionScenario.py
        PowerPelletScenario.py
        GhostTargetingScenario.py
        TunnelScenario.py
```

A scenario should specify:

- starting state,
- actions,
- expected resulting state.

Example:

```text
Initial:
Pac-Man at (1,1)
Wall at (1,0)

Action:
LEFT

Expected:
Pac-Man remains at (1,1)
```

These scenarios should be reproducible.

---

# 47. Runtime and Visual Verification

Game functionality must not be considered complete merely because automated tests pass.

For changes affecting:

- movement,
- rendering,
- collision behaviour,
- maze behaviour,
- Ghost behaviour,
- animation,
- episode lifecycle,

perform runtime verification when practical.

Preferred verification order:

```text
Unit Tests
     ↓
Integration Tests
     ↓
Deterministic Scenario
     ↓
Runtime Episode
     ↓
Visual Inspection
```

Visual inspection supplements automated assertions.

It does not replace them.

---

# 48. Visual Test Tooling

The project should support automated capture of game output.

Recommended:

```text
Tools/
    RunScenario.py
    RunVisualTest.py
    RecordEpisode.py
```

Possible output:

```text
Artifacts/
    VisualTests/
        Seed42/
            Frame000.png
            Frame050.png
            Frame100.png
            FinalFrame.png
            Episode.json
```

When debugging visual behaviour, use deterministic seeds wherever practical.

---

# 49. Episode Recording

Evaluation episodes should eventually support recording.

Possible formats:

```text
PNG frames
GIF
MP4
```

Recording should be optional and disabled during normal training.

This allows humans and coding agents to inspect learned behaviour.

---

# 50. Browser-Based Testing

If a browser renderer is ever introduced, browser automation such as Playwright may be used to:

- open the game,
- start episodes,
- interact with controls,
- inspect browser errors,
- capture screenshots,
- verify rendered state.

Do NOT convert the project into a web application solely to use Playwright.

---

# 51. Pygame / Native Rendering Tests

If the renderer uses Pygame or another native renderer:

Use:

```text
pytest
+
deterministic simulation
+
frame capture
+
screenshots
+
episode recording
```

Browser automation is not required.

The underlying environment state remains the authoritative source of correctness.

---

# 52. Visual Verification Rule for AI Agents

When an AI coding agent modifies gameplay or rendering:

> Do not stop merely because pytest passes.

When practical, the agent must:

1. run the relevant tests,
2. execute a representative deterministic scenario,
3. run at least one representative episode,
4. inspect runtime output,
5. inspect visual output if the change affects visuals,
6. fix observed defects,
7. rerun relevant tests.

Never claim:

> "Visual behaviour has been verified"

unless rendered/runtime output was actually inspected.

---

# 53. Test Before Training

Never debug basic environment mechanics and RL training simultaneously.

Before training begins, verify:

- Maze rules
- Movement
- Pellet collection
- Collisions
- Episode reset
- Episode termination
- Ghost policies
- Observations
- Rewards
- Seeds
- Rendering

Random agents must be able to run complete episodes before neural-network training is introduced.

---

# 54. Renderer Is Not Ground Truth

The environment state is authoritative.

The renderer displays that state.

If the renderer shows:

```text
Pac-Man at tile A
```

but GameState says:

```text
Pac-Man at tile B
```

the renderer is wrong.

Do not infer game state from rendered pixels unless a future experiment explicitly uses image observations.

---

# 55. Code Quality

Use:

- Type annotations
- Descriptive names
- Small cohesive functions
- Dataclasses where appropriate
- Enums for finite categories
- Explicit exceptions
- `pathlib`
- Public API docstrings

Avoid:

- Magic numbers
- Giant classes
- Giant Trainer functions
- Hidden global state
- Wildcard imports
- Circular imports
- Mutable global configuration
- Deeply nested control flow

---

# 56. Function Design

Functions should generally perform one conceptual task.

Prefer:

```python
legalActions = maze.getLegalActions(position)

nextPosition = movementManager.getNextPosition(
    position,
    action,
)

captured = collisionManager.isGhostCollision(gameState)
```

Avoid generic functions such as:

```python
processEverything()
```

---

# 57. DRY Rules

There should be one authoritative implementation for concepts such as:

- Legal movement
- Collision detection
- Maze parsing
- Ghost targeting calculations
- Reward calculation
- Observation construction
- Episode termination
- Configuration parsing
- Checkpoint handling

Do not duplicate them.

However:

> A small amount of obvious duplication is preferable to a premature abstraction coupling unrelated concepts.

---

# 58. SOLID Rules

## Single Responsibility

Each class has one primary reason to change.

Example:

`MazeLoader`

loads mazes.

It does not:

- train agents,
- calculate rewards,
- render graphics.

---

## Open/Closed

Important behaviour should be extendable without rewriting unrelated systems.

Examples:

- Pac-Man policy
- Ghost policy
- Reward strategy
- Observation strategy
- Algorithm
- Renderer

---

## Liskov Substitution

Implementations sharing an interface should be substitutable.

For example:

```text
RandomPacmanPolicy
HeuristicPacmanPolicy
LearnedPacmanPolicy
```

must obey the same expected policy contract.

---

## Interface Segregation

Avoid giant interfaces.

A Renderer should not implement Trainer methods.

A Policy should not depend on filesystem logging APIs.

---

## Dependency Inversion

High-level orchestration should depend on abstractions where useful.

Example:

```python
class GhostTrainer:

    def __init__(self, environment, algorithm):
        self.environment = environment
        self.algorithm = algorithm
```

Do not hard-code every dependency internally.

---

# 59. Type Safety

Use type hints throughout production code.

Example:

```python
def selectAction(
    self,
    observation: np.ndarray,
) -> Action:
    ...
```

Avoid `Any` when a meaningful type is known.

Domain types should be introduced where they improve clarity.

Example:

```python
@dataclass(frozen=True)
class Position:
    row: int
    column: int
```

---

# 60. Error Handling

Fail loudly for invalid states.

Examples:

- Invalid maze
- Unknown action
- Impossible entity position
- Incorrect observation shape
- Missing checkpoint
- Incompatible checkpoint
- Invalid configuration
- Illegal agent count

Do not silently recover from programming errors.

Silent recovery can invalidate experiments.

---

# 61. Comments

Comments explain why.

Bad:

```python
# Move Ghost
ghost.move()
```

Good:

```python
# Ghost direction selection occurs before movement because classic
# Pac-Man Ghosts choose their next direction at tile intersections.
ghost.move()
```

Do not fill files with redundant comments.

---

# 62. Documentation

Major components should explain:

1. Responsibility
2. Inputs
3. Outputs
4. Assumptions
5. Important behaviour

README documentation should eventually contain:

```text
Installation
Architecture
Running Pac-Man
Classic Ghost baseline
Training Pac-Man
Training Ghosts
Evaluation
Testing
Reproducing experiments
```

---

# 63. Performance

Correctness comes first.

Once correctness is established:

- Disable rendering during training
- Batch inference where appropriate
- Avoid unnecessary tensor conversions
- Avoid rebuilding networks
- Avoid unnecessary object allocation in hot loops
- Use hardware acceleration where beneficial

Do not obscure game logic for premature optimization.

---

# 64. Dependencies

Keep dependencies minimal.

Before adding a package, ask:

1. Is it already available through an existing dependency?
2. Can standard Python provide it?
3. Is it actively maintained?
4. Does it materially simplify the project?
5. Does it create unnecessary coupling?

Do not add frameworks casually.

---

# 65. Git Practices

Changes should be small and logically grouped.

Good commit examples:

```text
feat: implement maze movement

feat: add Blinky chase policy

feat: implement pellet collision handling

test: add Pinky targeting scenarios

refactor: extract collision manager

fix: prevent Ghost movement through walls
```

Do not commit:

- virtual environments,
- large temporary training artifacts,
- cache directories,
- secrets,
- temporary screenshots,
- unnecessary checkpoints.

---

# 66. AI Coding Agent Workflow

Before modifying the repository, an AI coding agent must:

1. Read this `AGENTS.md`.
2. Inspect relevant existing code.
3. Inspect related tests.
4. Understand the existing architecture.
5. Create a short implementation plan for non-trivial changes.

The plan should identify:

- files affected,
- new files required,
- architecture impact,
- tests required,
- expected outcome.

Then implement the smallest coherent change.

---

# 67. AI Agent Modification Rules

AI coding agents must:

- Preserve established naming conventions.
- Preserve architecture boundaries.
- Reuse existing functionality.
- Avoid duplicate implementations.
- Avoid unrelated refactors.
- Add tests for meaningful behaviour changes.
- Run relevant tests.
- Report tests that could not be run.
- Verify runtime behaviour where appropriate.
- Update documentation when behaviour changes.

Never claim code works without verification.

---

# 68. Research Integrity

Implementation changes may alter the research problem.

Whenever modifying:

- observations,
- rewards,
- action spaces,
- Ghost behaviour,
- Pac-Man behaviour,
- maze layouts,
- termination,
- opponent policies,
- training information,

consider whether the experiment itself has changed.

Research-relevant changes must be documented.

---

# 69. Development Roadmap

This is the HISTORICAL foundation roadmap, preserved for provenance. It is not the current task queue. Follow the Version 2 contract above, Docs/Version2Research.md and the current human request; do not restart completed foundation stages or implement historical extensions automatically.

## Milestone 1 — Project Foundation

Create:

```text
Repository structure
Configuration
Logging
Testing infrastructure
```

No RL.

---

## Milestone 2 — Maze

Implement:

- Maze loading
- Walls
- Walkable tiles
- Spawn locations
- Pellets
- Power pellet locations
- Legal actions

No RL.

---

## Milestone 3 — Pac-Man

Implement:

- Pac-Man entity
- Movement
- Valid actions
- Pellet collection
- Power pellet interaction

No RL.

---

## Milestone 4 — Ghost Entities

Implement:

- Ghost entities
- Movement
- Collision behaviour
- Ghost state

No RL.

---

## Milestone 5 — Episode Mechanics

Implement:

- Game reset
- Score
- Lives if required
- Capture
- Win condition
- Truncation
- Episode lifecycle

No RL.

---

## Milestone 6 — Renderer

Implement a renderer.

Verify:

- Maze alignment
- Pac-Man alignment
- Ghost alignment
- Pellet alignment
- State synchronization

Rendering remains optional.

---

## Milestone 7 — Random Policies

Implement:

```text
RandomPacmanPolicy
RandomGhostPolicy
```

Run complete episodes.

---

## Milestone 8 — Classic Ghost AI

Implement:

```text
BlinkyPolicy
PinkyPolicy
InkyPolicy
ClydePolicy
```

Use local project specifications based on the Pac-Man Dossier.

Add deterministic targeting tests.

---

## Milestone 9 — Heuristic Pac-Man

Implement:

```text
HeuristicPacmanPolicy
```

Create a consistent non-learning Pac-Man baseline.

---

## Milestone 10 — Pac-Man RL Baseline

Implement the simplest justified RL baseline for Pac-Man.

Start with PPO or another approved baseline.

Verify that the learned Pac-Man outperforms appropriate simple baselines.

---

## Milestone 11 — Ghost MARL Infrastructure

Implement:

- Shared Ghost observations
- Ghost rollouts
- MARL training infrastructure
- Shared policy support
- Evaluation

Start with the simplest viable method.

---

## Milestone 12 — Ghost MARL Baseline

Begin with:

```text
Shared PPO / IPPO
```

before introducing more sophisticated algorithms.

Compare against:

```text
Random Ghosts
Classic Ghosts
```

---

## Milestone 13 — Stronger MARL

Only if justified and baseline training is stable:

```text
MAPPO
```

or another suitable algorithm may be introduced.

---

## Milestone 14 — Research Extension

Only after the baseline system is stable should the final research twist be introduced.

Do not implement the project twist unless explicitly requested.

---

# 70. Suggested Repository Structure

```text
PacmanMARL/
│
├── AGENTS.md
├── README.md
├── requirements.txt
│
├── Docs/
│   ├── Architecture.md
│   ├── PacmanSpecification.md
│   ├── GhostSpecification.md
│   ├── MazeSpecification.md
│   └── TestingSpecification.md
│
├── Source/
│   │
│   ├── Environment/
│   │   ├── PacmanEnvironment.py
│   │   ├── GameState.py
│   │   ├── Maze.py
│   │   ├── MazeLoader.py
│   │   ├── MazeValidator.py
│   │   ├── CollisionManager.py
│   │   ├── MovementManager.py
│   │   ├── ObservationManager.py
│   │   ├── RewardManager.py
│   │   └── EpisodeManager.py
│   │
│   ├── Agents/
│   │   ├── BaseAgent.py
│   │   ├── PacmanAgent.py
│   │   └── GhostAgent.py
│   │
│   ├── Policies/
│   │   ├── Pacman/
│   │   │   ├── RandomPacmanPolicy.py
│   │   │   └── HeuristicPacmanPolicy.py
│   │   │
│   │   └── Ghosts/
│   │       ├── RandomGhostPolicy.py
│   │       ├── SimpleChaseGhostPolicy.py
│   │       ├── BlinkyPolicy.py
│   │       ├── PinkyPolicy.py
│   │       ├── InkyPolicy.py
│   │       └── ClydePolicy.py
│   │
│   ├── Algorithms/
│   │   └── PPO/
│   │       ├── PPOAgent.py
│   │       ├── PPONetwork.py
│   │       ├── PPOBuffer.py
│   │       └── PPOConfig.py
│   │
│   ├── Training/
│   │   ├── PacmanTrainer.py
│   │   ├── GhostTrainer.py
│   │   └── TrainingController.py
│   │
│   ├── Evaluation/
│   │   ├── PacmanEvaluation.py
│   │   ├── GhostEvaluation.py
│   │   └── EvaluationController.py
│   │
│   ├── Presentation/
│   │   ├── GameRenderer.py
│   │   ├── GamePresenter.py
│   │   ├── TrainingPlotter.py
│   │   └── EvaluationPlotter.py
│   │
│   ├── Controllers/
│   │   └── GameController.py
│   │
│   └── Config/
│       ├── EnvironmentConfig.py
│       ├── PacmanTrainingConfig.py
│       ├── GhostTrainingConfig.py
│       └── EvaluationConfig.py
│
├── Experiments/
│   ├── TrainPacman.py
│   ├── TrainGhosts.py
│   ├── EvaluatePacman.py
│   └── EvaluateGhosts.py
│
├── Tests/
│   ├── Environment/
│   ├── Agents/
│   ├── Policies/
│   ├── Training/
│   ├── Evaluation/
│   └── Scenarios/
│
├── Tools/
│   ├── RunScenario.py
│   ├── RunVisualTest.py
│   └── RecordEpisode.py
│
├── Assets/
│   └── Mazes/
│
├── Checkpoints/
│   ├── Pacman/
│   └── Ghosts/
│
├── Results/
│
└── Artifacts/
    └── VisualTests/
```

Do not create every file immediately.

Create components when their responsibilities actually exist.

---

# 71. Definition of Done

A feature is complete only when:

- functionality is implemented,
- architecture boundaries are respected,
- naming conventions are respected,
- changes support both Windows and macOS,
- Pac-Man behaviour matches the specification where applicable,
- relevant automated tests exist,
- tests pass,
- deterministic scenarios pass where applicable,
- runtime behaviour has been checked when appropriate,
- visual output has been inspected when relevant,
- no unrelated behaviour is broken,
- no temporary debugging code remains,
- configuration is documented,
- relevant documentation is updated.

For research functionality, completion additionally requires:

- defined baseline,
- defined metrics,
- reproducible configuration,
- recorded results.

Working code alone is not sufficient.

The implementation must also be:

> correct, maintainable, reproducible, testable, and experimentally trustworthy.

---

# 72. Windows and macOS Compatibility

All changes MUST support both Windows and macOS. The teammates develop on different operating systems, so code, dependencies, tooling, and setup instructions must work on both.

- Use `pathlib` and portable path construction. Do not hard-code machine-specific absolute paths or Windows path separators.
- Preserve exact filename capitalization in imports and asset paths so the project also works on case-sensitive filesystems.
- Choose dependencies that support both platforms and document a shared Python version and dependency versions.
- Create virtual environments locally on each machine; never commit or share virtual environment directories.
- Provide Windows PowerShell and macOS shell commands when setup or launch commands differ.
- Avoid requiring platform-specific shell commands or APIs. If platform-specific behavior is necessary, provide an equivalent implementation for the other platform.
- Keep simulation timing and random seeds independent of operating-system and rendering speed.
- Verify affected functionality on both platforms when available. If only one platform can be tested, report which platform was tested and which remains unverified; do not claim cross-platform verification without evidence.
