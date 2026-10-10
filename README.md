# COMP-4900-FInalProject

The new Pac-Man-only time-objective Deep RL experiment is documented in
[PacmanTimeLearning](Docs/PacmanTimeLearning.md). It retains the existing baselines,
ghost policies and game mechanics. In an activated Python 3.11 environment:

```sh
python -m Tools.PreservePacmanTimeBaselines
python -m Tools.TrainPacmanTime --episodes 100 --output Artifacts/PacmanTimeRuns/PilotSeed21000
```

Use a new output directory for every run. Local checkpoints and comparisons are
Git-ignored. Development results do not establish superiority; frozen, matched
held-out evaluation is a separate step.

[Three successful replay examples](Docs/PacmanSuccessfulCases.html) are included
as a self-contained HTML gallery. Download/open it in a browser to play the clips.
These selected successes do not establish overall superiority; all three final
training seeds failed the improvement gate. See the full results in the learning
documentation.

The playable Pac-Man baseline is in `Game/`.

The new two-exit environment spike is in `Source/Environment/`. It runs without a window and accepts actions for Pac-Man and all four ghosts. See [environment rules and API](Docs/EnvironmentSpecification.md).

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m Tools.RunEnvironmentSpike --episodes 10 --seed 42
.\.venv\Scripts\python.exe -m Tools.RunEnvironmentSpike --episodes 1 --render
```

On macOS with the virtual environment activated:

```bash
python -m Tools.RunEnvironmentSpike --episodes 10 --seed 42
python -m Tools.RunEnvironmentSpike --episodes 1 --render
```

The viewer runs automatic heuristic Pac-Man against random legal ghosts. Each episode samples two exits and stops on escape, final-life loss, or timeout. This tests the environment; it does not train a model. Add `--no-ghosts` to check solo navigation or `--output Artifacts/SpikeResults.json` to record results.

The following commands launch the older single-exit keyboard demo:

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install pygame==2.6.1 numpy==2.4.6
Set-Location Game
..\.venv\Scripts\python.exe run.py
```

Press Space to start or pause. Use the arrow keys to move.

Reach the gap in the top outer wall to immediately start the next round. Pellets, power pellets, fruit bonuses, and score collection are disabled. The HUD shows active round time and round number. Normal ghost collisions still cost a life; time is preserved across life-loss resets and excludes pauses and death animations.

The game must run with `Game/` as the working directory because it loads assets using relative paths.

On macOS, from the repository root (Python 3.11):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install pygame==2.6.1 numpy==2.4.6
cd Game
python run.py
```

Run the automated scenarios from the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s Tests -p 'Test*.py'
```

On macOS with the virtual environment activated, use `python -m unittest discover -s Tests -p 'Test*.py'`.

Reward-design checks (inside your activated virtual environment on Windows or macOS):

```sh
python -m Tools.RunRewardSpike
```

See `Docs/EnvironmentSpecification.md` for the terminal reward objective and its limitations. This spike checks incentives; it does not train agents.

Matched baseline evaluation (600 total episodes by default):

```sh
python -m Tools.RunBaselineEvaluation --episodes 200
```

See [baseline evaluation](Docs/BaselineEvaluation.md) for Windows/macOS commands, metrics, reproducibility, and larger suites.

First shared-policy ghost-learning experiment:

```sh
python -m Tools.TrainGhostSpike --episodes 1000 --eval-episodes 200
```

See [ghost learning spike](Docs/GhostLearningSpike.md) for the frozen opponent, algorithm, checkpoint files, evaluation and limitations.

Watch the saved learned ghosts (opens the game window):

```sh
python -m Tools.ReplayGhostPolicy
```

The first experiment trained for1,000 episodes and evaluated four policies over4,000 separate-seed rounds. Recorded results and limitations are in [GhostLearningSpike.md](Docs/GhostLearningSpike.md).

Replicate ghost learning across independent training seeds:

```sh
python -m Tools.RunGhostReplication
```

See [replication protocol](Docs/GhostReplication.md) for seed settings, worker processes, behavior measurements and result interpretation.

The next controlled feature experiment is documented in [RouteGhostExperiment](Docs/RouteGhostExperiment.md); run `python -m Tools.RunRouteGhostExperiment` from an activated local virtual environment. [CourseConcepts](Docs/CourseConcepts.md) connects the current implementation to the supplied MARL lectures. [PacmanDQNAssessment](Docs/PacmanDQNAssessment.md) explains why the external DQN repository is a useful reference for a future learned escaping Pac-Man, rather than a compatible checkpoint for the current environment.

The [communication milestone](Docs/CommunicationMilestone.md) documents the capture-cost comparison, demonstration-assisted Double DQN opponent, shared neural movement/message actors, centralized critic and PPO controls. Install `requirements.txt` for these neural experiments. Qualification and communication results are recorded separately from infrastructure smoke checks; the historical replay above still uses its original checkpoint.
