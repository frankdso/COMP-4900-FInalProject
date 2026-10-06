"""Watch a learned ghost checkpoint or record a headless replay and frames."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path

from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanEnvironment import PacmanEnvironment, GHOST_IDS
from Source.Policies.HeuristicPacmanPolicy import HeuristicPacmanPolicy
from Source.Policies.LearnedGhostPolicy import LearnedGhostPolicy
from Source.Policies.RouteGhostPolicy import RouteGhostPolicy
from Source.Training.GhostTrainer import getPacmanHash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("Artifacts/GhostLearningSpike/FinalGhostPolicy.json"))
    parser.add_argument("--maze", type=int, choices=(0, 1), default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ghost-seed", type=int, default=42)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--wait", action="store_true", help="Wait for Space before playback and keep the result open")
    parser.add_argument("--output", type=Path, default=Path("Artifacts/VisualTests/LearnedGhostReplay"))
    args = parser.parse_args()
    version = json.loads(args.checkpoint.read_text(encoding="utf-8"))["policyVersion"]
    policyType = RouteGhostPolicy if version == RouteGhostPolicy.VERSION else LearnedGhostPolicy
    ghosts, metadata = policyType.loadCheckpoint(args.checkpoint, args.ghost_seed)
    if metadata.get("pacmanHash") != getPacmanHash():
        parser.error("Checkpoint opponent differs from current Pac-Man; reproduce its source or retrain")
    if args.headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        os.environ["SDL_AUDIODRIVER"] = "dummy"
    import pygame
    from Source.Presentation.GameRenderer import GameRenderer
    config = EnvironmentConfig(mazeIndex=args.maze,
        maxEpisodeSteps=metadata["trainingConfig"]["maxEpisodeSteps"])
    environment = PacmanEnvironment(config)
    renderer = None
    trace = []
    returns = {name: 0.0 for name in ("pacman", *GHOST_IDS)}
    try:
        observations, _ = environment.reset(args.seed)
        renderer = GameRenderer(args.maze, environment.getMazeData())
        clock = pygame.time.Clock()
        if args.wait and not args.headless:
            renderer.render(environment.getGlobalState())
            pygame.display.set_caption("Trained ghosts replay - press SPACE to start")
            waiting = True
            while waiting:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        return
                    if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                        waiting = False
                clock.tick(30)
            pygame.display.set_caption("Trained ghosts versus fixed Pac-Man")
        pacman = HeuristicPacmanPolicy()
        while True:
            if any(event.type == pygame.QUIT for event in pygame.event.get()):
                return
            if not args.headless:
                clock.tick(round(1/config.stepSeconds))
            pacmanAction = pacman.selectAction(observations["pacman"])
            ghostActions = [ghosts.selectAction(observations[name]) for name in GHOST_IDS]
            observations, rewards, terminated, truncated, info = environment.step(pacmanAction, ghostActions)
            state = environment.getGlobalState()
            trace.append({"state": asdict(state), "pacmanAction": int(pacmanAction),
                          "ghostActions": [int(action) for action in ghostActions]})
            for name, reward in rewards.items():
                returns[name] += reward
            renderer.render(state)
            if state.stepCount % 60 == 0 or info.lifeLost or terminated or truncated:
                renderer.saveFrame(args.output / f"Step{state.stepCount}.png")
            if terminated or truncated:
                break
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "Replay.json").write_text(json.dumps({"checkpoint": str(args.checkpoint),
            "config": asdict(config), "seed": args.seed, "ghostSeed": args.ghost_seed,
            "info": asdict(info), "returns": returns, "trace": trace}, indent=2), encoding="utf-8")
        print(json.dumps(asdict(info)))
        if args.wait and not args.headless:
            pygame.display.set_caption("Round finished - close this window when done")
            while True:
                if any(event.type == pygame.QUIT for event in pygame.event.get()):
                    break
                clock.tick(30)
    finally:
        if renderer:
            renderer.close()
        environment.close()


if __name__ == "__main__":
    main()
