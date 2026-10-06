"""Run reproducible baseline episodes; optionally watch a representative episode."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanEnvironment import PacmanEnvironment, GHOST_IDS
from Source.Policies.HeuristicPacmanPolicy import HeuristicPacmanPolicy
from Source.Policies.RandomGhostPolicy import RandomGhostPolicy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--maze", type=int, choices=(0, 1), default=0)
    parser.add_argument("--max-steps", type=int, default=3600)
    parser.add_argument("--no-ghosts", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--frame", type=Path)
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("episodes must be positive")
    if args.frame and not args.render:
        parser.error("frame requires render")
    config = EnvironmentConfig(mazeIndex=args.maze, maxEpisodeSteps=args.max_steps, ghostsEnabled=not args.no_ghosts)
    environment = PacmanEnvironment(config)
    pacmanPolicy = HeuristicPacmanPolicy()
    results = []
    try:
        for episode in range(args.episodes):
            seed = args.seed + episode
            observations, info = environment.reset(seed)
            ghosts = RandomGhostPolicy(seed)
            episodeReturns = {name: 0.0 for name in observations}
            renderer = None
            if args.render:
                import pygame
                from Source.Presentation.GameRenderer import GameRenderer
                renderer = GameRenderer(args.maze, environment.getMazeData())
                clock = pygame.time.Clock()
            try:
                while True:
                    if renderer:
                        if any(event.type == pygame.QUIT for event in pygame.event.get()):
                            return
                        clock.tick(round(1 / config.stepSeconds))
                    observations, rewards, terminated, truncated, info = environment.step(
                        pacmanPolicy.selectAction(observations["pacman"]),
                        [ghosts.selectAction(observations[name]) for name in GHOST_IDS])
                    for name, reward in rewards.items():
                        episodeReturns[name] += reward
                    if renderer:
                        renderer.render(environment.getGlobalState())
                    if terminated or truncated:
                        break
                if renderer and args.frame:
                    renderer.saveFrame(args.frame)
                result = asdict(info)
                result["returns"] = episodeReturns
                result["exits"] = environment.getGlobalState().exits
                results.append(result)
                print(json.dumps(result))
            finally:
                if renderer:
                    renderer.close()
    finally:
        environment.close()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"config": asdict(config), "policies": {
            "pacman": "HeuristicPacmanPolicy", "ghosts": "RandomGhostPolicy"}, "episodes": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
