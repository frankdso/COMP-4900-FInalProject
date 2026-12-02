"""Play frozen Pac-Man episodes or capture deterministic original-sprite frames."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import pygame

from Source.Evaluation.BaselineEvaluation import buildEpisodeSuite
from Source.Evaluation.PacmanTimeEvaluation import FROZEN_OPPONENT, OPPONENTS, makePacman, runTimeEpisode
from Source.Presentation.GameRenderer import GameRenderer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--opponent', choices=(*OPPONENTS, FROZEN_OPPONENT), default='communicating12000')
    parser.add_argument('--ghost-checkpoint', type=Path, help='Silent ghost checkpoint for frozenLearned')
    parser.add_argument('--seed', type=int, default=80000000)
    parser.add_argument('--case', type=int, default=0)
    parser.add_argument('--max-steps', type=int, default=3600)
    parser.add_argument('--output', type=Path, default=Path('Artifacts/VisualTests/PacmanTime'))
    parser.add_argument('--headless', action='store_true', help='Set SDL dummy driver externally to capture without a window')
    args = parser.parse_args()
    if (args.opponent == FROZEN_OPPONENT) != (args.ghost_checkpoint is not None):
        parser.error('--ghost-checkpoint is required with --opponent frozenLearned and only valid with that opponent')
    if args.ghost_checkpoint is not None and not args.ghost_checkpoint.is_file():
        parser.error('The ghost checkpoint does not exist')
    if args.output.exists():
        parser.error('Choose a new output directory to preserve prior captures')
    args.output.mkdir(parents=True)
    case = buildEpisodeSuite(max(14, args.case + 1), args.seed)[args.case]
    policy = makePacman('learned', args.checkpoint)
    renderer = None
    clock = pygame.time.Clock()

    def render(environment, observations):
        nonlocal renderer
        if renderer is None:
            renderer = GameRenderer(case['mazeIndex'], environment.getMazeData())
        if any(event.type == pygame.QUIT for event in pygame.event.get()):
            raise KeyboardInterrupt
        if not args.headless:
            clock.tick(30)
        state = observations['pacman'].state
        renderer.render(state)
        if state.stepCount == 1 or state.stepCount % 60 == 0 or state.outcome:
            renderer.saveFrame(args.output / f'Frame{state.stepCount:06d}.png')

    try:
        result = runTimeEpisode(case, policy, args.opponent, args.max_steps, renderer=render,
                                recordTrace=True, opponentCheckpoint=args.ghost_checkpoint)
        (args.output / 'Episode.json').write_text(json.dumps(result, indent=2))
        print(json.dumps({key: value for key, value in result.items() if key != 'trace'}, indent=2))
    finally:
        if renderer is not None:
            renderer.close()


if __name__ == '__main__':
    main()
