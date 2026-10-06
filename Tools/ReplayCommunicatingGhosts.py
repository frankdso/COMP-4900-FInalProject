"""Visible multi-round playback with explicit ghost messages and frozen policies."""
import argparse
from dataclasses import asdict
import hashlib
import os
from pathlib import Path
from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanEnvironment import PacmanEnvironment
from Source.Policies.PlanningDQNPacmanPolicy import loadEscapingPacman
from Source.Policies.CommunicatingGhostTeam import CommunicatingGhostTeam
from Source.Policies.CoordinatedGhostTeam import CoordinatedGhostTeam
from Tools.RunGhostReplication import writeJson


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pacman', type=Path, default=Path('Artifacts/PlanningPacman/FinalPacman.pt'))
    parser.add_argument('--ghosts', type=Path)
    parser.add_argument('--teacher', action='store_true')
    parser.add_argument('--mode', choices=('normal', 'silent', 'shuffled'), default='normal')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--ghost-seed', type=int, default=42)
    parser.add_argument('--maze', type=int, choices=(0, 1), default=0)
    parser.add_argument('--rounds', type=int, default=5)
    parser.add_argument('--max-steps', type=int, default=1800)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--wait', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('Artifacts/VisualTests/CommunicationReplay'))
    args = parser.parse_args()
    if args.rounds < 1 or not args.teacher and args.ghosts is None:
        parser.error('Choose --teacher or --ghosts and at least one round')
    if args.headless:
        os.environ['SDL_VIDEODRIVER'] = os.environ['SDL_AUDIODRIVER'] = 'dummy'
    import pygame
    from Source.Presentation.CommunicationRenderer import CommunicationRenderer
    def waitForSpace(title):
        pygame.display.set_caption(title)
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return False
                if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                    return True
            pygame.time.wait(20)
    for roundIndex in range(args.rounds):
        pacman, _ = loadEscapingPacman(args.pacman)
        if args.teacher:
            ghosts = CoordinatedGhostTeam()
        else:
            ghosts, metadata = CommunicatingGhostTeam.loadCheckpoint(args.ghosts, args.ghost_seed + roundIndex, args.mode)
            if metadata['pacmanCheckpointHash'] != hashlib.sha256(args.pacman.read_bytes()).hexdigest():
                parser.error('Ghost checkpoint expects a different frozen Pac-Man')
        mazeIndex = (args.maze + roundIndex) % 2
        environment = PacmanEnvironment(EnvironmentConfig(mazeIndex=mazeIndex, maxEpisodeSteps=args.max_steps,
                                            ghostCapturePenaltySeconds=2.0))
        renderer = None
        trace = []
        try:
            observations, _ = environment.reset(args.seed + roundIndex)
            ghosts.reset()
            renderer = CommunicationRenderer(mazeIndex, environment.getMazeData())
            renderer.renderMessages(environment.getGlobalState(), ghosts.messages)
            if args.wait and not args.headless and not waitForSpace(f'Round{roundIndex+1}: press SPACE to start'):
                return
            pygame.display.set_caption('Communicating ghosts - A/B are exit reservations')
            clock = pygame.time.Clock()
            while True:
                if any(event.type == pygame.QUIT for event in pygame.event.get()):
                    return
                if not args.headless:
                    clock.tick(30)
                pacmanAction = pacman.selectAction(observations['pacman'])
                actions = ghosts.selectActions(observations)
                observations, _, terminated, truncated, info = environment.step(pacmanAction, actions)
                state = environment.getGlobalState()
                renderer.renderMessages(state, ghosts.messages)
                trace.append({'state': asdict(state), 'messages': list(ghosts.messages),
                              'pacmanAction': int(pacmanAction), 'ghostActions': [int(action) for action in actions]})
                if state.stepCount % 60 == 0 or terminated or truncated:
                    renderer.saveFrame(args.output / f'Round{roundIndex+1}Step{state.stepCount}.png')
                if terminated or truncated:
                    break
            writeJson(args.output / f'Round{roundIndex+1}.json', {'seed': args.seed + roundIndex,
                'ghostSeed': args.ghost_seed + roundIndex, 'mazeIndex': mazeIndex, 'teacher': args.teacher,
                'mode': args.mode, 'info': asdict(info), 'trace': trace})
            print(asdict(info), flush=True)
            if args.wait and not args.headless and not waitForSpace('Round finished - SPACE for next round, close to quit'):
                return
        finally:
            if renderer:
                renderer.close()
            environment.close()


if __name__ == '__main__':
    main()
