"""Frozen neural-policy episodes with optional team communication traces."""
from dataclasses import asdict
import math
from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanEnvironment import PacmanEnvironment, GHOST_IDS
from Source.Evaluation.BehaviorMetrics import BehaviorMetrics


def runNeuralEpisode(case, pacman, ghosts, penalty=2.0, maxSteps=3600, recordTrace=False):
    config = EnvironmentConfig(mazeIndex=case['mazeIndex'], maxEpisodeSteps=maxSteps,
                               ghostsEnabled=case.get('matchup') != 'solo', ghostCapturePenaltySeconds=penalty)
    environment = PacmanEnvironment(config)
    metrics = BehaviorMetrics()
    trace = []
    coverageSteps = 0
    try:
        observations, _ = environment.reset(case['environmentSeed'])
        if hasattr(ghosts, 'reset'):
            ghosts.reset()
        if hasattr(pacman, 'reset'):
            pacman.reset()
        while True:
            action = pacman.selectAction(observations['pacman'])
            metrics.recordAction(observations['pacman'], action, config.speedPixelsPerSecond * config.stepSeconds)
            ghostActions = ghosts.selectActions(observations) if hasattr(ghosts, 'selectActions') else [ghosts.selectAction(observations[name]) for name in GHOST_IDS]
            observations, rewards, terminated, truncated, info = environment.step(action, ghostActions)
            state = environment.getGlobalState()
            if info.captures == 0:
                metrics.captureFreeSteps += 1
            if all(any(math.dist(ghost.position, exit) < 48 for ghost in state.agents[1:]) for exit in state.exits):
                coverageSteps += 1
            if recordTrace:
                trace.append({'state': asdict(state), 'messages': list(getattr(ghosts, 'messages', ())),
                              'pacmanAction': int(action), 'ghostActions': [int(value) for value in ghostActions]})
            if terminated or truncated:
                break
        result = {**case, 'config': asdict(config), **asdict(info), 'returns': rewards,
                  'behavior': asdict(metrics), 'exits': state.exits,
                  'bothExitsNearbyGhostSeconds': coverageSteps * config.stepSeconds}
        if recordTrace:
            result['trace'] = trace
        return result
    finally:
        environment.close()


def checkPacmanAcceptance(summaries):
    """Predeclared absolute gates; strongest-opponent/optimality claims excluded."""
    return {'soloEscapesAll': summaries['solo']['escapeRate'] == 1.0,
            'soloTimeAtMost6Seconds': summaries['solo']['meanSuccessfulEscapeSeconds'] is not None
                                        and summaries['solo']['meanSuccessfulEscapeSeconds'] <= 6.0,
            'randomEscapesAtLeast98Percent': summaries['random']['escapeRate'] >= 0.98,
            'randomCapturesAtMostHalfLifePerRound': summaries['random']['meanCapturesAllEpisodes'] <= 0.5,
            'pursuitEscapesAtLeast98Percent': summaries['pursuit']['escapeRate'] >= 0.98,
            'pursuitCapturesAtMostHalfLifePerRound': summaries['pursuit']['meanCapturesAllEpisodes'] <= 0.5}
