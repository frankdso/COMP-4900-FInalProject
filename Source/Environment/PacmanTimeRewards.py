"""Pac-Man-only time objective, independent of legacy environment rewards."""
from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanEnvironment import EpisodeInfo


def getTimeReward(info: EpisodeInfo, config: EnvironmentConfig, rewardScale: float = 10.0) -> float:
    """One frame's reward; success totals -time, failure totals -2*horizon.

    Capture with spare lives receives no additional cost. On failure compensate
    for unelapsed time so suicide/early game-over cannot reduce failure cost.
    Divide by a fixed positive scale for optimization, never by episode duration.
    """
    if rewardScale <= 0:
        raise ValueError('Reward scale must be positive')
    reward = -config.stepSeconds
    if info.outcome in ('lives_exhausted', 'timeout'):
        horizon = config.maxEpisodeSteps * config.stepSeconds
        reward -= 2 * horizon - info.elapsedSeconds
    return reward / rewardScale
