"""Dense training score, separate from the preserved terminal Baseline v1 score."""


def getPacmanLearningReward(info, config, potentialBefore, potentialAfter):
    """Escape dominates failure; saved lives dominate total bounded time cost.

    Undiscounted potential differences telescope to a fixed start-state offset.
    Failure receives an additional -10 here, explicitly unlike Baseline v1's zero.
    """
    reward = -config.stepSeconds / (config.maxEpisodeSteps * config.stepSeconds)
    if info.lifeLost:
        reward -= 2.0
    if info.outcome == 'escaped':
        reward += 2.0 * config.initialLives
    elif info.outcome in ('timeout', 'lives_exhausted'):
        reward -= 10.0
    return reward + potentialAfter - potentialBefore
