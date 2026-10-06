"""Dense redistribution of the exact terminal penalized ghost objective."""


def getGhostLearningReward(info, config):
    reward = config.stepSeconds
    if info.lifeLost:
        reward -= config.ghostCapturePenaltySeconds
    if info.outcome == 'lives_exhausted':
        reward -= info.elapsedSeconds  # Forfeit all delay on the last-life kill.
    return reward
