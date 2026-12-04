"""Bounded terminal scores for the undiscounted reward-design spike."""
from .EnvironmentConfig import EnvironmentConfig


class RewardManager:
    def __init__(self, config: EnvironmentConfig) -> None:
        self.config = config

    def calculateRewards(self, captures: int, outcome: str | None,
                         stepCount: int) -> dict[str, float]:
        """Emit once at episode end. Training must use gamma=1 for these scores.

        A successful escape scores above every failure; one saved life outweighs
        the entire time range. Ghosts share delay credit, forfeited on game-over.
        """
        if not 0 <= captures <= self.config.initialLives:
            raise ValueError("Invalid capture count")
        if not 0 <= stepCount <= self.config.maxEpisodeSteps:
            raise ValueError("Invalid episode step count")
        if outcome not in (None, "escaped", "timeout", "lives_exhausted"):
            raise ValueError("Unknown episode outcome")
        if outcome == "escaped" and captures >= self.config.initialLives:
            raise ValueError("Escape requires a remaining life")
        elapsedFraction = stepCount / self.config.maxEpisodeSteps
        pacmanReward = 0.0
        ghostReward = 0.0
        if outcome == "escaped":
            pacmanReward = 2 * (self.config.initialLives - captures) - elapsedFraction
            ghostReward = elapsedFraction
        elif outcome == "timeout":
            ghostReward = elapsedFraction
        if outcome is not None:
            horizonSeconds = self.config.maxEpisodeSteps * self.config.stepSeconds
            ghostReward -= captures * self.config.ghostCapturePenaltySeconds / horizonSeconds
        return {"pacman": pacmanReward, **{name: ghostReward for name in
                ("blinky", "pinky", "inky", "clyde")}}
