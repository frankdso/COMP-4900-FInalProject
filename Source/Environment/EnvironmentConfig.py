"""Explicit, reproducible configuration for the initial environment spike."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class EnvironmentConfig:
    mazeIndex: int = 0
    maxEpisodeSteps: int = 3600
    initialLives: int = 5
    stepSeconds: float = 1 / 30
    speedPixelsPerSecond: float = 100
    ghostsEnabled: bool = True
    inkyReleaseSeconds: float = 0
    clydeReleaseSeconds: float = 1
    ghostCapturePenaltySeconds: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.mazeIndex, bool) or not isinstance(self.mazeIndex, int) or self.mazeIndex not in (0, 1):
            raise ValueError("mazeIndex must be 0 or 1")
        if not isinstance(self.ghostsEnabled, bool):
            raise ValueError("ghostsEnabled must be a Boolean")
        for value in (self.initialLives, self.maxEpisodeSteps):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("Lives and step limit must be positive integers")
        if not (math.isfinite(self.stepSeconds) and 0 < self.stepSeconds <= 1 / 30):
            raise ValueError("stepSeconds must be positive and at most 1/30")
        if not (math.isfinite(self.speedPixelsPerSecond) and 0 < self.speedPixelsPerSecond * self.stepSeconds < 8):
            raise ValueError("Movement per step must be positive and below half a tile")
        for value in (self.inkyReleaseSeconds, self.clydeReleaseSeconds):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Release times must be finite and nonnegative")
        if not math.isfinite(self.ghostCapturePenaltySeconds) or self.ghostCapturePenaltySeconds < 0:
            raise ValueError("Ghost capture penalty must be finite and nonnegative")
