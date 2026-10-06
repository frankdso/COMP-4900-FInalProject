"""Episodic shared-policy REINFORCE against a frozen Pac-Man policy."""
from dataclasses import dataclass, asdict
import hashlib
import math
from pathlib import Path
import numpy as np

from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanEnvironment import PacmanEnvironment, GHOST_IDS
from Source.Policies.HeuristicPacmanPolicy import HeuristicPacmanPolicy
from Source.Policies.LearnedGhostPolicy import LearnedGhostPolicy


@dataclass(frozen=True)
class GhostTrainingConfig:
    episodes: int = 1000
    seed: int = 7000
    learningRate: float = 0.02
    batchEpisodes: int = 20
    maxEpisodeSteps: int = 3600
    baselineRate: float = 0.05
    ghostCapturePenaltySeconds: float = 0.0

    def __post_init__(self):
        for value in (self.episodes, self.batchEpisodes, self.maxEpisodeSteps):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("Training episode counts must be positive integers")
        if not math.isfinite(self.learningRate) or self.learningRate <= 0:
            raise ValueError("Invalid learning rate")
        if not math.isfinite(self.baselineRate) or not 0 < self.baselineRate <= 1:
            raise ValueError("Invalid baseline rate")
        if not math.isfinite(self.ghostCapturePenaltySeconds) or self.ghostCapturePenaltySeconds < 0:
            raise ValueError("Invalid ghost capture penalty")


def getPacmanHash() -> str:
    path = Path(__file__).resolve().parents[1] / "Policies" / "HeuristicPacmanPolicy.py"
    return hashlib.sha256(path.read_bytes()).hexdigest()


class GhostTrainer:
    def __init__(self, config: GhostTrainingConfig, policy=None):
        self.config = config
        self.policy = LearnedGhostPolicy(config.seed) if policy is None else policy
        self.baselines = [0.0, 0.0]
        self.pacmanHash = getPacmanHash()

    def train(self, progress=None) -> list[dict]:
        rng = np.random.default_rng(self.config.seed + 1)
        gradientBatch = np.zeros_like(self.policy.weights)
        batchCount = 0
        results = []
        for episode in range(self.config.episodes):
            # Alternate mazes; placements follow the unmodified environment sampler.
            mazeIndex = episode % 2
            seed = int(rng.integers(0, 2**31))
            config = EnvironmentConfig(mazeIndex=mazeIndex, maxEpisodeSteps=self.config.maxEpisodeSteps,
                                       ghostCapturePenaltySeconds=self.config.ghostCapturePenaltySeconds)
            environment = PacmanEnvironment(config)
            pacman = HeuristicPacmanPolicy()
            episodeGradient = np.zeros_like(self.policy.weights)
            decisions = 0
            try:
                observations, _ = environment.reset(seed)
                while True:
                    actions = []
                    for name in GHOST_IDS:
                        action, gradient = self.policy.sampleAction(observations[name])
                        actions.append(action)
                        episodeGradient += gradient
                        decisions += int(len(observations[name].state.agents[GHOST_IDS.index(name)+1].legalActions) > 1)
                    observations, rewards, terminated, truncated, info = environment.step(
                        pacman.selectAction(observations["pacman"]), actions)
                    if terminated or truncated:
                        break
                # Constant rescaling of terminal credit to seconds; gamma=1.
                teamScoreSeconds = rewards["blinky"] * config.maxEpisodeSteps * config.stepSeconds
                advantage = teamScoreSeconds - self.baselines[mazeIndex]
                gradientBatch += advantage * episodeGradient
                batchCount += 1
                self.baselines[mazeIndex] += self.config.baselineRate * advantage
                if batchCount == self.config.batchEpisodes or episode + 1 == self.config.episodes:
                    gradient = gradientBatch / batchCount
                    norm = float(np.linalg.norm(gradient))
                    # Clip update norm for stability; no new reward shaping.
                    if norm > 10:
                        gradient *= 10 / norm
                    self.policy.weights += self.config.learningRate * gradient
                    gradientBatch.fill(0)
                    batchCount = 0
                results.append({"episode": episode, "mazeIndex": mazeIndex, **asdict(info),
                                "teamScoreSeconds": teamScoreSeconds, "decisions": decisions})
            finally:
                environment.close()
            if progress and (episode + 1) % 100 == 0:
                progress(results)
        if getPacmanHash() != self.pacmanHash:
            raise RuntimeError("Pac-Man changed during training")
        return results

    def saveCheckpoint(self, path: Path) -> None:
        self.policy.saveCheckpoint(path, {"trainingConfig": asdict(self.config),
            "pacmanVersion": HeuristicPacmanPolicy.VERSION, "pacmanHash": self.pacmanHash,
            "discount": 1.0, "baselines": self.baselines})
