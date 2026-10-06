"""Shared linear softmax policy with legal masks and explicit ghost IDs."""
import json
import math
from pathlib import Path
import numpy as np

from Source.Environment.Action import Action, ACTION_ORDER
from Source.Environment.ObservationManager import AgentObservation

FEATURE_NAMES = ("bias", "towardPacmanX", "towardPacmanY", "pacmanDistance",
                 "exit0Distance", "exit1Distance", "teammateDistance", "continueDirection",
                 "up", "down", "left", "right", "blinky", "pinky", "inky", "clyde",
                 "blinkyExit0", "pinkyExit0", "inkyExit0", "clydeExit0",
                 "blinkyPacman", "pinkyPacman", "inkyPacman", "clydePacman")


class LearnedGhostPolicy:
    VERSION = "shared-linear-softmax-v1"
    FEATURE_NAMES = FEATURE_NAMES

    def __init__(self, seed: int = 0, weights=None) -> None:
        self._rng = np.random.default_rng(seed)
        self.weights = np.zeros(len(self.FEATURE_NAMES), dtype=np.float64) if weights is None else np.array(weights, dtype=np.float64, copy=True)
        if self.weights.shape != (len(self.FEATURE_NAMES),) or not np.all(np.isfinite(self.weights)):
            raise ValueError("Invalid learned ghost weights")

    def getFeatures(self, observation: AgentObservation, action: Action) -> np.ndarray:
        state = observation.state
        ghostIndex = next(index for index, actor in enumerate(state.agents) if actor.agentId == observation.agentId)
        ghost = state.agents[ghostIndex]
        destination = next((edge.destination for edge in observation.connections
                            if edge.origin == ghost.node and edge.direction == int(action)
                            and observation.agentId in edge.allowedAgents), ghost.position)
        pacman = state.agents[0].position
        scale = 448.0
        exitDistances = [math.dist(destination, position)/scale for position in state.exits]
        pacmanDistance = math.dist(destination, pacman)/scale
        teammateDistance = min(math.dist(destination, actor.position) for actor in state.agents[1:]
                               if actor.agentId != ghost.agentId)/scale
        role = [float(index == ghostIndex-1) for index in range(4)]
        return np.array([1.0, (pacman[0]-destination[0])/scale, (pacman[1]-destination[1])/scale,
                         pacmanDistance, *exitDistances, teammateDistance,
                         float(action == ghost.direction),
                         *[float(action == direction) for direction in ACTION_ORDER[:4]],
                         *role, *[value*exitDistances[0] for value in role],
                         *[value*pacmanDistance for value in role]], dtype=np.float64)

    def getDistribution(self, observation: AgentObservation):
        actions = tuple(action for action, allowed in zip(ACTION_ORDER, observation.actionMask) if allowed)
        if not actions:
            raise ValueError("No legal ghost action")
        features = np.stack([self.getFeatures(observation, action) for action in actions])
        logits = features @ self.weights
        probabilities = np.exp(logits - logits.max())
        probabilities /= probabilities.sum()
        return actions, features, probabilities

    def sampleAction(self, observation: AgentObservation) -> tuple[Action, np.ndarray]:
        legalActions = tuple(action for action, allowed in zip(ACTION_ORDER, observation.actionMask) if allowed)
        if len(legalActions) == 1:
            return legalActions[0], np.zeros_like(self.weights)
        actions, features, probabilities = self.getDistribution(observation)
        index = int(self._rng.choice(len(actions), p=probabilities))
        # Joint log-policy gradient is the sum over four agents and decision steps.
        gradient = features[index] - probabilities @ features
        return actions[index], gradient

    def selectAction(self, observation: AgentObservation) -> Action:
        return self.sampleAction(observation)[0]

    def saveCheckpoint(self, path: Path, metadata: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"policyVersion": self.VERSION, "featureNames": self.FEATURE_NAMES,
                                   "weights": self.weights.tolist(), "metadata": metadata}, indent=2), encoding="utf-8")

    @classmethod
    def loadCheckpoint(cls, path: Path, seed: int = 0):
        checkpoint = json.loads(path.read_text(encoding="utf-8"))
        if checkpoint["policyVersion"] != cls.VERSION or checkpoint["featureNames"] != list(cls.FEATURE_NAMES):
            raise ValueError("Incompatible ghost checkpoint")
        return cls(seed, checkpoint["weights"]), checkpoint["metadata"]
