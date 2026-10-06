"""Explicit planning-assisted deployment of the frozen junction DQN opponent."""
import math
import torch
from Source.Policies.DQNPacmanPolicy import DQNPacmanPolicy
from Source.Policies.HeuristicPacmanPolicy import HeuristicPacmanPolicy


class PlanningDQNPacmanPolicy(DQNPacmanPolicy):
    VERSION = 'planning-assisted-junction-double-dqn-v3'
    CLEAR_AREA_RADIUS = 96.0

    def selectAction(self, observation, epsilon=0.0):
        state = observation.state
        nearest = min(math.dist(state.agents[0].position, ghost.position) for ghost in state.agents[1:])
        if not state.ghostsEnabled or nearest > self.CLEAR_AREA_RADIUS:
            return HeuristicPacmanPolicy().selectAction(observation)
        return super().selectAction(observation, epsilon)


def loadEscapingPacman(path, seed=0):
    version = torch.load(path, map_location='cpu', weights_only=True)['policyVersion']
    policyType = PlanningDQNPacmanPolicy if version == PlanningDQNPacmanPolicy.VERSION else DQNPacmanPolicy
    return policyType.loadCheckpoint(path, seed)
