"""Frozen-evaluation Double-DQN actor over legal candidate-action features."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from Source.Environment.Action import ACTION_ORDER
from Source.Environment.PacmanFeatures import getPacmanFeatures, PACMAN_FEATURE_COUNT
from Source.Policies.HeuristicPacmanPolicy import HeuristicPacmanPolicy


def makeQNetwork():
    return nn.Sequential(nn.Linear(PACMAN_FEATURE_COUNT, 64), nn.Tanh(),
                         nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))


class DQNPacmanPolicy:
    VERSION = 'junction-double-dqn-reactive-v2'

    def __init__(self, seed=0, network=None):
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        self.network = makeQNetwork() if network is None else network
        self.network.eval()
        self.rng = np.random.default_rng(seed)

    def selectAction(self, observation, epsilon=0.0):
        if not observation.state.agents[0].decisionReady:
            return HeuristicPacmanPolicy().selectAction(observation)
        features, mask = getPacmanFeatures(observation)
        return self.selectFromFeatures(features, mask, epsilon)

    def selectFromFeatures(self, features, mask, epsilon=0.0):
        legal = np.flatnonzero(mask)
        if epsilon and self.rng.random() < epsilon:
            index = int(self.rng.choice(legal))
        else:
            with torch.no_grad():
                values = self.network(torch.tensor(features.tolist(), dtype=torch.float32)).flatten().tolist()
            index = max(legal, key=lambda candidate: values[candidate])
        return ACTION_ORDER[index]

    def saveCheckpoint(self, path, metadata):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'policyVersion': self.VERSION, 'featureCount': PACMAN_FEATURE_COUNT,
                    'stateDict': self.network.state_dict(), 'metadata': metadata}, path)

    @classmethod
    def loadCheckpoint(cls, path, seed=0):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint['policyVersion'] != cls.VERSION or checkpoint['featureCount'] != PACMAN_FEATURE_COUNT:
            raise ValueError('Incompatible Pac-Man checkpoint')
        policy = cls(seed)
        policy.network.load_state_dict(checkpoint['stateDict'])
        policy.network.eval()
        return policy, checkpoint['metadata']
