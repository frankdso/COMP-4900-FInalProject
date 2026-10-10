"""Shared candidate-action Q network; no movement rules or safety override."""
from torch import nn
from Source.Environment.PacmanTimeFeatures import FEATURE_COUNT


class PacmanTimeNetwork(nn.Sequential):
    def __init__(self) -> None:
        super().__init__(nn.Linear(FEATURE_COUNT, 128), nn.ReLU(),
                         nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))
