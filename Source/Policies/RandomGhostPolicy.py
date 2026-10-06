"""Seeded legal-action baseline, with no access to environment internals."""
import random
from Source.Environment.Action import Action, ACTION_ORDER
from Source.Environment.ObservationManager import AgentObservation


class RandomGhostPolicy:
    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def selectAction(self, observation: AgentObservation) -> Action:
        """Choose uniformly from the observation's legal mask."""
        return self._rng.choice([action for action, allowed in zip(ACTION_ORDER, observation.actionMask) if allowed])
