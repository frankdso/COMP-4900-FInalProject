"""Deep RL control at nodes and bounded corridor intervals; frozen inference."""
from pathlib import Path
import numpy as np
import torch

from Source.Environment.Action import Action, ACTION_ORDER
from Source.Environment.ObservationManager import AgentObservation
from Source.Environment.PacmanTimeFeatures import FEATURE_NAMES, getPacmanTimeFeatures
from Source.Networks.PacmanTimeNetwork import PacmanTimeNetwork


class PacmanTimePolicy:
    VERSION = 'time-objective-double-dqn-v1'

    def __init__(self, seed: int = 0, decisionSteps: int = 3, device: str = 'cpu') -> None:
        if decisionSteps < 1:
            raise ValueError('Decision interval must be positive')
        torch.manual_seed(seed)
        self.device = torch.device(device)
        self.network = PacmanTimeNetwork().to(self.device).eval()
        self.rng = np.random.default_rng(seed)
        self.decisionSteps = decisionSteps
        self.reset()

    def reset(self) -> None:
        self.nextDecision = 0
        self.lastLives: int | None = None
        self.decisionPosition: tuple[float, float] | None = None
        self.heldAction = Action.STAY

    def shouldDecide(self, observation: AgentObservation) -> bool:
        state = observation.state
        actor = state.agents[0]
        return (state.stepCount >= self.nextDecision or state.lives != self.lastLives
                or (actor.decisionReady and actor.position != self.decisionPosition)
                or self.heldAction not in actor.legalActions)

    def holdAction(self, observation: AgentObservation, action: Action) -> None:
        if action not in observation.state.agents[0].legalActions:
            raise ValueError('Cannot hold an illegal action')
        self.heldAction = action
        self.nextDecision = observation.state.stepCount + self.decisionSteps
        self.lastLives = observation.state.lives
        self.decisionPosition = observation.state.agents[0].position

    def selectFromFeatures(self, features: np.ndarray, mask: np.ndarray, epsilon: float = 0.0) -> Action:
        legal = np.flatnonzero(mask)
        if not len(legal) or not 0 <= epsilon <= 1:
            raise ValueError('Invalid action mask or exploration probability')
        if self.rng.random() < epsilon:
            index = int(self.rng.choice(legal))
        else:
            with torch.no_grad():
                values = self.network(torch.tensor(features.tolist(), device=self.device)).flatten().cpu().tolist()
            index = max(legal, key=lambda candidate: values[candidate])
        return ACTION_ORDER[index]

    def selectAction(self, observation: AgentObservation, epsilon: float = 0.0) -> Action:
        if self.shouldDecide(observation):
            features, mask = getPacmanTimeFeatures(observation)
            self.holdAction(observation, self.selectFromFeatures(features, mask, epsilon))
            return self.heldAction
        # A reverse proposal is executed once; holding it means continuing in the
        # new direction, not reversing again on each simulation frame.
        actor = observation.state.agents[0]
        return self.heldAction if actor.decisionReady else actor.direction

    def saveCheckpoint(self, path: Path, metadata: dict) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f'Refusing to overwrite checkpoint: {path}')
        torch.save({'policyVersion': self.VERSION, 'features': list(FEATURE_NAMES),
                    'decisionSteps': self.decisionSteps,
                    'stateDict': {name: value.detach().cpu() for name, value in self.network.state_dict().items()},
                    'metadata': metadata}, path)

    @classmethod
    def loadCheckpoint(cls, path: Path, seed: int = 0, device: str = 'cpu') -> tuple['PacmanTimePolicy', dict]:
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint['policyVersion'] != cls.VERSION or checkpoint['features'] != list(FEATURE_NAMES):
            raise ValueError('Incompatible Pac-Man time checkpoint')
        policy = cls(seed, checkpoint['decisionSteps'], device)
        policy.network.load_state_dict(checkpoint['stateDict'])
        return policy, checkpoint['metadata']
