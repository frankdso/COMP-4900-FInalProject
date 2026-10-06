"""Immutable state snapshots; mutable actors remain private to the environment."""
from dataclasses import dataclass
from .Action import Action

Position = tuple[float, float]


@dataclass(frozen=True)
class AgentState:
    agentId: str
    position: Position
    node: Position
    target: Position
    direction: Action
    legalActions: tuple[Action, ...]
    decisionReady: bool
    pendingReverse: bool


@dataclass(frozen=True)
class GameState:
    agents: tuple[AgentState, ...]
    exits: tuple[Position, Position]
    lives: int
    stepCount: int
    elapsedSeconds: float
    ghostMode: str
    lifeElapsedSeconds: float
    modeElapsedSeconds: float
    modeIndex: int
    stepLimit: int
    ghostsEnabled: bool
    terminated: bool
    truncated: bool
    outcome: str | None
