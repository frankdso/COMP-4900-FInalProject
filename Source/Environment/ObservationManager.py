"""Full-state observations explicitly declare all execution-time information."""
from dataclasses import dataclass
from .Action import ACTION_ORDER
from .GameState import GameState, Position


@dataclass(frozen=True)
class MazeConnection:
    origin: Position
    destination: Position
    direction: int
    allowedAgents: tuple[str, ...]


@dataclass(frozen=True)
class AgentObservation:
    agentId: str
    state: GameState
    actionMask: tuple[bool, ...]
    connections: tuple[MazeConnection, ...]


class ObservationManager:
    @staticmethod
    def buildObservations(state: GameState, connections: tuple[MazeConnection, ...]) -> dict[str, AgentObservation]:
        """Return immutable shared full-state data and one legal mask per agent."""
        return {agent.agentId: AgentObservation(agent.agentId, state,
                    tuple(action in agent.legalActions for action in ACTION_ORDER), connections)
                for agent in state.agents}
