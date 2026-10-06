"""Read-only movement measurements, including capture/portal arrival frames."""
from dataclasses import dataclass
import math
from Source.Environment.Action import Action
from Source.Environment.ObservationManager import AgentObservation


@dataclass
class BehaviorMetrics:
    traveledPixels: float = 0.0
    stationarySteps: int = 0
    reversals: int = 0
    captureFreeSteps: int = 0

    def recordAction(self, observation: AgentObservation, action: Action, stepDistance: float) -> None:
        pacman = observation.state.agents[0]
        if pacman.direction != Action.STAY and action == Action(-pacman.direction):
            self.reversals += 1
        if pacman.decisionReady:
            if action == Action.STAY:
                self.stationarySteps += 1
                return
            destination = next(edge.destination for edge in observation.connections
                               if edge.origin == pacman.node and edge.direction == int(action)
                               and "pacman" in edge.allowedAgents)
        else:
            destination = pacman.node if action == Action(-pacman.direction) else pacman.target
        # Account for physical movement before any respawn or portal jump.
        self.traveledPixels += min(stepDistance, math.dist(pacman.position, destination))
