"""Initial exit-navigation baseline; not a trained or optimal Pac-Man."""
import heapq
import math

from Source.Environment.Action import Action
from Source.Environment.GameState import Position
from Source.Environment.ObservationManager import AgentObservation


class HeuristicPacmanPolicy:
    VERSION = "reactive-risk-v3"

    def __init__(self, dangerCost: float = 48) -> None:
        if not math.isfinite(dangerCost) or dangerCost < 0:
            raise ValueError("dangerCost must be finite and nonnegative")
        self.dangerCost = dangerCost

    @staticmethod
    def distanceToSegment(position: Position, origin: Position, destination: Position) -> float:
        """Measure corridor proximity; clamp projection to the edge endpoints."""
        delta = tuple(b - a for a, b in zip(origin, destination))
        lengthSquared = sum(value * value for value in delta)
        if lengthSquared == 0:
            return math.dist(position, origin)
        fraction = max(0.0, min(1.0, sum((p-a)*d for p,a,d in zip(position, origin, delta)) / lengthSquared))
        return math.dist(position, tuple(a + fraction*d for a,d in zip(origin, delta)))

    @staticmethod
    def projectedPosition(position: Position, target: Position, distance: float = 24) -> Position:
        remaining = math.dist(position, target)
        fraction = min(1.0, distance / remaining) if remaining else 0.0
        return tuple(a + fraction*(b-a) for a,b in zip(position, target))

    def getClearance(self, observation: AgentObservation, destination: Position) -> float:
        """Short equal-speed forecast stops at observed targets; future turns unknown."""
        pacman = observation.state.agents[0]
        forecastDistance = min(24.0, math.dist(pacman.position, destination))
        pacmanEnd = self.projectedPosition(pacman.position, destination, forecastDistance)
        clearance = float("inf")
        for ghost in observation.state.agents[1:]:
            ghostEnd = self.projectedPosition(ghost.position, ghost.target, forecastDistance)
            start = tuple(p-g for p,g in zip(pacman.position, ghost.position))
            end = tuple(p-g for p,g in zip(pacmanEnd, ghostEnd))
            clearance = min(clearance, self.distanceToSegment((0.0, 0.0), start, end))
        return clearance

    def selectAction(self, observation: AgentObservation) -> Action:
        """Plan to either exit using path length plus whole-corridor ghost risk."""
        pacman = observation.state.agents[0]
        if not pacman.decisionReady:
            if observation.state.ghostsEnabled and self.dangerCost > 0:
                forward = self.getClearance(observation, pacman.target)
                backward = self.getClearance(observation, pacman.node)
                reverse = Action(-pacman.direction)
                if forward < 18 and backward > forward + 8 and reverse in pacman.legalActions:
                    return reverse
            return pacman.direction
        edges = {}
        for edge in observation.connections:
            if "pacman" in edge.allowedAgents:
                edges.setdefault(edge.origin, []).append(edge)
        pending = [(0.0, pacman.node, None)]
        best = {pacman.node: 0.0}
        while pending:
            cost, node, firstDirection = heapq.heappop(pending)
            if cost > best[node]:
                continue
            if node in observation.state.exits and firstDirection is not None:
                return firstDirection
            for edge in edges.get(node, ()):
                if firstDirection is None and edge.direction == 3:
                    continue  # Arrival already teleports; PORTAL is not a selectable action.
                danger = 0.0
                if observation.state.ghostsEnabled:
                    # Portals jump between endpoints, not through intervening walls.
                    danger = sum(self.dangerCost for ghost in observation.state.agents[1:]
                                 if (math.dist(edge.destination, ghost.position) if edge.direction == 3
                                     else self.distanceToSegment(ghost.position, edge.origin, edge.destination)) < 48)
                distance = 16 if edge.direction == 3 else math.dist(edge.origin, edge.destination)
                nextCost = cost + distance + danger
                if nextCost < best.get(edge.destination, float("inf")):
                    best[edge.destination] = nextCost
                    direction = firstDirection if firstDirection is not None else Action(edge.direction)
                    heapq.heappush(pending, (nextCost, edge.destination, direction))
        return Action.STAY
