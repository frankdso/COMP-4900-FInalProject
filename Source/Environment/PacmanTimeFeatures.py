"""Versioned full-state candidate features for time-minimizing Pac-Man only.

Outputs: float32 (5, FEATURE_COUNT), Boolean (5,) in ACTION_ORDER. Pixel
coordinates/distances use 448 as scale; directions use ACTION_ORDER one-hot.
Ghost observations contain current motion, never policy internals/future turns.
"""
from functools import lru_cache
import math
import numpy as np

from Source.Environment.Action import Action, ACTION_ORDER
from Source.Environment.GameState import Position
from Source.Environment.ObservationManager import AgentObservation, MazeConnection
from Source.Policies.HeuristicPacmanPolicy import HeuristicPacmanPolicy
from Source.Policies.RouteGhostPolicy import getRouteDistances

POSITION_SCALE = 448.0
MAX_ROUTE = 1792.0
BASE_FEATURE_NAMES = (
    'pacmanX', 'pacmanY', 'destinationX', 'destinationY',
    'actionUp', 'actionDown', 'actionLeft', 'actionRight', 'actionStay',
    'exitAX', 'exitAY', 'exitBX', 'exitBY', 'routeA', 'routeB',
    'edgeLength', 'progress', 'lives', 'timeFraction', 'ghostsEnabled',
    'continue', 'reverse', 'decisionReady', 'degree', 'scatter',
    'lifeTime', 'modeTime', 'pendingReverse',
)
GHOST_FEATURE_NAMES = (
    'relativeX', 'relativeY', 'targetX', 'targetY', 'nodeX', 'nodeY',
    'up', 'down', 'left', 'right', 'stay', 'decisionReady', 'pendingReverse',
    'distance', 'corridorClearance', 'motionClearance', 'exitADistance', 'exitBDistance',
)
FEATURE_NAMES = BASE_FEATURE_NAMES + tuple(
    f'{name}:{feature}' for name in ('blinky', 'pinky', 'inky', 'clyde')
    for feature in GHOST_FEATURE_NAMES)
FEATURE_COUNT = len(FEATURE_NAMES)


@lru_cache(maxsize=64)
def getPacmanEdges(connections: tuple[MazeConnection, ...]) -> dict:
    """Index only permitted observed connections, without modifying the maze."""
    return {(edge.origin, edge.direction): edge.destination for edge in connections
            if 'pacman' in edge.allowedAgents}


def getExitDistance(observation: AgentObservation) -> float:
    """Observed shortest graph-distance estimate, including current edge travel."""
    actor = observation.state.agents[0]
    return min(getRouteDistances(observation.connections, 'pacman', exit).get(endpoint, MAX_ROUTE)
               + math.dist(actor.position, endpoint)
               for exit in observation.state.exits for endpoint in (actor.node, actor.target))


def getTimePotential(observation: AgentObservation, speed: float, rewardScale: float) -> float:
    """Terminal-zero potential; its differences telescope at gamma=1."""
    if observation.state.terminated or observation.state.truncated:
        return 0.0
    return -getExitDistance(observation) / (speed * rewardScale)


def getPacmanTimeFeatures(observation: AgentObservation) -> tuple[np.ndarray, np.ndarray]:
    """Describe each legal candidate; alias STAY is masked between nodes."""
    state = observation.state
    actor = state.agents[0]
    edges = getPacmanEdges(observation.connections)
    routes = [getRouteDistances(observation.connections, 'pacman', exit) for exit in state.exits]
    currentDistance = getExitDistance(observation)
    mask = np.array(observation.actionMask, dtype=bool)
    if not actor.decisionReady:
        mask[-1] = False
    rows = []
    for action in ACTION_ORDER:
        destination: Position = (edges.get((actor.node, int(action)), actor.position)
                                 if actor.decisionReady else
                                 actor.node if action == -actor.direction else actor.target)
        edgeLength = math.dist(actor.position, destination)
        distances = [min(MAX_ROUTE, route.get(destination, MAX_ROUTE) + edgeLength) for route in routes]
        degree = sum((destination, int(direction)) in edges for direction in ACTION_ORDER[:-1])
        row = [*(value / POSITION_SCALE for value in (*actor.position, *destination)),
               *(float(action == direction) for direction in ACTION_ORDER),
               *(value / POSITION_SCALE for exit in state.exits for value in exit),
               *(value / POSITION_SCALE for value in distances), edgeLength / POSITION_SCALE,
               (currentDistance - min(distances)) / POSITION_SCALE,
               state.lives / 5.0, state.stepCount / state.stepLimit, float(state.ghostsEnabled),
               float(action == actor.direction), float(actor.direction != Action.STAY and action == -actor.direction),
               float(actor.decisionReady), degree / 4.0, float(state.ghostMode == 'scatter'),
               state.lifeElapsedSeconds / 120.0, state.modeElapsedSeconds / 20.0, float(actor.pendingReverse)]
        forecastDistance = min(24.0, edgeLength)
        pacmanEnd = HeuristicPacmanPolicy.projectedPosition(actor.position, destination, forecastDistance)
        for ghost in state.agents[1:]:
            if not state.ghostsEnabled:
                row.extend([0.0] * len(GHOST_FEATURE_NAMES))
                continue
            ghostEnd = HeuristicPacmanPolicy.projectedPosition(ghost.position, ghost.target, forecastDistance)
            start = tuple(p - g for p, g in zip(actor.position, ghost.position))
            end = tuple(p - g for p, g in zip(pacmanEnd, ghostEnd))
            row.extend([
                *((g - p) / POSITION_SCALE for g, p in zip(ghost.position, actor.position)),
                *(value / POSITION_SCALE for value in (*ghost.target, *ghost.node)),
                *(float(ghost.direction == direction) for direction in ACTION_ORDER),
                float(ghost.decisionReady), float(ghost.pendingReverse),
                math.dist(actor.position, ghost.position) / POSITION_SCALE,
                HeuristicPacmanPolicy.distanceToSegment(ghost.position, actor.position, destination) / POSITION_SCALE,
                HeuristicPacmanPolicy.distanceToSegment((0.0, 0.0), start, end) / POSITION_SCALE,
                *(math.dist(ghost.position, exit) / POSITION_SCALE for exit in state.exits)])
        rows.append(row)
    features = np.asarray(rows, dtype=np.float32)
    if features.shape != (5, FEATURE_COUNT) or not np.isfinite(features).all() or not mask.any():
        raise ValueError('Invalid Pac-Man feature shape, values, or action mask')
    return features, mask
