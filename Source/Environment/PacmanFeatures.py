"""Explicit full-state, candidate-action features for neural escaping Pac-Man."""
import math
import numpy as np
from Source.Environment.Action import Action, ACTION_ORDER
from Source.Policies.HeuristicPacmanPolicy import HeuristicPacmanPolicy
from Source.Policies.RouteGhostPolicy import getRouteDistances

PACMAN_FEATURE_COUNT = 29


def getPacmanFeatures(observation):
    actor = observation.state.agents[0]
    features = []
    mask = np.array(observation.actionMask, dtype=bool)
    if not actor.decisionReady:
        mask[-1] = False  # STAY aliases continuing mid-corridor; do not duplicate it.
    exitRoutes = [getRouteDistances(observation.connections, 'pacman', exit) for exit in observation.state.exits]
    currentExit = min(min(routes.get(endpoint, 1792)
                         + math.dist(actor.position, endpoint) for endpoint in (actor.node, actor.target))
                      for routes in exitRoutes)
    for action in ACTION_ORDER:
        if actor.decisionReady:
            destination = next((edge.destination for edge in observation.connections
                                if edge.origin == actor.node and edge.direction == int(action)
                                and 'pacman' in edge.allowedAgents), actor.position)
        else:
            destination = actor.node if action == -actor.direction else actor.target
        distances = [min(1792, routes.get(destination, 1792)) / 448 for routes in exitRoutes]
        ghosts = observation.state.agents[1:]
        nearest = min(math.dist(actor.position, ghost.position) for ghost in ghosts)
        edgeClearance = min(HeuristicPacmanPolicy.distanceToSegment(ghost.position, actor.position, destination) for ghost in ghosts)
        nearCount = sum(HeuristicPacmanPolicy.distanceToSegment(ghost.position, actor.position, destination) < 48 for ghost in ghosts)
        degree = sum(edge.origin == destination and edge.direction != 3 and 'pacman' in edge.allowedAgents for edge in observation.connections)
        clearance = HeuristicPacmanPolicy().getClearance(observation, destination)
        if not observation.state.ghostsEnabled:
            nearest = edgeClearance = clearance = 448
            nearCount = 0
        row = [*(value / 448 for value in actor.position), *(value / 448 for value in destination),
               *[float(action == direction) for direction in ACTION_ORDER], *distances, currentExit / 448,
               min(nearest, 448) / 448, min(clearance, 448) / 448, min(edgeClearance, 448) / 448, nearCount / 4,
               float(action == actor.direction), float(actor.direction != Action.STAY and action == -actor.direction),
               observation.state.lives / 5, observation.state.stepCount / observation.state.stepLimit, degree / 4,
               *[(p - q) / 448 for ghost in ghosts for p, q in zip(ghost.position, actor.position)]]
        if len(row) != PACMAN_FEATURE_COUNT:
            raise RuntimeError('Pac-Man feature schema mismatch')
        features.append(row)
    return np.array(features, dtype=np.float32), mask


def getExitPotential(observation):
    """Negative maze distance for undiscounted potential shaping; terminal is zero."""
    if observation.state.terminated or observation.state.truncated:
        return 0.0
    actor = observation.state.agents[0]
    distance = min(min(getRouteDistances(observation.connections, 'pacman', exit).get(endpoint, 1792)
                       + math.dist(actor.position, endpoint) for endpoint in (actor.node, actor.target))
                   for exit in observation.state.exits)
    return -distance / 448
