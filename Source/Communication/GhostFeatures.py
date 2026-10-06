"""Documented intent-conditioned actor inputs and a global team critic input."""
import math
import numpy as np
from Source.Environment.Action import ACTION_ORDER
from Source.Environment.PacmanEnvironment import GHOST_IDS
from Source.Policies.RouteGhostPolicy import RouteGhostPolicy, getRouteDistances
from Source.Policies.HeuristicPacmanPolicy import HeuristicPacmanPolicy

SENDER_FEATURE_COUNT = 29
ACTOR_FEATURE_COUNT = 46
CRITIC_FEATURE_COUNT = 44


def getSenderFeatures(observation, messages):
    index = GHOST_IDS.index(observation.agentId)
    actor = observation.state.agents[index + 1]
    routes = [getRouteDistances(observation.connections, observation.agentId, exit) for exit in observation.state.exits]
    distances = [min(1792, routes.get(actor.target, 1792) + math.dist(actor.position, actor.target)) / 448 for routes in routes]
    row = [*(value / 448 for value in actor.position), *(value / 448 for value in observation.state.agents[0].position),
           *[value / 448 for exit in observation.state.exits for value in exit], *distances,
           *[float(index == candidate) for candidate in range(4)],
           *[float(messages[other] == intent) for other in range(4) if other != index for intent in range(3)],
           *[(p - q) / 448 for other, ghost in enumerate(observation.state.agents[1:]) if other != index
             for p, q in zip(ghost.position, actor.position)]]
    if len(row) != SENDER_FEATURE_COUNT:
        raise RuntimeError('Sender schema mismatch')
    return np.array(row, dtype=np.float32)


def getGhostActionFeatures(observation, messages):
    index = GHOST_IDS.index(observation.agentId)
    own = messages[index]
    counts = [sum(message == intent for other, message in enumerate(messages) if other != index) / 3 for intent in range(3)]
    mask = np.array(observation.actionMask, dtype=bool)
    rows = []
    core = RouteGhostPolicy()
    actor = observation.state.agents[index + 1]
    pacman = observation.state.agents[0]
    for action, allowed in zip(ACTION_ORDER, mask):
        if not allowed:
            rows.append(np.zeros(ACTOR_FEATURE_COUNT, dtype=np.float32))
            continue
        base = core.getFeatures(observation, action)
        # The actor can learn to pursue its announced exit, spread out or ignore it.
        extras = [*[float(own == intent) for intent in range(3)], *counts,
                  base[25] * float(own == 0), base[26] * float(own == 1), base[24] * float(own == 2),
                  counts[0] * base[25], counts[1] * base[26]]
        destination = next((edge.destination for edge in observation.connections
                            if edge.origin == actor.node and edge.direction == int(action)
                            and observation.agentId in edge.allowedAgents), actor.target)
        ghostEnd = HeuristicPacmanPolicy.projectedPosition(actor.position, destination)
        pacmanEnd = HeuristicPacmanPolicy.projectedPosition(pacman.position, pacman.target)
        start = tuple(p - g for p, g in zip(pacman.position, actor.position))
        end = tuple(p - g for p, g in zip(pacmanEnd, ghostEnd))
        forecast = HeuristicPacmanPolicy.distanceToSegment((0, 0), start, end)
        corridor = HeuristicPacmanPolicy.distanceToSegment(pacman.position, actor.position, destination)
        extras += [*[float(pacman.direction == direction) for direction in ACTION_ORDER[:4]],
                   min(forecast, 64) / 64, min(corridor, 96) / 96]
        rows.append(np.concatenate((base, extras)))
    values = np.array(rows, dtype=np.float32)
    if values.shape != (5, ACTOR_FEATURE_COUNT):
        raise RuntimeError('Ghost actor schema mismatch')
    return values, mask


def getCriticFeatures(observation, messages):
    state = observation.state
    row = [*[value / 448 for actor in state.agents for value in actor.position],
           *[value / 448 for actor in state.agents for value in actor.target],
           *[int(actor.direction) / 2 for actor in state.agents],
           *[value / 448 for exit in state.exits for value in exit],
           state.lives / 5, state.stepCount / state.stepLimit, float(state.ghostMode == 'chase'),
           *[float(message == intent) for message in messages for intent in range(3)]]
    if len(row) != CRITIC_FEATURE_COUNT:
        raise RuntimeError('Critic schema mismatch')
    return np.array(row, dtype=np.float32)
