"""Linear policy with maze-path features; no prescribed interception roles."""
from functools import lru_cache
import heapq
import math
import numpy as np

from Source.Policies.LearnedGhostPolicy import LearnedGhostPolicy, FEATURE_NAMES


@lru_cache(maxsize=512)
def getRouteDistances(connections, agentId, target):
    """Shortest directed paths to a node, respecting actor access restrictions."""
    reverse = {}
    for edge in connections:
        if agentId in edge.allowedAgents:
            cost = 16.0 if edge.direction == 3 else math.dist(edge.origin, edge.destination)
            reverse.setdefault(edge.destination, []).append((edge.origin, cost))
    distances = {target: 0.0}
    pending = [(0.0, target)]
    while pending:
        distance, node = heapq.heappop(pending)
        if distance != distances[node]:
            continue
        for origin, cost in reverse.get(node, ()):
            candidate = distance + cost
            if candidate < distances.get(origin, float('inf')):
                distances[origin] = candidate
                heapq.heappush(pending, (candidate, origin))
    return distances


class RouteGhostPolicy(LearnedGhostPolicy):
    VERSION = "shared-route-linear-softmax-v1"
    FEATURE_NAMES = FEATURE_NAMES + ("routePacman", "routeExit0", "routeExit1",
                                    "routeTeammate", "junctionDegree")

    def getFeatures(self, observation, action):
        basic = super().getFeatures(observation, action)
        actor = next(actor for actor in observation.state.agents if actor.agentId == observation.agentId)
        destination = next((edge.destination for edge in observation.connections
                            if edge.origin == actor.node and edge.direction == int(action)
                            and observation.agentId in edge.allowedAgents), actor.target)
        def routeToActor(other):
            # Approximate reach to a moving actor via either corridor endpoint.
            return min(getRouteDistances(observation.connections, observation.agentId, endpoint).get(destination, float('inf'))
                       + math.dist(endpoint, other.position) for endpoint in (other.node, other.target))
        pacmanDistance = routeToActor(observation.state.agents[0])
        exitDistances = [getRouteDistances(observation.connections, observation.agentId, exit).get(destination, float('inf'))
                         for exit in observation.state.exits]
        teammateDistance = min(routeToActor(other) for other in observation.state.agents[1:]
                               if other.agentId != observation.agentId)
        degree = sum(edge.origin == destination and edge.direction != 3 and observation.agentId in edge.allowedAgents
                     for edge in observation.connections)
        # Cap inaccessible paths at four screen widths, with the same fixed scale.
        routes = [min(value, 1792.0) / 448.0 for value in (pacmanDistance, *exitDistances, teammateDistance)]
        return np.concatenate((basic, np.array([*routes, degree / 4.0])))
