"""Joint legal movement with parameters learned from independent practice games."""

from itertools import permutations
from math import dist

from Pivot.ValidationG.Routes import clearance, graph, pathToward, routeCosts


ORDERS = tuple(permutations(range(4)))
# Parameter bounds, in order: lead junctions, alternate lead, assignment persistence,
# collision preference, spacing preference, preference for the reachable exit.
RANGES = ((0, 5), (0, 5), (0, 84), (0, 5), (-1.5, 4), (-1, 1))


class ValidationGhostTeam:
    VERSION = 'independent-interception-search-v1'

    def __init__(self, parameters):
        if len(parameters) != len(RANGES) or any(not lo <= value <= hi
                for value, (lo, hi) in zip(parameters, RANGES, strict=True)):
            raise ValueError('Invalid independent ghost checkpoint parameters')
        self.parameters = tuple(parameters)
        self.reset()

    def reset(self):
        self.assignments = None
        self.lives = None

    def selectActions(self, observations):
        obs = observations['pacman']
        state = obs.state
        pac, *ghosts = state.agents
        if self.lives != state.lives:
            self.lives, self.assignments = state.lives, None
        if all(len(g.legalActions) == 1 for g in ghosts):
            return [g.legalActions[0] for g in ghosts]

        lead, alternate, persistence, contact, spread, exitPreference = self.parameters
        routes = [pathToward(obs.connections, pac.target, exit) for exit in state.exits]
        estimates = [routeCosts(obs.connections, 'pacman', exit).get((pac.target, 0), 2000)
                     for exit in state.exits]
        first = min(range(2), key=lambda i: estimates[i] + 80*exitPreference*(1-2*i))
        mainPath, otherPath = routes[first], routes[1-first]
        main = mainPath[min(round(lead), max(0, len(mainPath)-2))]
        other = otherPath[min(round(alternate), max(0, len(otherPath)-2))]
        targets = pac.node, pac.target, main, other
        distances = [[routeCosts(obs.connections, ghost.agentId, destination, True) for destination in targets]
                     for ghost in ghosts]
        costs = [
            [route.get((ghost.target, ghost.direction), 2000)
             + (persistence if self.assignments is not None and self.assignments[i] != role else 0)
             for role, route in enumerate(distances[i])]
            for i, ghost in enumerate(ghosts)]
        self.assignments = min(ORDERS, key=lambda order: sum(costs[i][j] for i, j in enumerate(order)))

        moves = []
        for i, ghost in enumerate(ghosts):
            if len(ghost.legalActions) == 1:
                moves.append(ghost.legalActions[0])
                continue
            links, _, _ = graph(obs.connections, ghost.agentId, True)
            assigned = distances[i][self.assignments[i]]
            def cost(action):
                destination, length = links[ghost.node][action]
                travel = length + assigned.get((destination, action), 2000)
                approach = min(clearance(ghost.position, destination, point)
                               for point in (pac.position, pac.target))
                crowding = sum(max(0, 40-dist(destination, other.target)) for other in ghosts if other != ghost)
                return travel - contact*max(0, 36-approach) + spread*crowding
            moves.append(min(ghost.legalActions, key=cost))
        return moves
