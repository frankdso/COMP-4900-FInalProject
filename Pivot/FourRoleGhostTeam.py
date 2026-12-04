"""Scripted two-guard, pursuer and cutoff team for the capture-budget experiment."""

from functools import lru_cache
from itertools import permutations
import math

from Pivot.AuditG1JunctionTurns import projectedJunction
from Source.Environment.PacmanTimeFeatures import getExitDistance
from Source.Policies.HeuristicPacmanPolicy import HeuristicPacmanPolicy
from Source.Policies.RouteGhostPolicy import getRouteDistances


ROLES = ('leftGuard', 'rightGuard', 'pursuer', 'cutoff')
CAPTURE_BUDGET = 2
EMERGENCY_DISTANCE = 100
SWITCH_COST = 32


@lru_cache(maxsize=64)
def exitApproaches(connections, exits):
    approaches = []
    for exitPoint in exits:
        mouths = {edge.origin for edge in connections if edge.destination == exitPoint and 'pacman' in edge.allowedAgents}
        if len(mouths) != 1:
            raise ValueError('Expected one approach per exit')
        approaches.append(mouths.pop())
    return tuple(approaches)


def canSpendCapture(captures, exitDistance):
    return captures < CAPTURE_BUDGET and exitDistance <= EMERGENCY_DISTANCE


class FourRoleGhostTeam:
    """Use visible positions and legal moves to allocate jobs at junctions."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.initialLives = None
        self.lastLives = None
        self.assignment = None
        self.roleTargets = None
        self.emergency = False

    def selectActions(self, observations):
        obs = observations['pacman']
        state = obs.state
        pac, *ghosts = state.agents
        if self.initialLives is None:
            self.initialLives = state.lives
        if state.lives != self.lastLives:
            self.assignment = None
            self.lastLives = state.lives
        if self.assignment is not None and all(len(g.legalActions) == 1 for g in ghosts):
            return [g.legalActions[0] for g in ghosts]

        self.emergency = canSpendCapture(self.initialLives - state.lives, getExitDistance(obs))
        mouths = exitApproaches(obs.connections, state.exits)
        cutoff = projectedJunction(obs.connections, pac.target, state.exits)
        if cutoff is None:
            cutoff = min(mouths, key=lambda m: getRouteDistances(obs.connections, 'pacman', m).get(pac.target, math.inf))
        targets = (*mouths, pac.node, cutoff)
        self.roleTargets = targets
        routes = [[getRouteDistances(obs.connections, g.agentId, t) for t in targets] for g in ghosts]
        costs = [[route.get(g.target, 100000) + (SWITCH_COST if self.assignment and self.assignment[i] != role else 0)
                  for role, route in enumerate(routes[i])] for i,g in enumerate(ghosts)]
        self.assignment = min(permutations(range(4)), key=lambda roles: sum(costs[i][r] for i,r in enumerate(roles)))
        pacEnd = HeuristicPacmanPolicy.projectedPosition(pac.position, pac.target)
        moves = []
        for i, ghost in enumerate(ghosts):
            if len(ghost.legalActions) == 1:
                moves.append(ghost.legalActions[0])
                continue
            route = routes[i][self.assignment[i]]
            destinations = {edge.direction: edge.destination for edge in obs.connections
                            if edge.origin == ghost.node and edge.direction in ghost.legalActions}

            def moveCost(action):
                dest = destinations[action]
                ghostEnd = HeuristicPacmanPolicy.projectedPosition(ghost.position, dest)
                start = tuple(p-g for p,g in zip(pac.position, ghost.position))
                end = tuple(p-g for p,g in zip(pacEnd, ghostEnd))
                clearance = HeuristicPacmanPolicy.distanceToSegment((0,0), start, end)
                travel = math.dist(ghost.position, dest) + route.get(dest, 100000)
                if self.emergency:
                    return (0 if clearance <= 10 else 1, travel)
                corridor = HeuristicPacmanPolicy.distanceToSegment(pac.position, ghost.position, dest)
                return (max(0, 24-clearance, 12-corridor), travel)

            moves.append(min(ghost.legalActions, key=moveCost))
        return moves
