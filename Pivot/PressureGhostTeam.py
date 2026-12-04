

from functools import lru_cache
from heapq import heappop, heappush
from itertools import permutations
from math import dist

from Game.constants import PORTAL
from Pivot.FourRoleGhostTeam import CAPTURE_BUDGET, exitApproaches
from Source.Policies.HeuristicPacmanPolicy import HeuristicPacmanPolicy
from Source.Policies.RouteGhostPolicy import getRouteDistances


ROLE_ORDERS = tuple(permutations(range(4)))


@lru_cache(maxsize=128)
def movementEdges(connections):
    return {(edge.origin, edge.direction): edge.destination for edge in connections}


@lru_cache(maxsize=1024)
def orientedRoutes(connections, agentId, goal):

    edges = movementEdges(connections)
    outgoing = {}
    for edge in connections:
        if edge.direction != PORTAL and agentId in edge.allowedAgents:
            outgoing.setdefault(edge.origin, []).append(edge)
    reverse = {}
    for origin, allowed in outgoing.items():
        for heading in (0, 1, -1, 2, -2):
            forward = [edge for edge in allowed if edge.direction != -heading] or allowed
            for edge in forward:
                landing = edges.get((edge.destination, PORTAL), edge.destination)
                reverse.setdefault((landing, edge.direction), []).append(
                    ((origin, heading), dist(origin, edge.destination)))
    times = {(goal, h): 0.0 for h in (0, 1, -1, 2, -2)}
    pending = [(0.0, key) for key in times]
    while pending:
        cost, key = heappop(pending)
        if cost != times[key]:
            continue
        for previous, distance in reverse.get(key, ()):
            candidate = cost + distance
            if candidate < times.get(previous, float('inf')):
                times[previous] = candidate
                heappush(pending, (candidate, previous))
    return times


class PressureGhostTeam:
    def __init__(self, genes, momentum=False, safetyFirst=False, corridor=False, allOut=False):
        self.genes = tuple(genes)
        self.momentum = momentum
        self.safetyFirst = safetyFirst
        self.corridor = corridor
        self.allOut = allOut
        self.reset()

    def reset(self):
        self.initialLives = None
        self.lastLives = None
        self.assignment = None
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

        guardFar, spacing, avoidance, pressure, flank = self.genes
        captures = self.initialLives - state.lives
        mouths = exitApproaches(obs.connections, state.exits)
        pacRoutes = [getRouteDistances(obs.connections, 'pacman', point) for point in mouths]
        ordered = sorted(range(2), key=lambda i: pacRoutes[i].get(pac.target, 2048))
        guard = mouths[ordered[int(guardFar)]]
        exitDistance = pacRoutes[ordered[0]].get(pac.target, 2048) + dist(pac.position, pac.target)
        self.emergency = self.allOut or (captures < CAPTURE_BUDGET and exitDistance <= pressure)
        edges = movementEdges(obs.connections)
        lead = pac.target
        previous = pac.node
        approach = [lead]
        for _ in range(int(flank)):
            route = pacRoutes[ordered[0]]
            options = [edge.destination for edge in obs.connections if edge.origin == lead
                       and 'pacman' in edge.allowedAgents and edge.destination != previous
                       and edge.destination not in state.exits]
            if not options:
                break
            previous, lead = lead, min(options, key=lambda pos: route.get(pos, 2048))
            approach.append(lead)
        targets = guard, pac.node, pac.target, lead
        if self.corridor:
            targets = guard, approach[len(approach)//2], lead, pac.node
        if self.momentum:
            routes = [[orientedRoutes(obs.connections, g.agentId, target) for target in targets] for g in ghosts]
        else:
            routes = [[getRouteDistances(obs.connections, g.agentId, target) for target in targets] for g in ghosts]
        costs = [[route.get((g.target, int(g.direction)) if self.momentum else g.target, 2048)
                  + (48 if self.assignment is not None
                  and self.assignment[i] != role else 0) for role, route in enumerate(routes[i])]
                 for i, g in enumerate(ghosts)]
        self.assignment = min(ROLE_ORDERS, key=lambda roles: sum(costs[i][r] for i, r in enumerate(roles)))

        moves = []
        for i, ghost in enumerate(ghosts):
            if len(ghost.legalActions) == 1:
                moves.append(ghost.legalActions[0])
                continue
            role = self.assignment[i]
            route = routes[i][role]
            standoff = spacing if captures < CAPTURE_BUDGET else max(48, spacing)
            teammates = [g.target for j, g in enumerate(ghosts) if j != i]
            def cost(action):
                dest = edges.get((ghost.node, int(action)), ghost.target)
                landing = edges.get((dest, PORTAL), dest)
                key = (landing, int(action)) if self.momentum else dest
                routeCost = dist(ghost.position, dest) + route.get(key, 2048)
                clearance = min(HeuristicPacmanPolicy.distanceToSegment(point, ghost.position, dest)
                                for point in (pac.position, pac.target))
                collisionCost = 0.0 if self.emergency else avoidance * max(0.0, standoff - clearance)
                crowding = sum(max(0.0, 48 - dist(dest, other)) for other in teammates)
                collisionRisk = 0.0
                if self.safetyFirst and not self.emergency:
                    pacEnd = HeuristicPacmanPolicy.projectedPosition(pac.position, pac.target, 48)
                    ghostEnd = HeuristicPacmanPolicy.projectedPosition(ghost.position, dest, 48)
                    start = tuple(p-g for p, g in zip(pac.position, ghost.position))
                    stop = tuple(p-g for p, g in zip(pacEnd, ghostEnd))
                    margin = HeuristicPacmanPolicy.distanceToSegment((0, 0), start, stop)
                    collisionRisk = max(0.0, 24 - margin)
                return (collisionRisk, routeCost + collisionCost + crowding)
            moves.append(min(ghost.legalActions, key=cost))
        return moves
