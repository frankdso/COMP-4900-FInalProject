"""New practice and calibration opponents for G, with no learned checkpoint dependencies."""

import heapq
from math import dist
import random

from Source.Environment.Action import Action
from Pivot.ValidationG.Routes import clearance, graph, routeCosts


PRACTICE = ('direct', 'detour', 'switch')
CALIBRATION = ('fixedExit', 'avoidTraffic', 'fallbackExit')


class PracticePacman:
    def __init__(self, style, seed):
        self.style = style
        self.rng = random.Random(seed)
        self.wanted = None
        self.lives = None
        self.visits = {}

    def selectAction(self, observation):
        state = observation.state
        pac, *ghosts = state.agents
        if not pac.decisionReady:
            return pac.direction
        if state.lives != self.lives:
            self.lives, self.wanted = state.lives, None
            self.visits.clear()
        links, _, _ = graph(observation.connections, 'pacman')
        routes = [routeCosts(observation.connections, 'pacman', target) for target in state.exits]
        self.visits[pac.node] = self.visits.get(pac.node, 0)+1
        if self.wanted is None:
            self.wanted = min(range(2), key=lambda i: routes[i].get((pac.node, 0), 2000))
        if self.style == 'switch' and self.visits[pac.node] in (2, 4):
            self.wanted = 1-self.wanted
        risk = {'direct': 0, 'detour': 9, 'switch': 6}[self.style]
        def score(action):
            destination, length = links[pac.node][action]
            danger = min(clearance(pac.position, destination, g.position) for g in ghosts)
            route = (routes[self.wanted].get((destination, 0), 2000) if self.style == 'switch'
                     else min(r.get((destination, 0), 2000) for r in routes))
            return length + route + risk*max(0, 42-danger) + self.visits.get(destination, 0)*12 + self.rng.random()*.05
        legal = [action for action in pac.legalActions if action in links.get(pac.node, {})]
        return min(legal, key=score) if legal else pac.legalActions[0]


class CalibrationPacman:
    def __init__(self, style, seed):
        self.style = style
        self.preferred = seed % 2
        self.visits = {}
        self.lives = None

    def selectAction(self, observation):
        state = observation.state
        pac, *ghosts = state.agents
        if not pac.decisionReady:
            return pac.direction
        if self.lives != state.lives:
            self.lives = state.lives
            self.visits.clear()
        self.visits[pac.node] = self.visits.get(pac.node, 0)+1
        links, _, _ = graph(observation.connections, 'pacman')
        exits = state.exits
        if self.style == 'fixedExit':
            exits = (exits[self.preferred],)
        elif self.style == 'fallbackExit':
            exits = (exits[(self.preferred + 5-state.lives + self.visits[pac.node]-1) % 2],)
        queue = [(0., pac.node, 0)]
        seen = {pac.node: 0.}
        dangerWeight = {'fixedExit': 0.4, 'avoidTraffic': 1.4, 'fallbackExit': 0.8}[self.style]
        while queue:
            value, node, initial = heapq.heappop(queue)
            if seen[node] != value:
                continue
            if node in exits and initial:
                return Action(initial)
            for direction, (target, length) in links.get(node, {}).items():
                if initial == 0 and direction not in pac.legalActions:
                    continue
                danger = min(clearance(node, target, ghost.target) for ghost in ghosts)
                cost = value + length + dangerWeight*max(0, 56-danger) + 7*self.visits.get(target, 0)
                if cost < seen.get(target, float('inf')):
                    seen[target] = cost
                    heapq.heappush(queue, (cost, target, initial or direction))
        return next((a for a in pac.legalActions if a != Action.STAY), Action.STAY)
