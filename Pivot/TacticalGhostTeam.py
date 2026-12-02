"""Shared-return tactical choices for four scripted roles."""
import math
import random

from Pivot.FourRoleGhostTeam import CAPTURE_BUDGET, FourRoleGhostTeam
from Source.Environment.PacmanTimeFeatures import getExitDistance
from Source.Policies.HeuristicPacmanPolicy import HeuristicPacmanPolicy
from Source.Policies.RouteGhostPolicy import getRouteDistances


class TacticalGhostTeam(FourRoleGhostTeam):
    VERSION = 'four-role-junction-sarsa-v1'

    def __init__(self, seed, learning=False):
        self.values = {}
        self.rng = random.Random(seed)
        self.learning = learning
        self.epsilon = 0.0
        self.updates = 0
        super().__init__()

    def reset(self):
        super().reset()
        self.previous = ()
        self.pendingReward = 0.0
        self.traces = {}
        self.decisions = 0
        self.ghostChoices = 0
        self.yields = 0

    def teamValue(self, choices):
        return sum(self.values.get(key, 0.0) for key in choices) / len(choices) if choices else 0.0

    def updateValue(self, following):
        if self.previous and self.learning:
            error = self.pendingReward + self.teamValue(following) - self.teamValue(self.previous)
            self.traces = {key: 0.90 * value for key,value in self.traces.items() if value > 1e-5}
            for key in self.previous:
                self.traces[key] = self.traces.get(key, 0.0) + 1 / len(self.previous)
            for key, weight in self.traces.items():
                self.values[key] = self.values.get(key, 0.0) + 0.18 * error * weight
                if not math.isfinite(self.values[key]):
                    raise ArithmeticError('Nonfinite tactical action value')
            self.updates += 1
        self.pendingReward = 0.0
        self.previous = following

    def observeReward(self, reward, terminal):
        if self.learning:
            self.pendingReward += reward
            if terminal:
                self.updateValue(())

    def selectActions(self, observations):
        moves = super().selectActions(observations)
        obs = observations['pacman']
        pac, *ghosts = obs.state.agents
        available = [(i,g) for i,g in enumerate(ghosts) if len(g.legalActions) > 1]
        if not available:
            return moves
        remaining = max(0, CAPTURE_BUDGET - (self.initialLives - obs.state.lives))
        nearExit = getExitDistance(obs) <= 128
        closeness = [math.dist(g.position,pac.position) for g in ghosts]
        choices = []
        for i, ghost in available:
            role = self.assignment[i]
            destinations = {edge.direction:edge.destination for edge in obs.connections
                            if edge.origin == ghost.node and edge.direction in ghost.legalActions}
            goal = getRouteDistances(obs.connections, ghost.agentId, self.roleTargets[role])
            danger = getRouteDistances(obs.connections, ghost.agentId, pac.target)
            def travel(action):
                end = destinations[action]
                return math.dist(ghost.position, end) + goal.get(end, 100000)
            def standOff(action):
                end = destinations[action]
                clearance = HeuristicPacmanPolicy.distanceToSegment(pac.position, ghost.position, end)
                return (max(0, 32-clearance), max(0, 128-danger.get(end, 100000)), travel(action))
            press = min(ghost.legalActions, key=travel)
            yieldMove = min(ghost.legalActions, key=standOff)
            if not remaining or press == yieldMove:
                moves[i] = yieldMove
                continue
            features = (role, remaining, int(nearExit), int(closeness[i]<=128), int(closeness[i]==min(closeness)))
            pressKey, yieldKey = (*features,0), (*features,1)
            preferred = int(role >= 2 and not self.emergency)
            if self.learning and self.rng.random() < self.epsilon:
                selected = self.rng.randrange(2)
            else:
                scores = self.values.get(pressKey,0.0), self.values.get(yieldKey,0.0)
                selected = preferred if scores[0]==scores[1] else int(scores[1]>scores[0])
            choices.append((pressKey,yieldKey)[selected])
            moves[i] = (press,yieldMove)[selected]
            self.yields += selected
        if choices:
            self.decisions += 1
            self.ghostChoices += len(choices)
            self.updateValue(tuple(choices))
        return moves

    def export(self):
        return {'version':self.VERSION, 'updates':self.updates,
                'values':[[*key,value] for key,value in sorted(self.values.items())]}

    @classmethod
    def fromCheckpoint(cls, checkpoint):
        if checkpoint['version'] != cls.VERSION:
            raise ValueError('Unexpected tactical policy version')
        team = cls(0)
        team.values = {tuple(row[:-1]):row[-1] for row in checkpoint['values']}
        team.updates = checkpoint['updates']
        return team
