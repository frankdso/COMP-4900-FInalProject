"""Explicit communicating planner baseline and demonstration teacher, not MARL."""
from itertools import combinations
import math
from Source.Environment.Action import ACTION_ORDER
from Source.Environment.PacmanEnvironment import GHOST_IDS
from Source.Communication.MessageBus import MessageBus
from Source.Policies.RouteGhostPolicy import getRouteDistances
from Source.Policies.HeuristicPacmanPolicy import HeuristicPacmanPolicy


class CoordinatedGhostTeam:
    VERSION = 'balanced-exit-reservation-teacher-v2'

    def __init__(self, messageEverySteps=15):
        self.messageEverySteps = messageEverySteps
        self.bus = MessageBus()
        self.reset()

    @property
    def messages(self):
        return self.bus.getIntents()

    def reset(self):
        self.bus.reset()
        self.nextMessageStep = 0
        self.lastLives = None

    def selectMessages(self, observations):
        distances = []
        for name in GHOST_IDS:
            observation = observations[name]
            actor = observation.state.agents[GHOST_IDS.index(name) + 1]
            distances.append([min(1792, getRouteDistances(observation.connections, name, exit).get(actor.target, 1792))
                              for exit in observation.state.exits])
        first = min(combinations(range(4), 2), key=lambda indexes: sum(distances[index][0 if index in indexes else 1] for index in range(4)))
        return tuple(0 if index in first else 1 for index in range(4))

    def selectActions(self, observations):
        state = observations['blinky'].state
        if self.lastLives != state.lives:
            self.reset()
            self.lastLives = state.lives
        if state.stepCount >= self.nextMessageStep:
            self.bus.publish(self.selectMessages(observations), state.stepCount)
            self.nextMessageStep = state.stepCount + self.messageEverySteps
        actions = []
        for index, name in enumerate(GHOST_IDS):
            observation = observations[name]
            actor = state.agents[index + 1]
            route = getRouteDistances(observation.connections, name, state.exits[self.messages[index]])
            legal = [action for action, allowed in zip(ACTION_ORDER, observation.actionMask) if allowed]
            def cost(action):
                destination = next((edge.destination for edge in observation.connections
                                    if edge.origin == actor.node and edge.direction == int(action)
                                    and name in edge.allowedAgents), actor.target)
                nearest = min(math.dist(destination, other.position) for other in state.agents[1:]
                              if other.agentId != name)
                pacman = state.agents[0]
                pacmanEnd = HeuristicPacmanPolicy.projectedPosition(pacman.position, pacman.target)
                ghostEnd = HeuristicPacmanPolicy.projectedPosition(actor.position, destination)
                start = tuple(p - g for p, g in zip(pacman.position, actor.position))
                end = tuple(p - g for p, g in zip(pacmanEnd, ghostEnd))
                clearance = HeuristicPacmanPolicy.distanceToSegment((0, 0), start, end)
                corridorClearance = HeuristicPacmanPolicy.distanceToSegment(pacman.position, actor.position, destination)
                danger = 10 * max(0, 24 - clearance) + 2 * max(0, 32 - corridorClearance)
                # Separation reduces clumping; contact avoidance discourages sacrifice.
                return route.get(destination, 1792) + max(0, 32 - nearest) + danger
            actions.append(min(legal, key=cost))
        return actions
