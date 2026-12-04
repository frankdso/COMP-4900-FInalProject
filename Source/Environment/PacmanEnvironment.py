"""Headless two-exit environment with explicit actions and finite episodes."""
from dataclasses import dataclass
import random
from collections.abc import Sequence

from Game.constants import PACMAN, BLINKY, PINKY, INKY, CLYDE, LEFT, RIGHT, PORTAL
from Game.ExitTile import ExitTile
from Game.vector import Vector2
from .Action import Action
from .CollisionManager import CollisionManager
from .EnvironmentConfig import EnvironmentConfig
from .GameState import AgentState, GameState
from .Maze import Maze
from .MovementManager import Actor, MovementManager
from .ObservationManager import AgentObservation, MazeConnection, ObservationManager
from .RewardManager import RewardManager

AGENT_IDS = ("pacman", "blinky", "pinky", "inky", "clyde")
GHOST_IDS = AGENT_IDS[1:]
MODE_PERIODS = (7, 20, 7, 20, 5, 20, 5)


@dataclass(frozen=True)
class EpisodeInfo:
    seed: int | None
    outcome: str | None
    captures: int
    lifeLost: bool
    stepCount: int
    elapsedSeconds: float


class PacmanEnvironment:
    def __init__(self, config: EnvironmentConfig | None = None) -> None:
        self.config = config or EnvironmentConfig()
        self._movement = MovementManager()
        self._rewards = RewardManager(self.config)
        self._rng = random.Random()
        self._initialized = False

    def reset(self, seed: int | None = None) -> tuple[dict[str, AgentObservation], EpisodeInfo]:
        """Start one episode; exits stay fixed until the next reset."""
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("seed must be an integer or None")
        if seed is not None:
            self._rng.seed(seed)
        self._seed = seed
        self._maze = Maze(self.config.mazeIndex, self._rng)
        self._exits = tuple(ExitTile(*tile) for tile in self._maze.exitTiles)
        self._lives = self.config.initialLives
        self._steps = 0
        self._captures = 0
        self._outcome = None
        self._terminated = self._truncated = False
        self._resetActors()
        self._initialized = True
        return self.getObservations(), self._info(False)

    def _resetActors(self) -> None:
        spec = self._maze.specification
        starts = (spec.pacmanStart, spec.addOffset(2, 0), spec.addOffset(2, 3),
                  spec.addOffset(0, 3), spec.addOffset(4, 3))
        self._actors = []
        for agentId, name, start in zip(AGENT_IDS, (PACMAN, BLINKY, PINKY, INKY, CLYDE), starts):
            node = self._maze.getNode(*start)
            self._actors.append(Actor(agentId, name, node, node, node.position.asTuple()))

        pacman = self._actors[0]
        pacman.direction = Action.LEFT
        pacman.target = pacman.node.neighbors[LEFT]
        pacman.position = tuple((a + b) / 2 for a, b in zip(pacman.node.position.asTuple(), pacman.target.position.asTuple()))
        self._actors[3].node.denyAccess(RIGHT, self._actors[3])
        self._actors[4].node.denyAccess(LEFT, self._actors[4])
        if self.config.inkyReleaseSeconds == 0:
            self._actors[3].node.allowAccess(RIGHT, self._actors[3])
        if self.config.clydeReleaseSeconds == 0:
            self._actors[4].node.allowAccess(LEFT, self._actors[4])
        self._lifeSteps = 0
        self._modeIndex = 0
        self._modeSteps = 0

    def _advanceModesAndRelease(self) -> None:
        self._lifeSteps += 1
        seconds = self._lifeSteps * self.config.stepSeconds
        if seconds >= self.config.inkyReleaseSeconds:
            self._maze.getNode(*self._maze.specification.addOffset(0, 3)).allowAccess(RIGHT, self._actors[3])
        if seconds >= self.config.clydeReleaseSeconds:
            self._maze.getNode(*self._maze.specification.addOffset(4, 3)).allowAccess(LEFT, self._actors[4])
        self._modeSteps += 1
        if self._modeIndex < len(MODE_PERIODS) and self._modeSteps * self.config.stepSeconds >= MODE_PERIODS[self._modeIndex]:
            self._modeSteps = 0
            self._modeIndex += 1
            for actor in self._actors[1:]:
                actor.pendingReverse = True

    def step(self, pacmanAction: Action, ghostActions: Sequence[Action]) -> tuple[
            dict[str, AgentObservation], dict[str, float], bool, bool, EpisodeInfo]:
        """Apply one action per actor and return observations, rewards, done flags, info."""
        self._requireReset()
        if self._terminated or self._truncated:
            raise RuntimeError("Episode ended; call reset before stepping again")
        if len(ghostActions) != 4:
            raise ValueError("Exactly four ghost actions are required")
        actions = (pacmanAction, *ghostActions)
        for actor, action in zip(self._actors, actions):
            if not isinstance(action, Action):
                raise ValueError("Use Action enum values, not raw integers")
            if action not in self._movement.legalActions(actor):
                raise ValueError(f"Illegal action {action.name} for {actor.agentId}")
        before = tuple(actor.position for actor in self._actors)
        teleported = []
        for actor, action in zip(self._actors, actions):
            teleported.append(self._movement.move(actor, action,
                               self.config.speedPixelsPerSecond * self.config.stepSeconds))
        self._steps += 1
        self._advanceModesAndRelease()
        pacman = self._actors[0]
        captured = False
        if self.config.ghostsEnabled:
            for index, ghost in enumerate(self._actors[1:], 1):

                if teleported[0] or teleported[index]:
                    contact = CollisionManager.isContact(pacman.position, pacman.position, ghost.position, ghost.position)
                else:
                    contact = CollisionManager.isContact(before[0], pacman.position, before[index], ghost.position)
                if contact:
                    captured = True
                    break
        if captured:
            self._captures += 1
            self._lives -= 1
            if self._lives == 0:
                self._terminated = True
                self._outcome = "lives_exhausted"
            else:
                self._resetActors()
        elif any(exitTile.containsPosition(Vector2(*pacman.position)) for exitTile in self._exits):
            self._terminated = True
            self._outcome = "escaped"
        if not self._terminated and self._steps >= self.config.maxEpisodeSteps:
            self._truncated = True
            self._outcome = "timeout"
        return self.getObservations(), self._rewards.calculateRewards(self._captures, self._outcome, self._steps), self._terminated, self._truncated, self._info(captured)

    def _requireReset(self) -> None:
        if not self._initialized:
            raise RuntimeError("Call reset before using the environment")

    def getGlobalState(self) -> GameState:
        """Return a read-only snapshot, never live mutable game objects."""
        self._requireReset()
        agents = tuple(AgentState(actor.agentId, actor.position, actor.node.position.asTuple(),
                       actor.target.position.asTuple(), actor.direction, self._movement.legalActions(actor),
                       actor.decisionReady, actor.pendingReverse) for actor in self._actors)
        return GameState(agents, self._maze.exitPositions(), self._lives, self._steps,
                         self._steps * self.config.stepSeconds, "scatter" if self._modeIndex % 2 == 0 else "chase",
                         self._lifeSteps * self.config.stepSeconds, self._modeSteps * self.config.stepSeconds,
                         self._modeIndex, self.config.maxEpisodeSteps,
                         self.config.ghostsEnabled, self._terminated, self._truncated, self._outcome)

    def getValidActions(self, agentId: str) -> tuple[Action, ...]:
        self._requireReset()
        for actor in self._actors:
            if actor.agentId == agentId:
                return self._movement.legalActions(actor)
        raise ValueError(f"Unknown agent {agentId}")

    def getObservations(self) -> dict[str, AgentObservation]:
        self._requireReset()
        connections = []
        for node in self._maze.graph.nodesLUT.values():
            for direction, neighbor in node.neighbors.items():
                if neighbor is not None:
                    allowed = tuple(actor.agentId for actor in self._actors
                                    if direction == PORTAL or actor.name in node.access[direction])
                    connections.append(MazeConnection(node.position.asTuple(), neighbor.position.asTuple(), direction, allowed))
        return ObservationManager.buildObservations(self.getGlobalState(), tuple(connections))

    def getMazeData(self) -> tuple[tuple[str, ...], ...]:
        """Return immutable visual maze data for an optional renderer."""
        self._requireReset()
        return tuple(tuple(row) for row in self._maze.data)

    def _info(self, captured: bool) -> EpisodeInfo:
        return EpisodeInfo(self._seed, self._outcome, self._captures, captured,
                           self._steps, self._steps * self.config.stepSeconds)

    def close(self) -> None:
        """Release episode state; the environment owns no windows or GPU resources."""
        self._initialized = False
