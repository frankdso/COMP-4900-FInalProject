"""Training-interface contracts and deterministic representative episodes."""
from dataclasses import FrozenInstanceError, replace
import os
from pathlib import Path
import random
import subprocess
import sys
import unittest

from Game.constants import LEFT, PORTAL, RIGHT
from Source.Environment.Action import Action
from Source.Environment.CollisionManager import CollisionManager
from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanEnvironment import PacmanEnvironment, GHOST_IDS
from Source.Policies.HeuristicPacmanPolicy import HeuristicPacmanPolicy
from Source.Policies.RandomGhostPolicy import RandomGhostPolicy


class PacmanEnvironmentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.environment = PacmanEnvironment()
        self.environment.reset(42)

    def actions(self, environment: PacmanEnvironment | None = None):
        env = environment or self.environment
        return env.getValidActions("pacman")[0], [env.getValidActions(name)[0] for name in GHOST_IDS]

    def testHeadlessDoesNotInitializeDisplayOrChangeDirectory(self) -> None:
        code = "from pathlib import Path; import pygame; from Source.Environment.PacmanEnvironment import PacmanEnvironment; before=Path.cwd(); e=PacmanEnvironment(); e.reset(42); assert not pygame.get_init(); assert pygame.display.get_surface() is None; assert Path.cwd()==before"
        subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)

    def testSeedReproducesPlacementAndTrajectory(self) -> None:
        other = PacmanEnvironment()
        other.reset(42)
        for _ in range(30):
            self.assertEqual(self.environment.getObservations(), other.getObservations())
            actions = self.actions()
            self.assertEqual(self.environment.step(*actions), other.step(*actions))

    def testExitPlacementVariesAndDoesNotUseGlobalRandom(self) -> None:
        state = random.getstate()
        layouts = set()
        for seed in range(20):
            self.environment.reset(seed)
            exits = self.environment.getGlobalState().exits
            self.assertEqual(len(set(exits)), 2)
            self.assertGreaterEqual(abs(exits[0][0] - exits[1][0]), 128)
            layouts.add(exits)
        self.assertGreater(len(layouts), 1)
        self.assertEqual(state, random.getstate())

    def testSnapshotIsImmutableAndHasNoHiddenMutableState(self) -> None:
        state = self.environment.getGlobalState()
        with self.assertRaises(FrozenInstanceError):
            state.lives = 0
        self.environment.step(*self.actions())
        self.assertEqual(state.stepCount, 0)

    def testIllegalActionsFailWithoutAdvancing(self) -> None:
        state = self.environment.getGlobalState()
        with self.assertRaises(ValueError):
            self.environment.step(Action.UP, self.actions()[1])
        with self.assertRaises(ValueError):
            self.environment.step(2, self.actions()[1])
        with self.assertRaises(ValueError):
            self.environment.step(self.actions()[0], [])
        self.assertEqual(state, self.environment.getGlobalState())

    def testGhostCannotStopOrReverseBetweenNodes(self) -> None:
        self.environment.step(*self.actions())
        actor = self.environment.getGlobalState().agents[1]
        self.assertFalse(actor.decisionReady)
        self.assertEqual(actor.legalActions, (actor.direction,))

    def testGhostAtIntersectionCannotVoluntarilyReverse(self) -> None:
        ghost = self.environment._actors[1]
        ghost.node = ghost.target = self.environment._maze.getNode(6, 8)
        ghost.position = ghost.node.position.asTuple()
        ghost.direction = Action.RIGHT
        self.assertNotIn(Action.LEFT, self.environment.getValidActions("blinky"))
        self.assertNotIn(Action.STAY, self.environment.getValidActions("blinky"))
        ghost.pendingReverse = True
        self.assertEqual(self.environment.getValidActions("blinky"), (Action.LEFT,))

    def testMovementStaysOnGraphEdges(self) -> None:
        for _ in range(300):
            _, _, terminated, truncated, _ = self.environment.step(*self.actions())
            for actor in self.environment.getGlobalState().agents:
                x, y = actor.position
                ax, ay = actor.node
                bx, by = actor.target
                self.assertTrue(min(ax, bx) - 1e-6 <= x <= max(ax, bx) + 1e-6)
                self.assertTrue(min(ay, by) - 1e-6 <= y <= max(ay, by) + 1e-6)
            if terminated or truncated:
                break

    def testCollisionDetectsCrossing(self) -> None:
        self.assertTrue(CollisionManager.isContact((0, 0), (20, 0), (20, 0), (0, 0)))
        self.assertFalse(CollisionManager.isContact((0, 0), (20, 0), (20, 30), (0, 30)))

    def testCapturePreservesExitsAndClock(self) -> None:
        exits = self.environment.getGlobalState().exits
        pacman, ghost = self.environment._actors[:2]
        ghost.node, ghost.target = pacman.node, pacman.target
        ghost.direction, ghost.position = pacman.direction, pacman.position
        observations, rewards, terminated, truncated, info = self.environment.step(*self.actions())
        state = observations["pacman"].state
        self.assertEqual(state.lives, 4)
        self.assertEqual(state.exits, exits)
        self.assertEqual(state.stepCount, 1)
        self.assertTrue(info.lifeLost)
        self.assertFalse(terminated or truncated)
        self.assertAlmostEqual(rewards["blinky"], 0)
        self.assertEqual(rewards["blinky"], rewards["clyde"])

    def testLastLifeTerminatesAndRequiresReset(self) -> None:
        self.environment._lives = 1
        pacman, ghost = self.environment._actors[:2]
        ghost.node, ghost.target = pacman.node, pacman.target
        ghost.direction, ghost.position = pacman.direction, pacman.position
        _, rewards, terminated, truncated, info = self.environment.step(*self.actions())
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info.outcome, "lives_exhausted")
        self.assertAlmostEqual(rewards["blinky"], 0)
        with self.assertRaises(RuntimeError):
            self.environment.step(*self.actions())

    def testTimeLimitTruncatesWithoutAutoReset(self) -> None:
        env = PacmanEnvironment(EnvironmentConfig(maxEpisodeSteps=1))
        env.reset(42)
        _, _, terminated, truncated, info = env.step(*self.actions(env))
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info.outcome, "timeout")

    def testBothExitsCompleteThroughActualMovementOnBothMazes(self) -> None:
        policy = HeuristicPacmanPolicy()
        for mazeIndex in (0, 1):
            for exitIndex in (0, 1):
                env = PacmanEnvironment(EnvironmentConfig(mazeIndex=mazeIndex, ghostsEnabled=False))
                observations, _ = env.reset(42)
                ghosts = RandomGhostPolicy(42)
                goal = observations["pacman"].state.exits[exitIndex]
                for _ in range(2000):
                    # Restrict only the test policy's goal list, not the environment.
                    observation = observations["pacman"]
                    observation = replace(observation, state=replace(observation.state, exits=(goal, goal)))
                    observations, _, terminated, truncated, info = env.step(policy.selectAction(observation),
                        [ghosts.selectAction(observations[name]) for name in GHOST_IDS])
                    if terminated or truncated:
                        break
                self.assertEqual(info.outcome, "escaped")
                position = env.getGlobalState().agents[0].position
                self.assertLess(abs(position[0] - goal[0]), 8)
                self.assertLess(abs(position[1] - goal[1]), 8)

    def testPortalsTeleportWithoutSweepingAcrossMaze(self) -> None:
        actor = self.environment._actors[0]
        actor.node = self.environment._maze.getNode(6, 17)
        actor.target = self.environment._maze.getNode(0, 17)
        actor.direction = Action.LEFT
        actor.position = (1, 17 * 16)
        teleported = self.environment._movement.move(actor, Action.LEFT, 3)
        self.assertTrue(teleported)
        self.assertEqual(actor.position, (27 * 16, 17 * 16))

    def testResetAndCloseGuards(self) -> None:
        env = PacmanEnvironment()
        with self.assertRaises(RuntimeError):
            env.getGlobalState()
        env.reset(42)
        env.close()
        with self.assertRaises(RuntimeError):
            env.getObservations()

    def testModeTransitionSignalsMandatoryReversals(self) -> None:
        self.environment._modeSteps = 209
        self.environment.step(*self.actions())
        state = self.environment.getGlobalState()
        self.assertEqual(state.ghostMode, "chase")
        self.assertTrue(all(actor.pendingReverse for actor in state.agents[1:]))

    def testHouseAccessAndTimedReleaseAppearInObservation(self) -> None:
        env = PacmanEnvironment(EnvironmentConfig(inkyReleaseSeconds=3, clydeReleaseSeconds=6))
        observations, _ = env.reset(42)
        self.assertNotIn(Action.RIGHT, env.getValidActions("inky"))
        self.assertNotIn(Action.LEFT, env.getValidActions("clyde"))
        homePosition = env._maze.graph.nodesLUT[env._maze.graph.homekey].position.asTuple()
        entranceEdges = [edge for edge in observations["pacman"].connections if edge.origin == homePosition and edge.direction == -1]
        self.assertTrue(entranceEdges)
        self.assertTrue(all("pacman" not in edge.allowedAgents for edge in entranceEdges))
        env._lifeSteps = 89
        env._advanceModesAndRelease()
        self.assertIn(Action.RIGHT, env.getValidActions("inky"))
        self.assertNotIn(Action.LEFT, env.getValidActions("clyde"))

    def testEscapeTakesPrecedenceOverTimeout(self) -> None:
        env = PacmanEnvironment(EnvironmentConfig(maxEpisodeSteps=1, ghostsEnabled=False))
        env.reset(42)
        actor = env._actors[0]
        actor.node = actor.target = env._maze.getNode(*env._maze.exitTiles[0])
        actor.position = actor.node.position.asTuple()
        actor.direction = Action.STAY
        _, _, terminated, truncated, info = env.step(Action.STAY, self.actions(env)[1])
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info.outcome, "escaped")

    def testInvalidConfigurationFailsLoudly(self) -> None:
        for values in ({"initialLives": 0}, {"maxEpisodeSteps": -1}, {"mazeIndex": True},
                       {"stepSeconds": 1}, {"inkyReleaseSeconds": float("nan")}, {"clydeReleaseSeconds": -1}):
            with self.assertRaises(ValueError):
                EnvironmentConfig(**values)


if __name__ == "__main__":
    unittest.main()
