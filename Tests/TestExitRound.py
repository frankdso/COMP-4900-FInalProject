"""Run with python -m unittest discover -s Tests -p 'Test*.py'."""

import os
from pathlib import Path
import random
import sys
import unittest
from collections import deque
from unittest.mock import patch

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
GAME_DIRECTORY = Path(__file__).resolve().parents[1] / "Game"
sys.path.insert(0, str(GAME_DIRECTORY))

import pygame
from constants import CLYDE_RELEASE_SECONDS, INKY_RELEASE_SECONDS, LEFT, RIGHT, PORTAL, STOP, TILEWIDTH
from ExitTile import ExitTile
from run import GameController
from vector import Vector2


class ExitRoundTests(unittest.TestCase):
    def setUp(self) -> None:
        self.previousDirectory = Path.cwd()
        os.chdir(GAME_DIRECTORY)
        random.seed(42)
        self.game = GameController()
        self.game.startGame()

    def tearDown(self) -> None:
        pygame.quit()
        os.chdir(self.previousDirectory)

    def testExitUsesTileBounds(self) -> None:
        exitTile = ExitTile(12, 4)
        self.assertTrue(exitTile.containsPosition(Vector2(192, 64)))
        self.assertFalse(exitTile.containsPosition(Vector2(201, 64)))
        self.assertFalse(exitTile.containsPosition(Vector2(192, 73)))

    def testBothExitsAreReachableWithMultipleApproaches(self) -> None:
        for level in (0, 1):
            self.game.level = level
            self.game.startGame()
            exitNode = self.game.nodes.getNodeFromTiles(*self.game.mazedata.obj.exitPosition)
            self.assertIsNotNone(exitNode)
            entryNode = self.game.nodes.getNodeFromTiles(exitNode.position.x / TILEWIDTH, 4)
            self.assertGreaterEqual(sum(n is not None for d, n in entryNode.neighbors.items() if d != PORTAL), 3)
            self.assertEqual(self.game.mazesprites.data[3][self.game.exitTile.column], "E")
            pending = [self.game.pacman.node]
            visited = set(pending)
            while pending:
                node = pending.pop()
                for direction, neighbor in node.neighbors.items():
                    if neighbor is not None and neighbor not in visited:
                        if direction == PORTAL or self.game.pacman.name in node.access[direction]:
                            pending.append(neighbor)
                            visited.add(neighbor)
            self.assertIn(exitNode, visited)
            self.assertFalse(hasattr(self.game, "pellets"))
            tokens = Path(self.game.mazedata.obj.name + ".txt").read_text().split()
            self.assertFalse(set(tokens) & {".", "p", "P"})
            self.assertEqual(tokens.count("E"), 1)

    def testExitStartsNextRoundWithoutPause(self) -> None:
        self.game.roundElapsed = 12.5
        self.game.pacman.position = Vector2(192, 48)
        self.game.checkExitEvents()
        self.assertEqual(self.game.level, 1)
        self.assertEqual(self.game.lives, 5)
        self.assertEqual(self.game.roundElapsed, 0)
        self.assertFalse(self.game.pause.paused)
        self.game.checkExitEvents()
        self.assertEqual(self.game.level, 1)

    def testPausedTimeDoesNotReleaseGhosts(self) -> None:
        self.game.update(10)
        self.assertEqual(self.game.roundElapsed, 0)
        self.assertEqual(self.game.releaseElapsed, 0)
        self.assertNotIn(self.game.ghosts.inky.name, self.game.ghosts.inky.startNode.access[RIGHT])

    def testTimedGhostRelease(self) -> None:
        ghosts = self.game.ghosts
        self.game.updateGhostRelease(INKY_RELEASE_SECONDS - 0.1)
        self.assertNotIn(ghosts.inky.name, ghosts.inky.startNode.access[RIGHT])
        self.game.updateGhostRelease(0.1)
        self.assertIn(ghosts.inky.name, ghosts.inky.startNode.access[RIGHT])
        self.assertNotIn(ghosts.clyde.name, ghosts.clyde.startNode.access[LEFT])
        self.game.updateGhostRelease(CLYDE_RELEASE_SECONDS - INKY_RELEASE_SECONDS)
        self.assertIn(ghosts.clyde.name, ghosts.clyde.startNode.access[LEFT])

    def testLifeLossPreservesRoundAndElapsedTime(self) -> None:
        self.game.pause.paused = False
        self.game.roundElapsed = 8
        self.game.ghosts.blinky.position = self.game.pacman.position.copy()
        self.game.checkGhostEvents()
        self.assertEqual(self.game.lives, 4)
        self.assertFalse(self.game.pacman.alive)
        self.game.update(3)
        self.assertTrue(self.game.pacman.alive)
        self.assertEqual(self.game.level, 0)
        self.assertEqual(self.game.roundElapsed, 8)
        self.assertEqual(self.game.releaseElapsed, 0)

    def testAllGhostsCanLeaveHouse(self) -> None:
        self.game.pause.paused = False
        escaped = set()
        # Keep the release scenario alive long enough to exercise Clyde's delay.
        with patch.object(self.game, "checkGhostEvents"):
            for _ in range(900):
                self.game.update(1 / 30)
                for ghost in self.game.ghosts:
                    homeColumn, homeRow = self.game.mazedata.obj.homeoffset
                    if (ghost.position.y < homeRow * TILEWIDTH
                            or ghost.position.x < homeColumn * TILEWIDTH
                            or ghost.position.x > (homeColumn + 4) * TILEWIDTH):
                        escaped.add(ghost.name)
        self.assertEqual(escaped, {ghost.name for ghost in self.game.ghosts})

    def testFinalLifeRestartsGame(self) -> None:
        self.game.pause.paused = False
        self.game.lives = 1
        self.game.ghosts.blinky.position = self.game.pacman.position.copy()
        self.game.checkGhostEvents()
        self.game.update(3)
        self.assertEqual(self.game.lives, 5)
        self.assertEqual(self.game.level, 0)
        self.assertEqual(self.game.roundElapsed, 0)

    def testCollisionAtExitTakesPrecedence(self) -> None:
        self.game.pause.paused = False
        self.game.pacman.position = Vector2(192, 48)
        self.game.ghosts.blinky.position = self.game.pacman.position.copy()
        with patch.object(self.game.pacman, "update"), patch.object(self.game.ghosts, "update"):
            self.game.update(1 / 30)
        self.assertEqual(self.game.level, 0)
        self.assertEqual(self.game.lives, 4)

    def testCompleteNavigationRounds(self) -> None:
        # Isolate navigation from opponents and drive actual movement to each exit.
        for level in (0, 1):
            self.game.level = level
            self.game.startGame()
            self.game.pause.paused = False
            pacman = self.game.pacman
            pacman.setStartNode(pacman.startNode)
            pacman.direction = STOP
            exitNode = self.game.nodes.getNodeFromTiles(*self.game.mazedata.obj.exitPosition)
            pending = deque([(pacman.node, [])])
            visited = {pacman.node}
            route = None
            while pending:
                node, path = pending.popleft()
                if node is exitNode:
                    route = path
                    break
                for direction, neighbor in node.neighbors.items():
                    if direction != PORTAL and neighbor is not None and neighbor not in visited:
                        if pacman.name in node.access[direction]:
                            visited.add(neighbor)
                            pending.append((neighbor, path + [(direction, neighbor)]))
            self.assertIsNotNone(route)
            routeDirections = {}
            node = pacman.node
            for direction, target in route:
                routeDirections[node] = direction
                node = target

            def selectRouteDirection() -> int:
                # The game samples a requested turn before snapping to the target node.
                node = pacman.target if pacman.overshotTarget() else pacman.node
                return routeDirections.get(node, pacman.direction)

            with patch.object(self.game.ghosts, "update"), patch.object(self.game, "checkGhostEvents"), \
                    patch.object(pacman, "getValidKey", side_effect=selectRouteDirection):
                for _ in range(3000):
                    self.game.update(1 / 30)
                    if self.game.level != level:
                        break
                else:
                    self.fail("Navigation failed to reach the exit")
            self.assertEqual(self.game.level, level + 1)
            self.assertFalse(self.game.pause.paused)


if __name__ == "__main__":
    unittest.main()
