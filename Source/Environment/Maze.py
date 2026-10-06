"""Reuse the imported maze graph and house restrictions with seeded exit placement."""
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
from Game.constants import DOWN, LEFT, RIGHT, PACMAN, BLINKY, PINKY, INKY, CLYDE, TILEWIDTH, TILEHEIGHT
from Game.mazedata import Maze1, Maze2
from Game.nodes import Node, NodeGroup


class Maze:
    def __init__(self, mazeIndex: int, rng: random.Random) -> None:
        self.specification = (Maze1, Maze2)[mazeIndex]()
        self.assetDirectory = Path(__file__).resolve().parents[2] / "Game"
        self.data = np.loadtxt(self.assetDirectory / (self.specification.name + ".txt"), dtype="<U1")
        # Restore the legacy fixed opening before selecting this round's two openings.
        self.data[self.data == "E"] = "1"
        pairs = self.getExitPairs(self.data)
        if not pairs:
            raise ValueError("Maze requires two well-separated top-wall exits")
        left, right = rng.choice(pairs)
        self.exitTiles = ((left, 3), (right, 3))
        for column, row in self.exitTiles:
            self.data[row, column] = "E"
        self.graph = NodeGroup(self.specification.name, data=self.data)
        self.specification.setPortalPairs(self.graph)
        self.specification.connectHomeNodes(self.graph)
        self.pacmanAccess = SimpleNamespace(name=PACMAN)
        self.ghostAccess = [SimpleNamespace(name=name) for name in (BLINKY, PINKY, INKY, CLYDE)]
        self.graph.denyHomeAccess(self.pacmanAccess)
        self.graph.denyHomeAccessList(self.ghostAccess)
        self.specification.denyGhostsAccess(self.ghostAccess, self.graph)

    @staticmethod
    def getExitPairs(data) -> tuple[tuple[int, int], ...]:
        """Enumerate eligible placements without constructing a graph."""
        candidates = [column for column in range(2, data.shape[1] - 2)
                      if data[4, column] in ("+", "n") and (data[3, column].isdigit() or data[3, column] == "E")]
        return tuple((left, right) for left in candidates for right in candidates if right - left >= 8)

    def getNode(self, column: float, row: float) -> Node:
        """Look up an imported node and fail loudly if the maze is incompatible."""
        node = self.graph.getNodeFromTiles(column, row)
        if node is None:
            raise ValueError(f"Missing maze node {(column, row)}")
        return node

    def exitPositions(self) -> tuple[tuple[float, float], tuple[float, float]]:
        return tuple((column * TILEWIDTH, row * TILEHEIGHT) for column, row in self.exitTiles)
