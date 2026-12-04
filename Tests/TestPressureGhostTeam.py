import unittest

from Pivot.PressureGhostTeam import orientedRoutes
from Source.Environment.Action import Action
from Source.Environment.ObservationManager import MazeConnection


class TestPressureGhostTeam(unittest.TestCase):
    def testHeadingChangesRouteLength(self):
        left, middle, right = (0, 0), (16, 0), (32, 0)
        edges = (
            MazeConnection(left, middle, Action.RIGHT, ('blinky',)),
            MazeConnection(middle, left, Action.LEFT, ('blinky',)),
            MazeConnection(middle, right, Action.RIGHT, ('blinky',)),
            MazeConnection(right, middle, Action.LEFT, ('blinky',)),
        )
        distances = orientedRoutes(edges, 'blinky', left)
        self.assertEqual(distances[middle, Action.LEFT], 16)
        self.assertEqual(distances[middle, Action.RIGHT], 48)
