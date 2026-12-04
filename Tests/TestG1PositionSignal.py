import unittest

from Game import constants
from Pivot.AnalyzeG1Coverage import buildNodes, updateAccess
from Pivot.AuditG1PositionSignal import arrivalFrames
from Source.Environment.Action import Action
from Source.Environment.GameState import AgentState
from Source.Environment.ObservationManager import MazeConnection


class TestG1PositionSignal(unittest.TestCase):
    def testGhostMustFinishCorridorBeforeReversing(self):
        left, middle, right = (0, 0), (16, 0), (32, 0)
        edges = tuple(MazeConnection(a, b, direction, ('blinky', 'pacman'))
                      for a, b, direction in ((left, middle, Action.RIGHT), (middle, right, Action.RIGHT),
                                              (right, middle, Action.LEFT), (middle, left, Action.LEFT)))
        nodes = buildNodes(edges)
        for agent, name, reverse, expected in (
                ('blinky', constants.BLINKY, False, [14, 6]),
                ('blinky', constants.BLINKY, True, [6, 14]),
                ('pacman', constants.PACMAN, False, [2, 6])):
            updateAccess(nodes, edges, agent, name)
            snapshot = AgentState(agent, (8, 0), left, middle, Action.RIGHT, (), False, reverse)
            self.assertEqual(arrivalFrames(snapshot, name, nodes, (left, right), (), 4), expected)

    def testEnteringPortalPlacesGhostAtOtherEndInSameFrame(self):
        left, portal, other = (0, 0), (16, 0), (160, 0)
        edges = (MazeConnection(left, portal, Action.RIGHT, ('blinky',)),
                 MazeConnection(portal, other, constants.PORTAL, ('blinky',)))
        nodes = buildNodes(edges)
        updateAccess(nodes, edges, 'blinky', constants.BLINKY)
        snapshot = AgentState('blinky', (12, 0), left, portal, Action.RIGHT, (), False, False)
        self.assertEqual(arrivalFrames(snapshot, constants.BLINKY, nodes, (other, portal), (), 4), [1, None])
