import unittest
from Game.constants import PORTAL
from Pivot.AuditG1JunctionTurns import cleanGain, projectedJunction
from Source.Environment.ObservationManager import MazeConnection
from Source.Environment.Action import Action


class TestG1JunctionTurns(unittest.TestCase):
    def testDelayThroughCaptureOrRepeatedNodesDoesNotQualify(self):
        baseline = {'event':'escaped', 'frames':100, 'pixels':250, 'nodes':[1,2]}
        detour = {'event':'escaped', 'frames':135, 'pixels':340, 'nodes':[1,3,2]}
        self.assertTrue(cleanGain(baseline, detour))
        self.assertFalse(cleanGain(baseline, {**detour, 'event':'capture'}))
        self.assertFalse(cleanGain(baseline, {**detour, 'nodes':[1,2]}))

    def testJunctionProjectionUsesWarpAndPacmanAccess(self):
        start, entry, landing, exitPoint = (0,0), (1,0), (100,0), (102,0)
        edges = tuple(MazeConnection(a,b,action,agents) for a,b,action,agents in (
            (start,entry,Action.RIGHT,('pacman',)), (entry,landing,PORTAL,('pacman',)),
            (landing,exitPoint,Action.RIGHT,('pacman',)), (landing,(100,1),Action.DOWN,('pacman',)),
            (landing,(100,-1),Action.UP,('pacman',))))
        self.assertEqual(projectedJunction(edges,start,(exitPoint,)),landing)
        self.assertIsNone(projectedJunction(edges[:-1],start,(exitPoint,)))
