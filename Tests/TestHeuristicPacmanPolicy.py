"""Visible corridor threats and the maze-2 head-on capture regression."""
from dataclasses import replace
import unittest

from Source.Environment.Action import Action, ACTION_ORDER
from Source.Environment.ObservationManager import MazeConnection
from Source.Environment.PacmanEnvironment import PacmanEnvironment
from Source.Evaluation.BaselineEvaluation import buildEpisodeSuite, runEpisode
from Source.Policies.HeuristicPacmanPolicy import HeuristicPacmanPolicy


class TestHeuristicPacmanPolicy(unittest.TestCase):
    def makeCorridorObservation(self):
        environment = PacmanEnvironment()
        observations, _ = environment.reset(42)
        observation = observations["pacman"]
        environment.close()
        pacman = replace(observation.state.agents[0], position=(0.0, 0.0),
                         node=(0.0, 0.0), target=(0.0, 0.0), decisionReady=True,
                         legalActions=(Action.UP, Action.RIGHT, Action.STAY))
        ghosts = tuple(replace(ghost, position=(150.0, 0.0)) for ghost in observation.state.agents[1:])
        state = replace(observation.state, agents=(pacman, *ghosts), exits=((300.0, 0.0), (300.0, 0.0)))
        connections = tuple(MazeConnection(origin, destination, int(direction), ("pacman",))
                            for origin, destination, direction in (
                                ((0.0, 0.0), (300.0, 0.0), Action.RIGHT),
                                ((0.0, 0.0), (0.0, -64.0), Action.UP),
                                ((0.0, -64.0), (300.0, -64.0), Action.RIGHT),
                                ((300.0, -64.0), (300.0, 0.0), Action.DOWN)))
        return replace(observation, state=state, connections=connections,
                       actionMask=tuple(action in pacman.legalActions for action in ACTION_ORDER))

    def testThreatInsideLongCorridorTriggersDetour(self):
        observation = self.makeCorridorObservation()
        # Threats are 150 pixels from the endpoint; endpoint-only risk misses them.
        self.assertEqual(HeuristicPacmanPolicy().selectAction(observation), Action.UP)

    def testGhostDisabledOrZeroRiskKeepsDirectRoute(self):
        observation = self.makeCorridorObservation()
        solo = replace(observation, state=replace(observation.state, ghostsEnabled=False))
        self.assertEqual(HeuristicPacmanPolicy().selectAction(solo), Action.RIGHT)
        self.assertEqual(HeuristicPacmanPolicy(dangerCost=0).selectAction(observation), Action.RIGHT)

    def testPortalDoesNotSweepRiskAcrossMaze(self):
        observation = self.makeCorridorObservation()
        connections = (
            MazeConnection((0.0, 0.0), (0.0, 16.0), int(Action.DOWN), ("pacman",)),
            MazeConnection((0.0, 16.0), (300.0, 16.0), 3, ("pacman",)),
            MazeConnection((300.0, 16.0), (300.0, 0.0), int(Action.UP), ("pacman",)))
        portalPacman = replace(observation.state.agents[0], legalActions=(Action.DOWN, Action.STAY))
        portalObservation = replace(observation, connections=connections,
                                    state=replace(observation.state, agents=(portalPacman, *observation.state.agents[1:])),
                                    actionMask=tuple(action in portalPacman.legalActions for action in ACTION_ORDER))
        self.assertEqual(HeuristicPacmanPolicy().selectAction(portalObservation), Action.DOWN)

    def testEveryMaze2PlacementEscapesPursuitWithoutSacrifice(self):
        cases = [case for case in buildEpisodeSuite(8, 42) if case["mazeIndex"] == 1]
        self.assertEqual(len({tuple(case["exitColumns"]) for case in cases}), 4)
        for case in cases:
            with self.subTest(exitColumns=case["exitColumns"]):
                result = runEpisode(case, "pursuit", 3600)
                self.assertEqual(result["outcome"], "escaped")
                self.assertEqual(result["captures"], 0)

    def testHeadOnThreatAllowsMidCorridorReversal(self):
        observation = self.makeCorridorObservation()
        pacman = replace(observation.state.agents[0], position=(50.0, 0.0),
                         node=(0.0, 0.0), target=(100.0, 0.0), direction=Action.RIGHT,
                         decisionReady=False, legalActions=(Action.RIGHT, Action.LEFT, Action.STAY))
        ghost = replace(observation.state.agents[1], position=(75.0, 0.0),
                        node=(100.0, 0.0), target=(0.0, 0.0), direction=Action.LEFT,
                        decisionReady=False)
        others = tuple(replace(actor, position=(400.0, 400.0), target=(400.0, 400.0)) for actor in observation.state.agents[2:])
        state = replace(observation.state, agents=(pacman, ghost, *others))
        self.assertEqual(HeuristicPacmanPolicy().selectAction(replace(observation, state=state)), Action.LEFT)

    def testForecastStopsBeforeUnknownNextPacmanTurn(self):
        observation = self.makeCorridorObservation()
        pacman = replace(observation.state.agents[0], position=(98.0, 0.0),
                         node=(0.0, 0.0), target=(100.0, 0.0), direction=Action.RIGHT,
                         decisionReady=False, legalActions=(Action.RIGHT, Action.LEFT, Action.STAY))
        ghost = replace(observation.state.agents[1], position=(100.0, 30.0), target=(100.0, 0.0))
        others = tuple(replace(actor, position=(400.0, 400.0), target=(400.0, 400.0)) for actor in observation.state.agents[2:])
        state = replace(observation.state, agents=(pacman, ghost, *others))
        self.assertEqual(HeuristicPacmanPolicy().selectAction(replace(observation, state=state)), Action.RIGHT)

    def testPortalAtCurrentNodeIsNeverSelectable(self):
        observation = self.makeCorridorObservation()
        connections = (MazeConnection((0.0, 0.0), (300.0, 0.0), 3, ("pacman",)),
                       MazeConnection((0.0, 0.0), (0.0, -64.0), int(Action.UP), ("pacman",)),
                       MazeConnection((0.0, -64.0), (300.0, 0.0), int(Action.RIGHT), ("pacman",)))
        self.assertEqual(HeuristicPacmanPolicy().selectAction(replace(observation, connections=connections)), Action.UP)
