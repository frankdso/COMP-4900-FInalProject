"""Legal pursuit decisions and reproducible matched evaluation coverage."""
from dataclasses import replace
import unittest

from Source.Environment.Action import Action, ACTION_ORDER
from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanEnvironment import PacmanEnvironment, GHOST_IDS
from Source.Environment.ObservationManager import MazeConnection
from Source.Policies.PursuitGhostPolicy import PursuitGhostPolicy
from Source.Evaluation.BaselineEvaluation import (
    buildEpisodeSuite, runEpisode, summarizeEpisodes, getWilsonInterval)


class TestBaselineEvaluation(unittest.TestCase):
    def testSuiteBalancesAndCoversAllPairs(self):
        suite = buildEpisodeSuite(200, 42)
        self.assertEqual(suite, buildEpisodeSuite(200, 42))
        for mazeIndex in (0, 1):
            cases = [case for case in suite if case["mazeIndex"] == mazeIndex]
            self.assertEqual(len(cases), 100)
            counts = {}
            for case in cases:
                pair = tuple(case["exitColumns"])
                counts[pair] = counts.get(pair, 0) + 1
            self.assertEqual(len(counts), 3 if mazeIndex == 0 else 4)
            self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)

    def testPursuitTargetsNearestLegalNeighborAndStableTie(self):
        env = PacmanEnvironment()
        observations, _ = env.reset(42)
        observation = observations["blinky"]
        ghost = next(agent for agent in observation.state.agents if agent.agentId == "blinky")
        pacman = replace(observation.state.agents[0], position=(10.0, 0.0))
        ghost = replace(ghost, node=(0.0, 0.0), position=(0.0, 0.0), decisionReady=True)
        state = replace(observation.state, agents=(pacman, ghost, *observation.state.agents[2:]))
        connections = (MazeConnection((0.0, 0.0), (0.0, -10.0), 1, ("blinky",)),
                       MazeConnection((0.0, 0.0), (10.0, 0.0), -2, ("blinky",)))
        observation = replace(observation, state=state, connections=connections,
                              actionMask=tuple(action in (Action.UP, Action.RIGHT) for action in ACTION_ORDER))
        policy = PursuitGhostPolicy()
        self.assertEqual(policy.selectAction(observation), Action.RIGHT)
        tied = replace(state, agents=(replace(pacman, position=(10.0, -10.0)), *state.agents[1:]))
        self.assertEqual(policy.selectAction(replace(observation, state=tied)), Action.UP)
        forced = replace(observation, actionMask=tuple(action == Action.UP for action in ACTION_ORDER))
        self.assertEqual(policy.selectAction(forced), Action.UP)
        env.close()

    def testPursuitAlwaysRespectsMasksDuringRealEpisode(self):
        env = PacmanEnvironment(EnvironmentConfig(maxEpisodeSteps=300))
        observations, _ = env.reset(42)
        policy = PursuitGhostPolicy()
        from Source.Policies.HeuristicPacmanPolicy import HeuristicPacmanPolicy
        pacman = HeuristicPacmanPolicy()
        for _ in range(300):
            actions = [policy.selectAction(observations[name]) for name in GHOST_IDS]
            for name, action in zip(GHOST_IDS, actions):
                self.assertIn(action, env.getValidActions(name))
            observations, _, terminated, truncated, _ = env.step(pacman.selectAction(observations["pacman"]), actions)
            if terminated or truncated:
                break
        env.close()

    def testEpisodesRepeatAndMatchPlacements(self):
        case = buildEpisodeSuite(2, 42)[0]
        self.assertEqual(runEpisode(case, "random", 300), runEpisode(case, "random", 300))
        solo = runEpisode(case, "solo", 300)
        self.assertEqual(solo["captures"], 0)

    def testSummaryDoesNotTreatEarlyKillAsFastEscape(self):
        base = {"mazeIndex": 0, "exitColumns": [6, 15]}
        rows = [{**base, "outcome": "escaped", "elapsedSeconds": 10, "captures": 1},
                {**base, "outcome": "lives_exhausted", "elapsedSeconds": 1, "captures": 5},
                {**base, "outcome": "timeout", "elapsedSeconds": 120, "captures": 0}]
        summary = summarizeEpisodes(rows)
        self.assertEqual(summary["meanSuccessfulEscapeSeconds"], 10)
        self.assertEqual(summary["meanCapturesSuccessfulEscapes"], 1)
        self.assertEqual(summary["gameOvers"], 1)
        self.assertEqual(summary["timeouts"], 1)
        self.assertAlmostEqual(summary["escapeRate"], 1/3)
        self.assertGreater(getWilsonInterval(0, 100)[1], 0)
        self.assertLess(getWilsonInterval(100, 100)[0], 1)
