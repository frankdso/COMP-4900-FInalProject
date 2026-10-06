"""Reward priorities under the exact finite episode horizon."""
import unittest

from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.RewardManager import RewardManager
from Tools.RunRewardSpike import getScoreScenarios, checkScoreOrdering, runWaitingEpisode


class TestRewardManager(unittest.TestCase):
    def testExploitComparisons(self):
        self.assertTrue(all(checkScoreOrdering(getScoreScenarios(EnvironmentConfig())).values()))

    def testEverySavedLifeBeatsFullHorizonSaving(self):
        for lives in (1, 2, 5, 10):
            for horizon in (1, 30, 3600):
                manager = RewardManager(EnvironmentConfig(initialLives=lives, maxEpisodeSteps=horizon))
                for captures in range(lives):
                    slow = manager.calculateRewards(captures, "escaped", horizon)["pacman"]
                    self.assertGreater(slow, 0)
                    if captures + 1 < lives:
                        fast = manager.calculateRewards(captures + 1, "escaped", 1)["pacman"]
                        self.assertGreater(slow, fast)

    def testNoRewardBeforeTerminalEvenAfterCapture(self):
        manager = RewardManager(EnvironmentConfig())
        for captures in range(5):
            self.assertEqual(set(manager.calculateRewards(captures, None, 100).values()), {0.0})

    def testGhostTeamSharesTerminalDelay(self):
        manager = RewardManager(EnvironmentConfig(maxEpisodeSteps=100))
        for captures in range(5):
            rewards = manager.calculateRewards(captures, "escaped", 50)
            self.assertEqual([rewards[name] for name in ("blinky", "pinky", "inky", "clyde")], [0.5] * 4)
        self.assertEqual(set(manager.calculateRewards(5, "lives_exhausted", 99).values()), {0.0})

    def testWaitingReallyTimesOutWithoutPacmanReward(self):
        for mazeIndex in (0, 1):
            self.assertTrue(runWaitingEpisode(mazeIndex, 42, 30)["passed"])

    def testRejectInvalidScores(self):
        manager = RewardManager(EnvironmentConfig())
        for captures, outcome, steps in ((-1, None, 1), (6, None, 1), (5, "escaped", 1),
                                         (0, "unknown", 1), (0, None, 3601)):
            with self.assertRaises(ValueError):
                manager.calculateRewards(captures, outcome, steps)

    def testOptionalCapturePenaltyAndFinalLifeCost(self):
        config = EnvironmentConfig(maxEpisodeSteps=300, ghostCapturePenaltySeconds=2)
        manager = RewardManager(config)
        self.assertAlmostEqual(manager.calculateRewards(2, 'escaped', 150)['blinky'], 0.1)
        self.assertAlmostEqual(manager.calculateRewards(5, 'lives_exhausted', 150)['blinky'], -1)
        self.assertEqual(manager.calculateRewards(2, None, 150)['blinky'], 0)
        with self.assertRaises(ValueError):
            EnvironmentConfig(ghostCapturePenaltySeconds=-1)


if __name__ == "__main__":
    unittest.main()
