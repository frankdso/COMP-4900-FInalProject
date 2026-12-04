from types import SimpleNamespace
import unittest

from Pivot.CompareStreakPPO import StreakReward


class TestStreakReward(unittest.TestCase):
    def testRespawnTimeDoesNotAddToBestStreak(self):
        reward = StreakReward()
        config = SimpleNamespace(stepSeconds=1)
        captures = 0
        total = 0.0
        scores = []
        for step in range(1, 16):
            captured = step in (5, 12, 15)
            captures += captured
            total += reward(SimpleNamespace(stepCount=step, lifeLost=captured, captures=captures), config)
            scores.append(total)
        self.assertEqual(scores[4:10], [2, 2, 2, 2, 2, 3])
        self.assertEqual(scores[-1], -60)
        self.assertEqual(reward(SimpleNamespace(stepCount=1, lifeLost=False, captures=0), config), 1)
