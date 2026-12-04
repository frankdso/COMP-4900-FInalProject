from types import SimpleNamespace
import unittest

from Pivot.RunG1CapturePilot import CaptureReward


class TestCaptureReward(unittest.TestCase):
    def testCaptureFeedbackPreservesTerminalReturns(self):
        reward = CaptureReward(0.2)
        def episode(steps):
            return [reward(SimpleNamespace(stepCount=i, captures=captures, outcome=outcome), None)
                    for i, (captures, outcome) in enumerate(steps, start=1)]

        failed = episode([(0, None), (1, None), (1, None), (4, None), (4, 'escaped')])
        self.assertEqual(failed[:3], [0, 2, 0])
        self.assertEqual(sum(failed), -10)
        self.assertEqual(sum(episode([(1, None), (2, None), (5, 'lives_exhausted')])), 10)
        self.assertEqual(sum(episode([(2, None), (2, 'timeout')])), -10)
