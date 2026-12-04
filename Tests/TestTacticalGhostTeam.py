import unittest

from Pivot.TacticalGhostTeam import TacticalGhostTeam


class TestTacticalGhostTeam(unittest.TestCase):
    def testDelayedTeamCreditReachesBothChoices(self):
        team = TacticalGhostTeam(1, learning=True)
        choices = ((0,2,1,0,1,0), (2,2,1,0,0,1))
        team.updateValue(choices)
        team.observeReward(0.5, False)
        team.observeReward(1.5, True)
        self.assertEqual(team.updates, 1)
        self.assertAlmostEqual(team.values[choices[0]], 0.18)
        self.assertEqual(team.values[choices[0]], team.values[choices[1]])
        team.reset()
        self.assertFalse(team.traces)
        self.assertFalse(team.previous)

    def testFrozenReloadPreservesValueTable(self):
        team = TacticalGhostTeam(1, learning=True)
        choices = ((1,1,0,0,0,1),)
        team.updateValue(choices)
        team.observeReward(-60, True)
        frozen = TacticalGhostTeam.fromCheckpoint(team.export())
        frozen.updateValue(choices)
        frozen.observeReward(120, True)
        self.assertEqual(frozen.export(), team.export())
