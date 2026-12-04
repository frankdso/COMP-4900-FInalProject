import unittest
from dataclasses import replace

from Pivot.FourRoleGhostTeam import FourRoleGhostTeam, canSpendCapture, exitApproaches
from Source.Environment.PacmanEnvironment import PacmanEnvironment


class TestFourRoleGhostTeam(unittest.TestCase):
    def testEmergencyRequiresBudgetAndNearbyExit(self):
        self.assertTrue(canSpendCapture(1, 100))
        self.assertFalse(canSpendCapture(1, 101))
        self.assertFalse(canSpendCapture(2, 1))

    def testRoleAssignmentsAndBudgetAcrossRespawns(self):
        env = PacmanEnvironment()
        try:
            observations, _ = env.reset(4)
            original = observations['pacman']
            left, right = exitApproaches(original.connections, original.state.exits)
            self.assertNotEqual(left, right)
            pac = replace(original.state.agents[0], position=left, node=left, target=left)
            team = FourRoleGhostTeam()
            for lives, emergency in ((5, True), (4, True), (3, False), (2, False)):
                state = replace(original.state, lives=lives, agents=(pac, *original.state.agents[1:]))
                moves = team.selectActions({'pacman':replace(original, state=state)})
                self.assertEqual(sorted(team.assignment), list(range(4)))
                self.assertTrue(all(move in actor.legalActions for move,actor in zip(moves,state.agents[1:])))
                self.assertEqual(team.emergency, emergency)
            team.reset()
            self.assertIsNone(team.initialLives)
        finally:
            env.close()
