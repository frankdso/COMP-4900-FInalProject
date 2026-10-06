"""Directed maze paths, legal policy gradients and checkpoint compatibility."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
from Source.Environment.ObservationManager import MazeConnection
from Source.Environment.PacmanEnvironment import PacmanEnvironment
from Source.Policies.RouteGhostPolicy import RouteGhostPolicy, getRouteDistances
from Source.Policies.LearnedGhostPolicy import LearnedGhostPolicy


class TestRouteGhostPolicy(unittest.TestCase):
    def testDirectedPathsAndPortalCost(self):
        edges = (MazeConnection((0, 0), (100, 0), 3, ('blinky',)),
                 MazeConnection((100, 0), (100, 32), -1, ('blinky',)),
                 MazeConnection((0, 0), (100, 32), -1, ('pacman',)))
        self.assertEqual(getRouteDistances(edges, 'blinky', (100, 32))[(0, 0)], 48)
        self.assertNotIn((100, 32), getRouteDistances(edges, 'blinky', (0, 0)))
        self.assertNotIn((100, 0), getRouteDistances(edges, 'pacman', (100, 32)))

    def testFeaturesGradientAndCheckpoint(self):
        environment = PacmanEnvironment()
        try:
            observations, _ = environment.reset(42)
            observation = observations['blinky']
            policy = RouteGhostPolicy(12)
            actions, features, probabilities = policy.getDistribution(observation)
            self.assertEqual(features.shape[1], 29)
            self.assertTrue(np.all(np.isfinite(features)))
            analytic = features[0] - probabilities @ features
            for index in range(24, 29):
                policy.weights[index] = 1e-6
                plus = np.log(policy.getDistribution(observation)[2][0])
                policy.weights[index] = -1e-6
                minus = np.log(policy.getDistribution(observation)[2][0])
                policy.weights[index] = 0
                self.assertAlmostEqual(analytic[index], (plus-minus)/2e-6, places=7)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'Policy.json'
                policy.saveCheckpoint(path, {})
                loaded, _ = RouteGhostPolicy.loadCheckpoint(path)
                np.testing.assert_array_equal(policy.weights, loaded.weights)
                with self.assertRaises(ValueError):
                    LearnedGhostPolicy.loadCheckpoint(path)
        finally:
            environment.close()
