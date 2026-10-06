"""Masked policy-gradient math, shared team training, and checkpoint replay."""
from pathlib import Path
import tempfile
import unittest
import numpy as np

from Source.Environment.Action import ACTION_ORDER
from Source.Environment.PacmanEnvironment import PacmanEnvironment, GHOST_IDS
from Source.Policies.LearnedGhostPolicy import LearnedGhostPolicy
from Source.Training.GhostTrainer import GhostTrainer, GhostTrainingConfig


class TestGhostLearning(unittest.TestCase):
    def setUp(self):
        self.environment = PacmanEnvironment()
        self.observations, _ = self.environment.reset(42)

    def tearDown(self):
        self.environment.close()

    def testMaskedDistributionAndSeededSampling(self):
        first = LearnedGhostPolicy(12)
        second = LearnedGhostPolicy(12)
        for name in GHOST_IDS:
            observation = self.observations[name]
            actions, _, probabilities = first.getDistribution(observation)
            self.assertAlmostEqual(float(probabilities.sum()), 1)
            self.assertEqual(set(actions), {action for action, allowed in zip(ACTION_ORDER, observation.actionMask) if allowed})
            for _ in range(5):
                action, gradient = first.sampleAction(observation)
                other, otherGradient = second.sampleAction(observation)
                self.assertEqual(action, other)
                np.testing.assert_array_equal(gradient, otherGradient)

    def testLogPolicyGradientMatchesFiniteDifference(self):
        policy = LearnedGhostPolicy(12)
        observation = self.observations['blinky']
        actions, features, probabilities = policy.getDistribution(observation)
        self.assertGreater(len(actions), 1)
        analytic = features[0] - probabilities @ features
        numeric = np.zeros_like(policy.weights)
        epsilon = 1e-6
        for index in range(len(policy.weights)):
            policy.weights[index] = epsilon
            plus = np.log(policy.getDistribution(observation)[2][0])
            policy.weights[index] = -epsilon
            minus = np.log(policy.getDistribution(observation)[2][0])
            policy.weights[index] = 0
            numeric[index] = (plus-minus)/(2*epsilon)
        np.testing.assert_allclose(analytic, numeric, atol=1e-8)

    def testCheckpointRoundTripAndNoEvaluationUpdates(self):
        policy = LearnedGhostPolicy(12)
        policy.weights[:] = np.linspace(-0.2, 0.2, len(policy.weights))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'Ghost.json'
            policy.saveCheckpoint(path, {'discount': 1.0})
            loaded, metadata = LearnedGhostPolicy.loadCheckpoint(path, seed=12)
        np.testing.assert_array_equal(loaded.weights, policy.weights)
        self.assertEqual(metadata['discount'], 1.0)
        before = loaded.weights.copy()
        for _ in range(10):
            self.assertEqual(loaded.selectAction(self.observations['blinky']), policy.selectAction(self.observations['blinky']))
        np.testing.assert_array_equal(before, loaded.weights)

    def testTrainingChangesSharedWeightsAndReproduces(self):
        config = GhostTrainingConfig(episodes=4, batchEpisodes=2, maxEpisodeSteps=60, seed=18)
        first = GhostTrainer(config)
        second = GhostTrainer(config)
        firstResults = first.train()
        self.assertEqual(firstResults, second.train())
        np.testing.assert_array_equal(first.policy.weights, second.policy.weights)
        self.assertGreater(float(np.linalg.norm(first.policy.weights)), 0)
        self.assertTrue(np.all(np.isfinite(first.policy.weights)))
        self.assertEqual([result['mazeIndex'] for result in firstResults], [0, 1, 0, 1])
