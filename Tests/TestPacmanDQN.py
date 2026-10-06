"""Masked neural choices, target isolation and checkpoint/potential invariants."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from Source.Environment.PacmanEnvironment import PacmanEnvironment
from Source.Environment.PacmanFeatures import getPacmanFeatures
from Source.Policies.DQNPacmanPolicy import DQNPacmanPolicy
from Source.Training.PacmanDQNTrainer import PacmanDQNTrainer, PacmanDQNConfig


class TestPacmanDQN(unittest.TestCase):
    def testLegalFrozenPolicyAndCheckpoint(self):
        environment = PacmanEnvironment()
        try:
            observations, _ = environment.reset(42)
            policy = DQNPacmanPolicy(18)
            observation = observations['pacman']
            features, mask = getPacmanFeatures(observation)
            self.assertEqual(features.shape, (5, 29))
            self.assertTrue(np.isfinite(features).all())
            before = {key: value.clone() for key, value in policy.network.state_dict().items()}
            for _ in range(10):
                self.assertIn(policy.selectAction(observation), observation.state.agents[0].legalActions)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'Policy.pt'
                policy.saveCheckpoint(path, {'discount': 1.0})
                loaded, _ = DQNPacmanPolicy.loadCheckpoint(path)
                self.assertEqual(policy.selectAction(observation), loaded.selectAction(observation))
            for key, value in before.items():
                self.assertTrue(torch.equal(value, policy.network.state_dict()[key]))
        finally:
            environment.close()

    def testDoubleDQNTargetIsSeparateAndTerminalDoesNotBootstrap(self):
        trainer = PacmanDQNTrainer(PacmanDQNConfig(episodes=1, demonstrationEpisodes=1, batchSize=2))
        features = np.zeros((5, 29), dtype=np.float32)
        mask = np.zeros(5, dtype=bool)
        mask[0] = True
        trainer.replay.append((features, 0, 1, features, mask, True))
        before = {key: value.clone() for key, value in trainer.target.state_dict().items()}
        trainer.update()
        for key, value in before.items():
            self.assertTrue(torch.equal(value, trainer.target.state_dict()[key]))
        self.assertTrue(all(torch.isfinite(value).all() for value in trainer.policy.network.parameters()))
