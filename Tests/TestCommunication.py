"""Message timing, masks, reproducible frozen policies and team-return identity."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from Source.Communication.MessageBus import MessageBus
from Source.Environment.PacmanEnvironment import PacmanEnvironment, GHOST_IDS, EpisodeInfo
from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.GhostLearningRewards import getGhostLearningReward
from Source.Environment.RewardManager import RewardManager
from Source.Policies.CommunicatingGhostTeam import CommunicatingGhostTeam
from Source.Policies.DQNPacmanPolicy import DQNPacmanPolicy
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy
from Source.Training.CommunicationPPOTrainer import getAdvantages, CommunicationPPOTrainer, CommunicationPPOConfig


class TestCommunication(unittest.TestCase):
    def testAtomicImmutableMessagesAndTiming(self):
        bus = MessageBus()
        prior = bus.messages
        bus.publish((0, 1, 0, 1), 15)
        self.assertEqual(tuple(message.intent for message in prior), (2,) * 4)
        self.assertEqual(bus.getIntents(), (0, 1, 0, 1))
        with self.assertRaises(ValueError):
            bus.publish((0, 1, 0, 1), 14)
        with self.assertRaises(ValueError):
            bus.publish((0, 1), 16)

    def testLegalSeededActionsAndSilencedMailbox(self):
        environment = PacmanEnvironment()
        try:
            observations, _ = environment.reset(42)
            first, second = CommunicatingGhostTeam(18), CommunicatingGhostTeam(18)
            self.assertEqual(first.selectActions(observations), second.selectActions(observations))
            self.assertEqual(first.messages, second.messages)
            self.assertEqual(first.lastDecision['actorFeatures'].shape, (4, 5, 46))
            for index, action in enumerate(first.selectActions(observations)):
                self.assertIn(action, observations[GHOST_IDS[index]].state.agents[index + 1].legalActions)
            silent = CommunicatingGhostTeam(18, 'silent')
            silent.selectActions(observations)
            self.assertEqual(silent.messages, (2,) * 4)
            self.assertFalse(silent.lastDecision['messageReady'])
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'Team.pt'
                first.saveCheckpoint(path, {'discount': 1.0})
                loaded, _ = CommunicatingGhostTeam.loadCheckpoint(path, 18)
                loaded.selectActions(observations)
                self.assertEqual(loaded.messages, second.messages)
        finally:
            environment.close()

    def testDenseReturnEqualsTerminalObjective(self):
        for penalty in (2, 5, 10):
            config = EnvironmentConfig(maxEpisodeSteps=30, ghostCapturePenaltySeconds=penalty)
            for outcome, captureSteps in (('escaped', (5,)), ('timeout', ()),
                                          ('lives_exhausted', (5, 10, 15, 20, 30))):
                total = 0
                for step in range(1, 31):
                    captures = sum(captureStep <= step for captureStep in captureSteps)
                    info = EpisodeInfo(42, outcome if step == 30 else None, captures,
                                       step in captureSteps, step, step / 30)
                    total += getGhostLearningReward(info, config)
                terminal = RewardManager(config).calculateRewards(len(captureSteps), outcome, 30)['blinky']
                self.assertAlmostEqual(total, terminal * config.maxEpisodeSteps * config.stepSeconds)

    def testSilentActionsAndFeaturesIgnoreSenderParametersAndRandomness(self):
        environment = PacmanEnvironment(EnvironmentConfig(maxEpisodeSteps=90))
        try:
            observations, _ = environment.reset(42)
            first = CommunicatingGhostTeam(18, 'silent')
            second = CommunicatingGhostTeam(18, 'silent')
            with torch.no_grad():
                second.sender[-1].bias.copy_(torch.tensor([100.0, -100.0, 0.0]))
            second.messageRng = np.random.default_rng(999)
            pacman = PacmanTimePolicy(8)
            for _ in range(90):
                actions = first.selectActions(observations)
                self.assertEqual(actions, second.selectActions(observations))
                self.assertEqual(first.messages, (2,) * 4)
                self.assertEqual(second.messages, (2,) * 4)
                for key in ('actorFeatures', 'criticFeatures'):
                    np.testing.assert_array_equal(first.lastDecision[key], second.lastDecision[key])
                self.assertFalse(first.lastDecision['messageReady'])
                self.assertAlmostEqual(first.lastDecision['oldLogProbability'], second.lastDecision['oldLogProbability'])
                observations, _, terminated, truncated, _ = environment.step(
                    pacman.selectAction(observations['pacman']), actions)
                if terminated or truncated:
                    break
        finally:
            environment.close()

    def testTeacherFreeTimeOpponentResetFreezeAndFrameAccounting(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'P0.pt'
            PacmanTimePolicy(18).saveCheckpoint(path, {'purpose': 'synthetic unit fixture, not trained P0'})
            trainer = CommunicationPPOTrainer(CommunicationPPOConfig(
                seed=18, episodes=2, maxEpisodeSteps=120, batchEpisodes=1,
                demonstrationEpisodes=0, demonstrationUpdates=0, communication=False), path)
            before = {name: value.clone() for name, value in trainer.pacman.network.state_dict().items()}
            with patch('Source.Training.CommunicationPPOTrainer.CoordinatedGhostTeam',
                       side_effect=AssertionError('Teacher must not be constructed')):
                with patch.object(trainer.pacman, 'reset', wraps=trainer.pacman.reset) as reset:
                    trainer.train()
                    self.assertEqual(reset.call_count, 2)
            self.assertTrue(all(not value.requires_grad for value in trainer.pacman.network.parameters()))
            for name, value in before.items():
                self.assertTrue(torch.equal(value, trainer.pacman.network.state_dict()[name]))
            self.assertEqual(trainer.metrics['simulationFrames'], sum(row['stepCount'] for row in trainer.history))
            self.assertGreater(trainer.metrics['ghostMovementChoices'], 0)
            self.assertLessEqual(trainer.metrics['movementChoiceFrames'], trainer.metrics['simulationFrames'])
            self.assertEqual(trainer.metrics['messageDecisionFrames'], 0)
            self.assertGreater(trainer.metrics['gradientUpdates'], 0)
            self.assertGreater(trainer.metrics['actorGradientUpdates'], 0)

    def testUndiscountedGAEMonteCarloLimit(self):
        advantages, returns = getAdvantages([1, 2, 3], [0.5, 0.6, 0.7], 1)
        np.testing.assert_allclose(returns, [6, 5, 3], atol=1e-6)
        np.testing.assert_allclose(advantages, [5.5, 4.4, 2.3], atol=1e-6)

    def testStoredJointLogProbabilityMatchesPPORecomputation(self):
        environment = PacmanEnvironment()
        try:
            observations, _ = environment.reset(42)
            team = CommunicatingGhostTeam(18)
            team.selectActions(observations)
            row = team.lastDecision
            inputs = torch.tensor(row['actorFeatures'].tolist(), dtype=torch.float32)
            masks = torch.tensor(row['masks'].tolist(), dtype=torch.bool)
            actions = torch.tensor(row['actions'].tolist(), dtype=torch.long)
            actorDistribution = torch.distributions.Categorical(logits=team.actor(inputs).squeeze(-1).masked_fill(~masks, -1e9))
            senderDistribution = torch.distributions.Categorical(logits=team.sender(torch.tensor(row['senderFeatures'].tolist(), dtype=torch.float32)))
            value = actorDistribution.log_prob(actions).sum() + senderDistribution.log_prob(torch.tensor(row['sampledMessages'].tolist())).sum()
            self.assertAlmostEqual(float(value), row['oldLogProbability'], places=5)
        finally:
            environment.close()

    def testZeroDemonstrationSilentPPO(self):
        with self.assertRaises(ValueError):
            CommunicationPPOConfig(demonstrationEpisodes=0, demonstrationUpdates=1)
        with self.assertRaises(ValueError):
            CommunicationPPOConfig(demonstrationEpisodes=1, demonstrationUpdates=0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'Pacman.pt'
            ghostPath = Path(directory) / 'Ghosts.pt'
            DQNPacmanPolicy(18).saveCheckpoint(path, {'discount': 1.0})
            config = CommunicationPPOConfig(
                seed=18, episodes=2, demonstrationEpisodes=0, demonstrationUpdates=0,
                communication=False, maxEpisodeSteps=30, batchEpisodes=1)
            trainer = CommunicationPPOTrainer(config, path)
            criticBefore = [value.detach().clone() for value in trainer.team.critic.parameters()]
            senderBefore = [value.detach().clone() for value in trainer.team.sender.parameters()]
            trainer.train()
            self.assertEqual(len(trainer.history), 2)
            self.assertEqual(trainer.demonstrationHistory, [])
            self.assertEqual(trainer.demonstrations, [])
            self.assertTrue(any(
                not torch.equal(old, current)
                for old, current in zip(criticBefore, trainer.team.critic.parameters())))
            self.assertTrue(all(
                torch.equal(old, current)
                for old, current in zip(senderBefore, trainer.team.sender.parameters())))
            trainer.saveCheckpoint(ghostPath)
            _, metadata = CommunicatingGhostTeam.loadCheckpoint(ghostPath, communicationMode='silent')
            self.assertFalse(metadata['demonstrationAssisted'])
            self.assertFalse(metadata['communicationEnabled'])

    def testTimeTrainedPacmanCheckpointWithSilentGhosts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'TimePacman.pt'
            PacmanTimePolicy(18).saveCheckpoint(path, {'trainingStage': 'test'})
            trainer = CommunicationPPOTrainer(
                CommunicationPPOConfig(seed=18, episodes=2, demonstrationEpisodes=0,
                    demonstrationUpdates=0, communication=False, maxEpisodeSteps=30, batchEpisodes=1),
                path)
            self.assertIsInstance(trainer.pacman, PacmanTimePolicy)
            originalHash = trainer.pacmanHash
            trainer.train()
            self.assertEqual(len(trainer.history), 2)
            self.assertEqual(originalHash, trainer.pacmanHash)
            self.assertEqual(trainer.pacmanVersion, PacmanTimePolicy.VERSION)

    def testRealPPOUpdateAgainstFrozenPacman(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'Pacman.pt'
            policy = DQNPacmanPolicy(18)
            policy.saveCheckpoint(path, {'discount': 1.0})
            trainer = CommunicationPPOTrainer(CommunicationPPOConfig(seed=18, episodes=2, demonstrationEpisodes=1,
                demonstrationUpdates=2, maxEpisodeSteps=30, batchEpisodes=1), path)
            before = [value.clone() for value in trainer.team.critic.parameters()]
            trainer.train()
            self.assertEqual(len(trainer.history), 2)
            self.assertEqual(len(trainer.demonstrationHistory), 1)
            self.assertTrue(any(not torch.equal(old, value) for old, value in zip(before, trainer.team.critic.parameters())))
            for network in (trainer.team.actor, trainer.team.sender, trainer.team.critic):
                self.assertTrue(all(torch.isfinite(value).all() for value in network.parameters()))
