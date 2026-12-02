"""Budget interruption, protocol isolation and unchanged PPO regression checks."""
from dataclasses import replace
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from Pivot.RunG1Pilot import PilotLimit, pairedComparison, evaluateCase, restoreEpisodeBoundary, writeJson
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy
from Source.Training.CommunicationPPOTrainer import CommunicationPPOConfig, CommunicationPPOTrainer, getAdvantages


class TestG1Pilot(unittest.TestCase):
    def makeTrainer(self, path):
        return CommunicationPPOTrainer(CommunicationPPOConfig(seed=41, episodes=2,
            demonstrationEpisodes=0, demonstrationUpdates=0, communication=False,
            maxEpisodeSteps=30, batchEpisodes=1), path)

    def testHooksPreserveUnboundedLearning(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'P0.pt'
            PacmanTimePolicy(7).saveCheckpoint(path, {})
            original = self.makeTrainer(path)
            original.train()
            current = self.makeTrainer(path)
            callbacks = []
            current.train(lambda trainer, stage: callbacks.append(len(trainer.history)),
                          stopCheck=lambda: None, progressEvery=1)
            self.assertEqual(callbacks, [1, 2])
            self.assertEqual(original.metrics, current.metrics)
            self.assertEqual([row['teamScoreSeconds'] for row in original.history],
                             [row['teamScoreSeconds'] for row in current.history])
            for network in ('actor', 'critic', 'sender'):
                self.assertTrue(all(torch.equal(value, getattr(current.team, network).state_dict()[key])
                    for key, value in getattr(original.team, network).state_dict().items()))

    def testFrameStopPreservesPartialWithoutFakeTerminal(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'P0.pt'
            PacmanTimePolicy(7).saveCheckpoint(path, {})
            trainer = self.makeTrainer(path)

            def stop():
                partial = getattr(trainer, 'partialEpisode', None)
                if partial and len(partial['rows']) >= 7:
                    raise PilotLimit('frame_limit')

            with self.assertRaises(PilotLimit):
                trainer.train(stopCheck=stop)
            self.assertEqual(len(trainer.partialEpisode['rows']), 7)
            self.assertEqual(len(trainer.partialEpisode['rewards']), 7)
            self.assertFalse(trainer.partialEpisode['state'].terminated)
            self.assertEqual(trainer.history, [])
            self.assertEqual(trainer.metrics['gradientUpdates'], 0)

    def testScheduledPositionRewardReachesPpoAndCancelsAtTimeout(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'P0.pt'
            PacmanTimePolicy(7).saveCheckpoint(path, {})
            trainer = self.makeTrainer(path)
            with patch('Source.Training.CommunicationPPOTrainer.getAdvantages', wraps=getAdvantages) as returns:
                trainer.train(episodeSeeds={0: 121, 1: 122},
                              potentialSeconds=lambda obs, config: 0.2 + obs.state.stepCount / 100)
            self.assertEqual([row['environmentSeed'] for row in trainer.history], [121, 122])
            for row, call in zip(trainer.history, returns.call_args_list, strict=True):
                self.assertEqual(row['outcome'], 'timeout')
                self.assertAlmostEqual(row['shapingSeconds'], -0.2)
                self.assertAlmostEqual(row['teamScoreSeconds'], 1.0)
                rewards = call.args[0]
                self.assertAlmostEqual(rewards[0], (1/30 + 0.01)/10)
                self.assertAlmostEqual(rewards[-1], (1/30 - 0.49)/10)
                self.assertAlmostEqual(sum(rewards), 0.08)

    def testContinuationFromCompletedBatchMatchesUninterruptedTraining(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'P0.pt'
            PacmanTimePolicy(7).saveCheckpoint(path, {})
            original = self.makeTrainer(path)
            original.train()
            first = CommunicationPPOTrainer(replace(original.config, episodes=1), path)
            first.train()
            first.saveCheckpoint(root / 'Final.pt')
            writeJson(root / 'TrainingHistory.json', first.history)
            writeJson(root / 'PPOUpdates.json', first.updateHistory)
            torch.save({'optimizer': first.optimizer.state_dict(), 'rng': first.rng.bit_generator.state,
                        'torchRng': torch.get_rng_state(), 'actionRng': first.team.actionRng.bit_generator.state,
                        'messageRng': first.team.messageRng.bit_generator.state, 'pendingBatch': first.pendingBatch,
                        'partialEpisode': first.partialEpisode}, root / 'Recovery.Training.pt')
            report = {'status': 'completed_episode_budget', 'episodesCompleted': 1, 'metrics': first.metrics,
                      'checkpointHashes': {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                                           for name in ('Final.pt', 'Recovery.Training.pt')}}
            continued = self.makeTrainer(path)
            batch = restoreEpisodeBoundary(continued, root, report, continueCompleted=True)
            continued.train(resumeBatch=batch)
            self.assertEqual(original.metrics, continued.metrics)
            self.assertEqual([row['environmentSeed'] for row in original.history],
                             [row['environmentSeed'] for row in continued.history])
            self.assertEqual([row['teamScoreSeconds'] for row in original.history],
                             [row['teamScoreSeconds'] for row in continued.history])
            for network in ('actor', 'critic', 'sender'):
                self.assertTrue(all(torch.equal(value, getattr(continued.team, network).state_dict()[key])
                    for key, value in getattr(original.team, network).state_dict().items()))
            rewardBranch = CommunicationPPOTrainer(replace(original.config, capturePenaltySeconds=5.0), path)
            with self.assertRaisesRegex(ValueError, 'completed episode boundary'):
                restoreEpisodeBoundary(rewardBranch, root, report, continueCompleted=True)
            restoreEpisodeBoundary(rewardBranch, root, report, continueCompleted=True, parentCapturePenalty=2.0)
            self.assertEqual(rewardBranch.config.capturePenaltySeconds, 5.0)
            self.assertEqual(rewardBranch.metrics, first.metrics)

    def testReservedResetRejectedAndEvaluationInterruptible(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'P0.pt'
            PacmanTimePolicy(7).saveCheckpoint(path, {})
            trainer = self.makeTrainer(path)
            first = int(np.random.default_rng(51).integers(0, 2**31))
            trainer.train(reservedScenarios={(0, first)})
            self.assertNotEqual(trainer.history[0]['environmentSeed'], first)

            def stop():
                raise PilotLimit('deadline')

            case = {'episodeId': 0, 'mazeIndex': 0, 'environmentSeed': 1, 'ghostSeed': 2}
            with self.assertRaises(PilotLimit):
                evaluateCase(case, trainer.pacman, 'random', None, 30, 2, stop)
            rows = [{'episodeId': 0, 'score': 3., 'outcome': 'escaped'}]
            self.assertEqual(pairedComparison(rows, rows)['meanScoreGainSeconds'], 0)
