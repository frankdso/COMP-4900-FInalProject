"""Frozen-opponent and identical weight-only initialization integration checks."""
import hashlib
from pathlib import Path
import tempfile
import unittest

import torch

from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanEnvironment import PacmanEnvironment, GHOST_IDS
from Source.Evaluation.PacmanTimeEvaluation import FROZEN_OPPONENT, makeOpponent
from Source.Policies.CommunicatingGhostTeam import CommunicatingGhostTeam
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy
from Source.Training.PacmanTimeTrainer import PacmanTimeConfig, PacmanTimeTrainer


class TestVersion2Integration(unittest.TestCase):
    def testSpecifiedFrozenGhostIsSeededLegalAndSilent(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'Ghosts.pt'
            CommunicatingGhostTeam(8, 'silent').saveCheckpoint(path, {'purpose': 'unit fixture'})
            first = makeOpponent(FROZEN_OPPONENT, 18, checkpoint=path)
            second = makeOpponent(FROZEN_OPPONENT, 18, checkpoint=path)
            before = {name: value.clone() for name, value in first.actor.state_dict().items()}
            environment = PacmanEnvironment(EnvironmentConfig(maxEpisodeSteps=60))
            pacman = PacmanTimePolicy(7)
            try:
                observations, _ = environment.reset(42)
                for _ in range(60):
                    actions = first.selectActions(observations)
                    self.assertEqual(actions, second.selectActions(observations))
                    self.assertEqual(first.messages, (2,) * 4)
                    for name, action in zip(GHOST_IDS, actions):
                        self.assertIn(action, observations[name].state.agents[GHOST_IDS.index(name) + 1].legalActions)
                    observations, _, terminated, truncated, _ = environment.step(pacman.selectAction(observations['pacman']), actions)
                    if terminated or truncated:
                        break
            finally:
                environment.close()
            for network in (first.actor, first.sender, first.critic):
                self.assertTrue(all(not parameter.requires_grad for parameter in network.parameters()))
            for name, value in before.items():
                self.assertTrue(torch.equal(value, first.actor.state_dict()[name]))
            with self.assertRaises(ValueError):
                makeOpponent(FROZEN_OPPONENT, 18)

    def testMatchedWarmStartAndRealUpdateLeaveParentsFrozen(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            p0Path, ghostPath = root / 'P0.pt', root / 'Ghost.pt'
            PacmanTimePolicy(8).saveCheckpoint(p0Path, {'purpose': 'synthetic unit fixture'})
            CommunicatingGhostTeam(8, 'silent').saveCheckpoint(ghostPath, {'purpose': 'unit fixture'})
            p0Hash = hashlib.sha256(p0Path.read_bytes()).hexdigest()
            ghostHash = hashlib.sha256(ghostPath.read_bytes()).hexdigest()
            common = dict(seed=18, episodes=1, demonstrationEpisodes=0, warmStartUpdates=0,
                          maxEpisodeSteps=120, batchSize=2, replayCapacity=1000,
                          trainEveryDecisions=1)
            treatment = PacmanTimeTrainer(PacmanTimeConfig(
                **common, opponents=(FROZEN_OPPONENT,), frozenGhostCheckpoint=str(ghostPath)))
            control = PacmanTimeTrainer(PacmanTimeConfig(**common, opponents=('coordinated',)))
            for trainer in (treatment, control):
                trainer.initializeFromPolicyCheckpoint(p0Path)
            for name, value in treatment.policy.network.state_dict().items():
                self.assertTrue(torch.equal(value, control.policy.network.state_dict()[name]))
                self.assertTrue(torch.equal(value, treatment.target.state_dict()[name]))
            self.assertEqual(len(treatment.replay), 0)
            self.assertEqual(len(treatment.optimizer.state), 0)
            initial = {name: value.clone() for name, value in treatment.policy.network.state_dict().items()}
            treatment.train()
            self.assertGreater(treatment.updates, 0)
            self.assertTrue(any(not torch.equal(value, treatment.policy.network.state_dict()[name]) for name, value in initial.items()))
            self.assertEqual(hashlib.sha256(p0Path.read_bytes()).hexdigest(), p0Hash)
            self.assertEqual(hashlib.sha256(ghostPath.read_bytes()).hexdigest(), ghostHash)
            state = root / 'State.Training.pt'
            treatment.saveTrainingState(state)
            resumed = PacmanTimeTrainer.loadTrainingState(state)
            self.assertEqual(resumed.startingPolicyCheckpoint, treatment.startingPolicyCheckpoint)
            self.assertEqual(resumed.frozenOpponentIdentity, treatment.frozenOpponentIdentity)
            with self.assertRaises(RuntimeError):
                treatment.initializeFromPolicyCheckpoint(p0Path)

    def testFrozenCheckpointAndWarmStartConfigurationFailExplicitly(self):
        with self.assertRaises(ValueError):
            PacmanTimeConfig(opponents=(FROZEN_OPPONENT,))
        with self.assertRaises(ValueError):
            PacmanTimeConfig(opponents=('coordinated',), frozenGhostCheckpoint='unused.pt')
        trainer = PacmanTimeTrainer(PacmanTimeConfig(episodes=1))
        with self.assertRaises(ValueError):
            trainer.initializeFromPolicyCheckpoint(Path('must-not-read.pt'))
