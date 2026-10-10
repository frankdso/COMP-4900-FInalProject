"""Time objective, motion inputs, legal learned control and real training checks."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

from Source.Environment.Action import Action, ACTION_ORDER
from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanEnvironment import PacmanEnvironment, EpisodeInfo
from Source.Environment.PacmanTimeFeatures import FEATURE_COUNT, FEATURE_NAMES, getPacmanTimeFeatures, getTimePotential
from Source.Environment.PacmanTimeRewards import getTimeReward
from Source.Evaluation.PacmanTimeEvaluation import runTimeEpisode
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy
from Source.Training.PacmanTimeTrainer import PacmanTimeConfig, PacmanTimeTrainer, TimeTransition, getDoubleDQNTargets
from Source.Training.PacmanTimeReturns import combineTimeTransitions
from Source.Evaluation.PacmanTimeQualification import qualifyTimeRows


class TestPacmanTime(unittest.TestCase):
    def score(self, steps: int, outcome: str, captureSteps: tuple[int, ...] = ()) -> float:
        config = EnvironmentConfig(maxEpisodeSteps=300)
        return sum(getTimeReward(EpisodeInfo(42, outcome if step == steps else None,
                   sum(value <= step for value in captureSteps), step in captureSteps, step,
                   step * config.stepSeconds), config, 1.0) for step in range(1, steps + 1))

    def testSuccessfulTimeAndSacrificeHaveNoLifePriority(self) -> None:
        self.assertAlmostEqual(self.score(90, 'escaped', (20,)), -3.0)
        self.assertGreater(self.score(90, 'escaped', (20,)), self.score(120, 'escaped'))

    def testFailureCannotBenefitFromEarlySuicide(self) -> None:
        self.assertAlmostEqual(self.score(10, 'lives_exhausted'), -20.0)
        self.assertAlmostEqual(self.score(250, 'lives_exhausted'), -20.0)
        self.assertAlmostEqual(self.score(300, 'timeout'), -20.0)
        self.assertGreater(self.score(300, 'escaped'), self.score(10, 'lives_exhausted'))

    def testMotionFeaturesLivesAndMasks(self) -> None:
        environment = PacmanEnvironment()
        observations, _ = environment.reset(42)
        observation = observations['pacman']
        features, mask = getPacmanTimeFeatures(observation)
        self.assertEqual(features.shape, (5, FEATURE_COUNT))
        self.assertTrue(np.isfinite(features).all())
        self.assertFalse(mask[-1])
        ghost = replace(observation.state.agents[1], direction=Action.UP, target=(100.0, 100.0))
        changed = replace(observation, state=replace(observation.state, lives=1,
                          agents=(observation.state.agents[0], ghost, *observation.state.agents[2:])))
        newFeatures, _ = getPacmanTimeFeatures(changed)
        self.assertFalse(np.array_equal(features, newFeatures))
        self.assertAlmostEqual(newFeatures[0, FEATURE_NAMES.index('lives')], 0.2)
        self.assertEqual(newFeatures[0, FEATURE_NAMES.index('blinky:up')], 1.0)
        terminal = replace(observation, state=replace(observation.state, terminated=True))
        self.assertEqual(getTimePotential(terminal, 100, 10), 0.0)
        environment.close()

    def testDoubleDQNOnlineSelectionMaskAndTerminal(self) -> None:
        online = torch.tensor([[10.0, 1.0, 2.0], [0.0, 5.0, 3.0]])
        target = torch.tensor([[100.0, 20.0, 30.0], [100.0, 20.0, 30.0]])
        mask = torch.tensor([[False, True, True], [True, True, True]])
        result = getDoubleDQNTargets(online, target, mask, torch.tensor([1.0, -2.0]), torch.tensor([False, True]))
        self.assertEqual(result.tolist(), [31.0, -2.0])

    def testHeldReverseExecutesOnceAndInterruptsOnCapture(self) -> None:
        environment = PacmanEnvironment(EnvironmentConfig(ghostsEnabled=False))
        observations, _ = environment.reset(42)
        policy = PacmanTimePolicy(8)
        observation = observations['pacman']
        reverse = Action(-observation.state.agents[0].direction)
        policy.holdAction(observation, reverse)
        ghosts = [environment.getValidActions(name)[0] for name in ('blinky', 'pinky', 'inky', 'clyde')]
        observations, _, _, _, _ = environment.step(reverse, ghosts)
        self.assertEqual(policy.selectAction(observations['pacman']), reverse)
        lostLife = replace(observations['pacman'], state=replace(observations['pacman'].state, lives=4))
        self.assertTrue(policy.shouldDecide(lostLife))
        environment.close()

    def testRealUpdateReloadAndExactTrainingState(self) -> None:
        config = PacmanTimeConfig(episodes=1, demonstrationEpisodes=1, warmStartUpdates=2,
                                  maxEpisodeSteps=180, batchSize=2, replayCapacity=1000, opponents=('solo',))
        trainer = PacmanTimeTrainer(config)
        before = {name: value.clone() for name, value in trainer.policy.network.state_dict().items()}
        trainer.train()
        self.assertGreater(trainer.updates, 0)
        self.assertTrue(any(not torch.equal(value, trainer.policy.network.state_dict()[name]) for name, value in before.items()))
        self.assertTrue(all(torch.isfinite(value).all() for value in trainer.policy.network.parameters()))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'Policy.pt'
            trainer.saveCheckpoint(path)
            loaded, _ = PacmanTimePolicy.loadCheckpoint(path)
            for name, value in trainer.policy.network.state_dict().items():
                self.assertTrue(torch.equal(value, loaded.network.state_dict()[name]))
            with self.assertRaises(FileExistsError):
                trainer.saveCheckpoint(path)
            statePath = Path(directory) / 'State.pt'
            trainer.saveTrainingState(statePath)
            resumed = PacmanTimeTrainer.loadTrainingState(statePath)
            self.assertEqual(trainer.completedEpisodes, resumed.completedEpisodes)
            self.assertEqual(trainer.rng.random(), resumed.rng.random())
            self.assertAlmostEqual(trainer.update(), resumed.update(), places=6)

    def testFrozenEvaluationDoesNotUpdateWeights(self) -> None:
        policy = PacmanTimePolicy(4)
        before = {name: value.clone() for name, value in policy.network.state_dict().items()}
        case = {'episodeId': 0, 'mazeIndex': 0, 'environmentSeed': 80000000, 'ghostSeed': 81000000, 'exitColumns': [0, 0]}
        first = runTimeEpisode(case, policy, 'pursuit', maxSteps=60)
        second = runTimeEpisode(case, policy, 'pursuit', maxSteps=60)
        self.assertEqual(first, second)
        for name, value in before.items():
            self.assertTrue(torch.equal(value, policy.network.state_dict()[name]))

    def testPotentialShapingTelescopesInRealRollout(self) -> None:
        trainer = PacmanTimeTrainer(PacmanTimeConfig(episodes=1, demonstrationEpisodes=0,
                   warmStartUpdates=0, maxEpisodeSteps=120, batchSize=1000,
                   replayCapacity=2000, opponents=('pursuit',)))
        row = trainer.runEpisode(0)
        environment = PacmanEnvironment(EnvironmentConfig(mazeIndex=row['mazeIndex'], maxEpisodeSteps=120))
        observations, _ = environment.reset(row['environmentSeed'])
        initial = getTimePotential(observations['pacman'], 100, trainer.config.rewardScale)
        self.assertAlmostEqual(row['shapedReturn'],
                               row['objectiveSeconds'] / trainer.config.rewardScale - initial, places=6)
        environment.close()

    def testFailedDemonstrationIsNotAnExpertLabel(self) -> None:
        trainer = PacmanTimeTrainer(PacmanTimeConfig(episodes=1, demonstrationEpisodes=1,
                   warmStartUpdates=0, maxEpisodeSteps=30, opponents=('solo',)))
        result = trainer.runEpisode(0, demonstration=True)
        self.assertEqual(result['outcome'], 'timeout')
        self.assertEqual(len(trainer.demonstrations), 0)
        self.assertEqual(len(trainer.demonstrationReplay), 0)
        self.assertGreater(len(trainer.replay), 0)

    def testMultiStepReturnUsesLastStateAndNeverCrossesTerminal(self) -> None:
        first = TimeTransition(np.zeros((5, FEATURE_COUNT)), 2, -0.1,
                               np.ones((5, FEATURE_COUNT)), np.ones(5, dtype=bool), False)
        last = replace(first, actionIndex=3, reward=-2.0, nextFeatures=np.full((5, FEATURE_COUNT), 7), terminal=True)
        combined = combineTimeTransitions([first, last])
        self.assertAlmostEqual(combined.reward, -2.1)
        self.assertEqual(combined.actionIndex, 2)
        self.assertTrue(combined.terminal)
        self.assertTrue(np.array_equal(combined.nextFeatures, last.nextFeatures))
        with self.assertRaises(ValueError):
            combineTimeTransitions([last, first])

    def testFastConditionalTimeCannotHideAFailedEscape(self) -> None:
        rows = [{'opponent': 'random', 'episodeId': index, 'policy': 'junction',
                 'outcome': 'escaped', 'elapsedSeconds': 5.0} for index in range(2)]
        rows.extend([{'opponent': 'random', 'episodeId': 0, 'policy': 'learned', 'outcome': 'escaped', 'elapsedSeconds': 3.0},
                     {'opponent': 'random', 'episodeId': 1, 'policy': 'learned', 'outcome': 'lives_exhausted', 'elapsedSeconds': 1.0}])
        result = qualifyTimeRows(rows)
        self.assertEqual(result['pairedMeanLearnedMinusBaselineSeconds'], -2.0)
        self.assertFalse(result['empiricalImprovement'])


if __name__ == '__main__':
    unittest.main()
