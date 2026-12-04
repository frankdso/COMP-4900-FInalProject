

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from Pivot.EvaluateP1Pair import TRANSFER_OPPONENTS, verifyRuntimeSources
from Pivot.RunP1Pair import evaluatePair, fileHash, trainArm, validateGhostOpponent
from Source.Training.PacmanTimeTrainer import PacmanFrameSchedule, PacmanTimeConfig, PacmanTimeTrainer


class TestP1Pair(TestCase):
    def testTeacherAssistedOpponentRequiresDeclaredProvenance(self):
        profile = {'g1': {}}
        metadata = {'pacmanCheckpointHash': 'p0', 'communicationEnabled': False, 'demonstrationAssisted': True}
        with self.assertRaises(ValueError):
            validateGhostOpponent(profile, metadata, 'p0')
        profile['g1']['teacherAssisted'] = True
        validateGhostOpponent(profile, metadata, 'p0')
        with self.assertRaises(ValueError):
            validateGhostOpponent(profile, metadata, 'different-p0')

    def setUp(self):
        self.config = PacmanTimeConfig(
            episodes=30, maxEpisodeSteps=30, demonstrationEpisodes=0, warmStartUpdates=0,
            demonstrationReplayFraction=0, imitationWeight=0, curriculumFraction=0,
            opponents=('coordinated',), returnDecisions=2, batchSize=2,
        )

    def testExactFrameClockWithPartialEpisode(self):
        trainer = PacmanTimeTrainer(self.config)
        schedule = PacmanFrameSchedule(frames=17, firstUpdateFrame=9, updateEveryFrames=4)
        trainArm(trainer, schedule, lambda: None)
        self.assertEqual(trainer.steps, 17)
        self.assertEqual(trainer.scheduledUpdateFrames, [9, 13, 17])
        self.assertEqual(trainer.updates, 3)
        self.assertEqual(trainer.completedEpisodes, 0)
        self.assertTrue(trainer.history[0]['budgetCutoff'])
        self.assertIsNone(trainer.history[0]['outcome'])
        self.assertAlmostEqual(trainer.history[0]['objectiveSeconds'], -17 / 30)
        self.assertEqual(len(trainer.replay), trainer.decisions)
        self.assertTrue(all(not row.terminal for row in trainer.replay))

    def testReplayWarmupAndSingleOpponentAreRequired(self):
        with self.assertRaisesRegex(ValueError, 'replay warm-up'):
            PacmanFrameSchedule(17, 8, 4).validate(self.config)
        with self.assertRaisesRegex(ValueError, 'one fixed opponent'):
            PacmanFrameSchedule(17, 9, 4).validate(replace(self.config, opponents=('coordinated', 'random')))

    def testEvaluationKeepsCompletedGamesAtTimeout(self):
        cases = [{'episodeId': 0, 'mazeIndex': 0, 'environmentSeed': 1, 'ghostSeed': 2, 'exitColumns': [1, 3]}]
        policies = {name: Path(f'{name}.pt') for name in ('P0', 'P1', 'P1-Control')}

        def play(case, _, opponent, **kwargs):
            return {**case, 'opponent': opponent, 'outcome': 'escaped', 'captures': 0,
                    'elapsedSeconds': 1, 'objectiveSeconds': -1, 'exits': [[16, 0], [48, 0]],
                    'behavior': {'reversals': 0, 'traveledPixels': 1}}

        def timeoutAfterOne(case, policy, opponent, **kwargs):
            if (directory / 'G1-P0-0000.json').is_file():
                raise TimeoutError('simulated evaluation deadline')
            return play(case, policy, opponent, **kwargs)

        with TemporaryDirectory() as root, patch('Pivot.RunP1Pair.PacmanTimePolicy.loadCheckpoint', return_value=(None, {})):
            directory = Path(root)
            with patch('Pivot.RunP1Pair.runTimeEpisode', side_effect=timeoutAfterOne):
                with self.assertRaises(TimeoutError):
                    evaluatePair(cases, policies, Path('G1.pt'), 30, lambda: None, caseDirectory=directory)
            self.assertEqual(len(list(directory.glob('*.json'))), 1)
            with patch('Pivot.RunP1Pair.runTimeEpisode', side_effect=play) as replay:
                result = evaluatePair(cases, policies, Path('G1.pt'), 30, lambda: None, caseDirectory=directory)
            self.assertEqual(replay.call_count, 5)
            self.assertEqual(len(list(directory.glob('*.json'))), 6)
            self.assertEqual(result['G1']['paired']['P1VsControl']['meanCandidateMinusReferenceObjectiveSeconds'], 0)

    def testLockedSuiteReusesOnlyHandwrittenLayout(self):
        cases = [{'episodeId': i, 'mazeIndex': 0, 'environmentSeed': i + 10,
                  'ghostSeed': i + 20, 'exitColumns': [1, 3]} for i in range(2)]
        policies = {name: Path(f'{name}.pt') for name in ('P0', 'P1', 'P1-Control')}

        def play(case, _, opponent, **kwargs):
            return {**case, 'seed': case['environmentSeed'], 'opponent': opponent,
                    'outcome': 'escaped', 'captures': 0, 'elapsedSeconds': 1, 'objectiveSeconds': -1,
                    'exits': [[16, 0], [48, 0]], 'behavior': {'reversals': 0, 'traveledPixels': 1}}

        with (patch('Pivot.RunP1Pair.PacmanTimePolicy.loadCheckpoint', return_value=(None, {})),
              patch('Pivot.RunP1Pair.runTimeEpisode', side_effect=play) as replay):
            result = evaluatePair(cases, policies, Path('G1.pt'), 30, lambda: None, reuseDeterministicLayouts=True)
        self.assertEqual(replay.call_count, 9)
        for name in policies:
            first, second = result['Handwritten']['episodes'][name]
            self.assertEqual(second['reusedLayoutFromCaseId'], first['episodeId'])
            self.assertEqual(second['seed'], cases[1]['environmentSeed'])
            self.assertEqual(second['ghostSeed'], cases[1]['ghostSeed'])
            self.assertNotIn('reusedLayoutFromCaseId', result['G1']['episodes'][name][1])

    def testTransferUsesAlternateLearnedCheckpointAndPursuit(self):
        cases = [{'episodeId': i, 'mazeIndex': 0, 'environmentSeed': i + 10,
                  'ghostSeed': i + 20, 'exitColumns': [1, 3]} for i in range(2)]
        policies = {name: Path(f'{name}.pt') for name in ('P0', 'P1', 'P1-Control')}
        checkpoint = Path('TransferGhosts.pt')

        def play(case, _, opponent, **kwargs):
            self.assertEqual(kwargs['opponentCheckpoint'], checkpoint if opponent == 'frozenLearned' else None)
            return {**case, 'seed': case['environmentSeed'], 'opponent': opponent,
                    'outcome': 'escaped', 'captures': 0, 'elapsedSeconds': 1, 'objectiveSeconds': -1,
                    'exits': [[16, 0], [48, 0]], 'behavior': {'reversals': 0, 'traveledPixels': 1}}

        with (patch('Pivot.RunP1Pair.PacmanTimePolicy.loadCheckpoint', return_value=(None, {})),
              patch('Pivot.RunP1Pair.runTimeEpisode', side_effect=play) as replay):
            result = evaluatePair(cases, policies, checkpoint, 30, lambda: None,
                                  reuseDeterministicLayouts=True, opponents=TRANSFER_OPPONENTS)
        self.assertEqual(replay.call_count, 9)
        self.assertEqual(set(result), {'Learned18001', 'Pursuit'})
        for name in policies:
            self.assertNotIn('reusedLayoutFromCaseId', result['Learned18001']['episodes'][name][1])
            self.assertEqual(result['Pursuit']['episodes'][name][1]['reusedLayoutFromCaseId'], 0)

    def testEvaluationAcceptsRemovedCommentsButRequiresOriginalCodeAndDirectives(self):
        name = 'Source/Policy.py'
        saved = b'# Explain the policy\nvalue = "# literal"  # Inline explanation\nvalue += suffix  # type: ignore\n'
        cleaned = b'\nvalue = "# literal"\nvalue += suffix  # type: ignore\n'
        with TemporaryDirectory() as directory:
            run = Path(directory)
            path = run / name
            path.parent.mkdir()
            path.write_bytes(saved)
            hashes = {name: fileHash(path)}
            with ZipFile(run / 'Source.zip', 'w') as archive:
                archive.writestr(name, saved)
            with patch('Pivot.EvaluateP1Pair.ROOT', run):
                verifyRuntimeSources(run, hashes)
                path.write_bytes(cleaned)
                verifyRuntimeSources(run, hashes)
                for changed in (cleaned.replace(b'literal', b'changed'),
                                cleaned.replace(b'  # type: ignore', b'')):
                    path.write_bytes(changed)
                    with self.assertRaisesRegex(ValueError, name):
                        verifyRuntimeSources(run, hashes)
