"""Bounded, teacher-free G1 development pilot; run with python -m Pivot.RunG1Pilot."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import time
import traceback
import zipfile

import numpy as np
import torch

from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanEnvironment import PacmanEnvironment, GHOST_IDS
from Source.Environment.GhostLearningRewards import getGhostLearningReward
from Source.Evaluation.BaselineEvaluation import buildEpisodeSuite
from Source.Evaluation.PacmanTimeEvaluation import makeOpponent, getGhostActions
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy
from Source.Policies.CommunicatingGhostTeam import CommunicatingGhostTeam
from Source.Training.CommunicationPPOTrainer import CommunicationPPOConfig, CommunicationPPOTrainer

ROOT = Path(__file__).resolve().parents[1]


class PilotLimit(RuntimeError):
    """Budget stop; incomplete trajectories are never given artificial terminals."""


def writeJson(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')

    for attempt in range(8):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.05 * (attempt + 1))


def restoreEpisodeBoundary(trainer, source: Path, interrupted: dict, *, continueCompleted=False,
                           parentCapturePenalty=None):
    """Restore a trusted local run at a completed episode boundary."""
    checkpoint = 'Final.pt' if continueCompleted else 'Stopped.pt'
    for name in (checkpoint, 'Recovery.Training.pt'):
        digest = hashlib.sha256((source / name).read_bytes()).hexdigest()
        if digest != interrupted['checkpointHashes'][name]:
            raise ValueError(f'Recovery hash mismatch for {name}')
    history = json.loads((source / 'TrainingHistory.json').read_text(encoding='utf-8'))
    updates = json.loads((source / 'PPOUpdates.json').read_text(encoding='utf-8'))

    recovery = torch.load(source / 'Recovery.Training.pt', map_location='cpu', weights_only=False)
    weights = torch.load(source / checkpoint, map_location='cpu', weights_only=True)
    config = trainer.config
    count = len(history)
    remainder = count % config.batchEpisodes
    pendingFrames = sum(row['simulationFrames'] for row in history[count - remainder:])
    expectedConfig = asdict(config)
    if continueCompleted:
        if interrupted['status'] != 'completed_episode_budget' or remainder:
            raise ValueError('Continuation requires a completed run at a PPO batch boundary')
        expectedConfig['episodes'] = count
        if parentCapturePenalty is not None:
            expectedConfig['capturePenaltySeconds'] = parentCapturePenalty
    if (recovery['partialEpisode'] is not None or count != interrupted['episodesCompleted']
            or not 0 < count < config.episodes or pendingFrames != len(recovery['pendingBatch'])
            or len(updates) != interrupted['metrics']['gradientUpdates']
            or weights['metadata']['trainingConfig'] != expectedConfig
            or weights['metadata']['pacmanCheckpointHash'] != trainer.pacmanHash
            or weights['metadata']['trainingMetrics'] != interrupted['metrics']):
        raise ValueError('Recovery data does not describe a completed episode boundary')
    for name in ('actor', 'critic', 'sender'):
        getattr(trainer.team, name).load_state_dict(weights[name])
    trainer.optimizer.load_state_dict(recovery['optimizer'])
    trainer.rng.bit_generator.state = recovery['rng']
    trainer.team.actionRng.bit_generator.state = recovery['actionRng']
    trainer.team.messageRng.bit_generator.state = recovery['messageRng']
    torch.set_rng_state(recovery['torchRng'])
    trainer.history = history
    trainer.updateHistory = updates
    trainer.metrics = dict(interrupted['metrics'])
    return recovery['pendingBatch']


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {'cases': 0}
    successes = [row['elapsedSeconds'] for row in rows if row['outcome'] == 'escaped']
    frames = sum(row['stepCount'] for row in rows)
    return {'cases': len(rows), 'meanPenalizedDelaySeconds': statistics.mean(row['score'] for row in rows),
            'meanDurationSeconds': statistics.mean(row['elapsedSeconds'] for row in rows),
            'medianDurationSeconds': statistics.median(row['elapsedSeconds'] for row in rows),
            'meanFirstLifeSeconds': statistics.mean(row['firstLifeSeconds'] for row in rows),
            'meanAfterFirstCaptureSeconds': statistics.mean(row['afterFirstCaptureSeconds'] for row in rows),
            'successfulEscapes': len(successes),
            'meanSuccessfulEscapeSeconds': statistics.mean(successes) if successes else None,
            'escapeRate': len(successes) / len(rows),
            'eliminationRate': sum(row['outcome'] == 'lives_exhausted' for row in rows) / len(rows),
            'timeoutRate': sum(row['outcome'] == 'timeout' for row in rows) / len(rows),
            'meanCaptures': statistics.mean(row['captures'] for row in rows),
            'meanRemainingLives': statistics.mean(5 - row['captures'] for row in rows),
            'simulationFrames': frames,
            'movementChoiceDensity': sum(row['choiceFrames'] for row in rows) / frames,
            'individualChoicesPerGhostFrame': sum(row['ghostChoices'] for row in rows) / (4 * frames),
            'wallSeconds': sum(row['wallSeconds'] for row in rows)}


def pairedComparison(initial: list[dict], current: list[dict]) -> dict:
    old = {row['episodeId']: row for row in initial}
    pairs = [(old[row['episodeId']], row) for row in current if row['episodeId'] in old]
    differences = np.array([new['score'] - prior['score'] for prior, new in pairs])
    if not len(differences):
        return {'pairedCases': 0}
    rng = np.random.default_rng(18001)
    boot = rng.choice(differences, size=(2000, len(differences))).mean(axis=1)
    return {'pairedCases': len(pairs), 'meanScoreGainSeconds': float(differences.mean()),
            'descriptivePairedBootstrap95': np.quantile(boot, [.025, .975]).tolist(),
            'eliminationRateChange': statistics.mean(int(new['outcome'] == 'lives_exhausted')
                - int(prior['outcome'] == 'lives_exhausted') for prior, new in pairs),
            'caveat': 'Development cases repeat seven layouts; one training seed. Not multi-seed evidence.'}


def evaluateCase(case, pacman, opponentName, checkpoint, maxSteps, captureCost, checkDeadline):
    started = time.monotonic()
    config = EnvironmentConfig(mazeIndex=case['mazeIndex'], maxEpisodeSteps=maxSteps,
                               ghostCapturePenaltySeconds=captureCost)
    environment = PacmanEnvironment(config)
    score = 0.0
    firstCaptureSeconds = None
    choiceFrames = ghostChoices = 0
    opponent = makeOpponent(opponentName, case['ghostSeed'], checkpoint=checkpoint)
    try:
        observations, _ = environment.reset(case['environmentSeed'])
        pacman.reset()
        if hasattr(opponent, 'reset'):
            opponent.reset()
        while True:
            checkDeadline()
            counts = sum(sum(observations[name].actionMask) > 1 for name in GHOST_IDS)
            choiceFrames += int(counts > 0)
            ghostChoices += counts
            actions = getGhostActions(opponent, observations)
            assert all(action in observations[name].state.agents[index + 1].legalActions
                       for index, (name, action) in enumerate(zip(GHOST_IDS, actions)))
            action = pacman.selectAction(observations['pacman'])
            assert action in observations['pacman'].state.agents[0].legalActions
            observations, _, terminated, truncated, info = environment.step(action, actions)
            score += getGhostLearningReward(info, config)
            if firstCaptureSeconds is None and info.lifeLost:
                firstCaptureSeconds = info.elapsedSeconds
            if terminated or truncated:
                break
        exits = [int(position[0] / 16) for position in observations['pacman'].state.exits]
        if exits != case['exitColumns']:
            raise RuntimeError('Development case reset differs from declared exit placement')
        expected = (0 if info.outcome == 'lives_exhausted' else info.elapsedSeconds) - captureCost * info.captures
        if abs(score - expected) > 1e-6:
            raise RuntimeError('Incremental ghost reward differs from task score')
        firstLifeSeconds = info.elapsedSeconds if firstCaptureSeconds is None else firstCaptureSeconds
        return {**case, **asdict(info), 'score': score, 'choiceFrames': choiceFrames,
                'firstCaptureSeconds': firstCaptureSeconds, 'firstLifeSeconds': firstLifeSeconds,
                'afterFirstCaptureSeconds': info.elapsedSeconds - firstLifeSeconds,
                'ghostChoices': ghostChoices, 'wallSeconds': time.monotonic() - started}
    finally:
        environment.close()


def runWorker(profile, outputName, deadline, resumeName=None, continueCompleted=False):
    output = Path(outputName)
    started = time.monotonic()
    trainer = None
    evaluations = {}
    status = 'interrupted'
    reason = None
    priorWallSeconds = 0
    independentOpponent = profile.get('trainingPacman')
    rewardComparison = profile.get('rewardComparison')

    def checkDeadline():
        if time.monotonic() >= deadline:
            raise PilotLimit('wall_time_limit')

    def checkTraining():
        checkDeadline()
        partial = trainer.partialEpisode
        partialFrames = len(partial['rows']) if partial is not None else 0
        if trainer.metrics['simulationFrames'] + partialFrames >= profile['budget']['maximumTrainingFrames']:
            raise PilotLimit('simulation_frame_limit')

    def saveProgress(label):
        path = output / f'{label}.pt'
        if path.exists():
            raise FileExistsError(path)
        trainer.saveCheckpoint(path)
        writeJson(output / 'TrainingHistory.json', trainer.history)
        writeJson(output / 'PPOUpdates.json', trainer.updateHistory)
        writeJson(output / 'Progress.json', {'episodes': len(trainer.history), 'metrics': trainer.metrics,
                  'wallSeconds': priorWallSeconds + time.monotonic() - started, 'checkpoint': path.name})
        return path

    def evaluate(label, opponentName, checkpoint=None):
        rows = []
        captureCost = (rewardComparison['evaluationCapturePenaltySeconds'] if rewardComparison
                       else trainer.config.capturePenaltySeconds)
        with torch.random.fork_rng():
            for case in cases:
                checkDeadline()
                row = evaluateCase(case, trainer.pacman, opponentName, checkpoint,
                    trainer.config.maxEpisodeSteps, captureCost, checkDeadline)
                rows.append(row)
                with (output / 'EvaluationEpisodes.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps({'label': label, **row}) + '\n')
        summaries = {'all': summarize(rows), 'byMaze': {str(index): summarize(
            [row for row in rows if row['mazeIndex'] == index]) for index in (0, 1)},
            'byExitPair': {str(key): summarize([row for row in rows if
                (row['mazeIndex'], tuple(row['exitColumns'])) == key]) for key in sorted(
                    {(row['mazeIndex'], tuple(row['exitColumns'])) for row in rows})}, 'episodes': rows}
        if label != 'Episode0' and 'Episode0' in evaluations:
            summaries['versusInitial'] = pairedComparison(evaluations['Episode0']['episodes'], rows)
        evaluations[label] = summaries
        writeJson(output / 'Evaluations.json', evaluations)
        print(f"Evaluation {label}: {json.dumps(summaries['all'])}", flush=True)

    try:
        torch.set_num_threads(1)
        config = CommunicationPPOConfig(**profile['config'])
        opponentPath = ROOT / (independentOpponent['checkpoint'] if independentOpponent else profile['p0Checkpoint'])
        opponentHash = independentOpponent['sha256'] if independentOpponent else profile['p0Sha256']
        if hashlib.sha256(opponentPath.read_bytes()).hexdigest() != opponentHash:
            raise RuntimeError('Training Pac-Man SHA-256 mismatch')
        cases = buildEpisodeSuite(profile['developmentEvaluation']['cases'], profile['developmentEvaluation']['suiteSeed'])
        development = {(case['mazeIndex'], case['environmentSeed']) for case in cases}
        reserved = set(development)
        if independentOpponent:
            holdout = profile['reservedHoldout']
            contents = (ROOT / holdout['path']).read_bytes()
            if hashlib.sha256(contents).hexdigest() != holdout['sha256']:
                raise RuntimeError('Reserved test suite SHA-256 mismatch')
            suite = json.loads(contents)
            heldout = {(case['mazeIndex'], case['environmentSeed']) for case in suite['cases']}
            if (suite['kind'] != 'locked_independent_ghost_test'
                    or suite['trainingPacman'] != independentOpponent
                    or opponentHash == suite['fixedInputHashes']['p0'] or development & heldout):
                raise RuntimeError('Independent opponent or development/test split does not match the test protocol')
            reserved.update(heldout)
        trainer = CommunicationPPOTrainer(config, opponentPath)
        pacmanBefore = {key: value.clone() for key, value in trainer.pacman.network.state_dict().items()}
        senderBefore = {key: value.clone() for key, value in trainer.team.sender.state_dict().items()}
        if trainer.pacmanVersion != PacmanTimePolicy.VERSION or config.communication or config.demonstrationEpisodes or config.demonstrationUpdates:
            raise RuntimeError('Wrong Pac-Man family, teacher or communication settings')
        writeJson(output / 'DevelopmentCases.json', cases)
        resumeBatch = None
        if resumeName is None:
            initial = saveProgress('Episode0')
            evaluate('Episode0', 'frozenLearned', initial)
            for name in profile['developmentEvaluation'].get('references', ('random', 'pursuit', 'coordinated')):
                evaluate(name, name)
        else:
            source = Path(resumeName)
            interrupted = json.loads((source / 'Report.json').read_text(encoding='utf-8'))
            priorWallSeconds = interrupted['wallSeconds']
            parentPenalty = rewardComparison['parentCapturePenaltySeconds'] if rewardComparison else None
            resumeBatch = restoreEpisodeBoundary(trainer, source, interrupted, continueCompleted=continueCompleted,
                                                 parentCapturePenalty=parentPenalty)
            evaluations = json.loads((output / 'Evaluations.json').read_text(encoding='utf-8'))
            print(f'Restored episode {len(trainer.history)} with {len(resumeBatch)} pending PPO frames', flush=True)

        def progress(current, stage):
            count = len(current.history)
            checkpoint = saveProgress(f'Episode{count}')
            print(f"Training episode {count}: score={current.history[-1]['teamScoreSeconds']:.3f}, frames={current.metrics['simulationFrames']}, updates={current.metrics['gradientUpdates']}", flush=True)
            if count in profile['developmentEvaluation']['checkpointEpisodes']:
                evaluate(f'Episode{count}', 'frozenLearned', checkpoint)

        trainer.train(progress, stopCheck=checkTraining, progressEvery=1, reservedScenarios=reserved,
                      resumeBatch=resumeBatch)
        status = 'completed_episode_budget'
    except (PilotLimit, KeyboardInterrupt) as error:
        reason = str(error) or 'keyboard_interrupt'
    except Exception:
        status = 'failed'
        reason = traceback.format_exc()
    finally:
        if trainer is not None:
            saveProgress('Stopped' if status != 'completed_episode_budget' else 'Final')

            torch.save({'optimizer': trainer.optimizer.state_dict(), 'rng': trainer.rng.bit_generator.state,
                        'torchRng': torch.get_rng_state(), 'actionRng': trainer.team.actionRng.bit_generator.state,
                        'messageRng': trainer.team.messageRng.bit_generator.state,
                        'pendingBatch': getattr(trainer, 'pendingBatch', []),
                        'partialEpisode': getattr(trainer, 'partialEpisode', None)}, output / 'Recovery.Training.pt')
            frozen = (hashlib.sha256(trainer.pacmanCheckpoint.read_bytes()).hexdigest() == opponentHash
                      and all(torch.equal(value, trainer.pacman.network.state_dict()[key]) for key, value in pacmanBefore.items()))
            senderUnchanged = all(torch.equal(value, trainer.team.sender.state_dict()[key]) for key, value in senderBefore.items())
            finite = all(torch.isfinite(value).all().item() for network in (trainer.team.actor, trainer.team.critic, trainer.team.sender)
                         for value in network.parameters())
            overlaps = [row for row in trainer.history if (row['mazeIndex'], row['environmentSeed']) in reserved]
            if not frozen or not senderUnchanged or not finite or overlaps or trainer.demonstrations:
                status, reason = 'failed_integrity', 'Frozen/finite/silent/teacher/scenario integrity check failed'
            partial = getattr(trainer, 'partialEpisode', None)
            report = {'status': status, 'reason': reason, 'episodesCompleted': len(trainer.history),
                'metrics': trainer.metrics, 'partialFrames': len(partial['rows']) if partial else 0,
                'wallSeconds': priorWallSeconds + time.monotonic() - started,
                ('trainingPacmanUnchanged' if independentOpponent else 'p0Unchanged'): frozen,
                'senderUnchanged': senderUnchanged, 'parametersFinite': finite,
                'trainingDevelopmentResetSeedOverlap': len(overlaps) if not independentOpponent else sum(
                    (row['mazeIndex'], row['environmentSeed']) in development for row in overlaps),
                'separation': 'Reset-seed-disjoint cases; same seven layout/exit configurations, not unseen mazes.',
                'checkpointHashes': {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in output.glob('*.pt')},
                'limitations': ['One ghost training seed. This worker evaluates development cases only.',
                    'Partial trajectories saved but not converted to terminal episodes or PPO updates.',
                    'Recovery is supported for a verified local logging failure at a completed episode boundary.',
                    'AI-assisted implementation; human review and Mac verification outstanding.']}
            if independentOpponent:
                report['trainingHoldoutResetSeedOverlap'] = sum(
                    (row['mazeIndex'], row['environmentSeed']) in heldout for row in overlaps)
            writeJson(output / 'Report.json', report)
            print(json.dumps(report), flush=True)
        else:
            writeJson(output / 'Report.json', {'status': status, 'reason': reason})
    if status.startswith('failed'):
        raise RuntimeError(reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'Docs/Experiments/G1TeacherFreePilot.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-episodes', choices=(100, 300, 400), type=int, default=100,
                        help='Select the explicit episode cap for the approved run')
    recovery = parser.add_mutually_exclusive_group()
    recovery.add_argument('--resume-from', type=Path, help='Trusted local run that failed while saving a completed episode')
    recovery.add_argument('--continue-from', type=Path, help='Trusted local run that completed at a PPO batch boundary')
    args = parser.parse_args()
    profile = json.loads(args.config.read_text(encoding='utf-8'))
    if args.output.exists():
        parser.error('Output must be a new directory')
    if (profile['budget']['wallLimitMinutesIncludingEvaluations'] > 30
            or profile['budget']['maximumTrainingFrames'] > 360000
            or profile['config']['episodes'] > args.max_episodes):
        parser.error('Requested run exceeds approved pilot budget')
    if 'parentRun' in profile and args.continue_from is None:
        parser.error('This profile requires --continue-from')
    interrupted = None
    source = args.resume_from or args.continue_from
    if source is not None:
        earlierPlan = json.loads((source / 'Plan.json').read_text(encoding='utf-8'))
        interrupted = json.loads((source / 'Report.json').read_text(encoding='utf-8'))
        reason = interrupted.get('reason') or ''
        if args.continue_from is not None:
            previous = earlierPlan['profile']
            count = interrupted['episodesCompleted']
            expectedConfig = {**profile['config'], 'episodes': count}
            if 'rewardComparison' in profile:
                comparison = profile['rewardComparison']
                if (comparison != {'parentCapturePenaltySeconds': 2.0, 'evaluationCapturePenaltySeconds': 2.0}
                        or profile['config']['capturePenaltySeconds'] not in (2.0, 5.0)):
                    parser.error('The bounded reward comparison supports training costs of two and five seconds')
                expectedConfig['capturePenaltySeconds'] = comparison['parentCapturePenaltySeconds']
            priorEvaluation = {key: value for key, value in previous['developmentEvaluation'].items()
                               if key != 'checkpointEpisodes'}
            nextEvaluation = {key: value for key, value in profile['developmentEvaluation'].items()
                              if key != 'checkpointEpisodes'}
            if (previous['config'] != expectedConfig
                    or priorEvaluation != nextEvaluation
                    or previous.get('p0Sha256') != profile.get('p0Sha256')
                    or previous.get('trainingPacman') != profile.get('trainingPacman')
                    or previous.get('reservedHoldout') != profile.get('reservedHoldout')
                    or interrupted['status'] != 'completed_episode_budget' or interrupted['partialFrames']
                    or not 0 < count < profile['config']['episodes']
                    or count % profile['config']['batchEpisodes'] != 0):
                parser.error('Completed-run continuation must retain the original training and evaluation settings')
            if ('parentRun' in profile
                    and (source.resolve() != (ROOT / profile['parentRun']).resolve()
                         or hashlib.sha256((source / 'Plan.json').read_bytes()).hexdigest() != profile['parentPlanSha256']
                         or interrupted['checkpointHashes']['Final.pt'] != profile['parentFinalSha256']
                         or interrupted['checkpointHashes']['Recovery.Training.pt'] != profile['parentTrainingStateSha256'])):
                parser.error('The continuation source differs from the approved parent run')
        elif (earlierPlan['profile'] != profile or interrupted['status'] != 'failed'
              or not all(marker in reason for marker in ('in progress', 'in saveProgress', 'PermissionError'))
              or interrupted['partialFrames']):
            parser.error('This run is not eligible for the completed-episode log-recovery path')
    args.output.mkdir(parents=True)
    git = ['git', '-c', f'safe.directory={ROOT.as_posix()}']
    revision = subprocess.run([*git, 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    sources = sorted([*ROOT.glob('Source/**/*.py'), *ROOT.glob('Pivot/**/*.py')])
    hashes = {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    with zipfile.ZipFile(args.output / 'Source.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sources:
            archive.write(path, path.relative_to(ROOT))
    plan = {'profile': profile, 'revision': revision, 'sourceHashes': hashes,
        'dateUtc': datetime.now(timezone.utc).isoformat(), 'python': platform.python_version(), 'torch': str(torch.__version__),
        'wallEnforcement': 'Worker checks every frame/minibatch; supervisor kills at hard deadline. Five seconds reserved for saving.',
        'scenarioSeparation': 'Reject training (mazeIndex, environmentSeed) pairs reserved by the development suite.'}
    seconds = profile['budget']['wallLimitMinutesIncludingEvaluations'] * 60
    if interrupted is None:
        writeJson(args.output / 'Plan.json', plan)
    else:
        for name in ('Evaluations.json', 'EvaluationEpisodes.jsonl'):
            shutil.copyfile(source / name, args.output / name)
        for checkpoint in source.glob('Episode*.pt'):
            shutil.copyfile(checkpoint, args.output / checkpoint.name)
        continuing = args.continue_from is not None
        if not continuing:
            shutil.copyfile(source / 'Plan.json', args.output / 'Plan.json')
            seconds -= interrupted['wallSeconds']
        weightName = 'Final.pt' if continuing else 'Stopped.pt'
        writeJson(args.output / ('Plan.json' if continuing else 'ResumePlan.json'), {
            **plan, 'sourceRun': source.as_posix(), 'startingEpisode': interrupted['episodesCompleted'],
            'priorWorkerSeconds': interrupted['wallSeconds'],
            'parentPlanSha256': hashlib.sha256((source / 'Plan.json').read_bytes()).hexdigest(),
            'recoveryHashes': {key: interrupted['checkpointHashes'][key]
                               for key in (weightName, 'Recovery.Training.pt')},
        })
        if seconds <= 5:
            parser.error('No time remaining under the original run cap')
    started = time.monotonic()
    process = multiprocessing.get_context('spawn').Process(target=runWorker,
        args=(profile, str(args.output.resolve()), started + seconds - min(5, seconds / 10),
              str(source.resolve()) if source is not None else None, args.continue_from is not None))
    process.start()
    try:
        process.join(max(0, seconds - (time.monotonic() - started)))
    except KeyboardInterrupt:
        process.join(min(5, max(0, seconds - (time.monotonic() - started))))
    if process.is_alive():
        process.terminate()
        process.join(5)
        writeJson(args.output / 'SupervisorStop.json', {'status': 'hard_wall_stop', 'wallSeconds': time.monotonic() - started,
            'note': 'Per-episode checkpoints and completed evaluation journal preserved. Final worker report may be absent.'})
    elif process.exitcode:
        raise SystemExit(process.exitcode)


if __name__ == '__main__':
    main()
