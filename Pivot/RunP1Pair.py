

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import time
import zipfile

import torch

from Pivot.RunG1Pilot import writeJson
from Source.Evaluation.BaselineEvaluation import buildEpisodeSuite
from Source.Evaluation.PacmanTimeEvaluation import FROZEN_OPPONENT, runTimeEpisode, summarizeTimeEpisodes
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy
from Source.Training.PacmanTimeTrainer import PacmanFrameSchedule, PacmanTimeConfig, PacmanTimeTrainer


ROOT = Path(__file__).resolve().parents[1]
OPPONENTS = {'G1': FROZEN_OPPONENT, 'Handwritten': 'coordinated'}
ARMS = {'P1': 'G1', 'P1-Control': 'Handwritten'}
RESET_FIELDS = ('mazeIndex', 'environmentSeed', 'ghostSeed')


def fileHash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validateGhostOpponent(profile: dict, metadata: dict, p0Hash: str) -> None:
    expectsTeacher = profile['g1'].get('teacherAssisted', False)
    if (not isinstance(expectsTeacher, bool) or metadata.get('pacmanCheckpointHash') != p0Hash
            or metadata.get('communicationEnabled') is not False
            or metadata.get('demonstrationAssisted') is not expectsTeacher):
        raise ValueError('Expected a silent G1 trained against pinned P0 with the declared demonstration history')


def makeArms(profile: dict, p0: Path, ghosts: Path, schedule: PacmanFrameSchedule) -> dict:
    trainers = {}
    for arm, team in ARMS.items():
        trainer = PacmanTimeTrainer(PacmanTimeConfig(
            seed=profile['trainingSeed'], episodes=schedule.frames, maxEpisodeSteps=profile['episodeSteps'],
            demonstrationEpisodes=0, warmStartUpdates=0, demonstrationReplayFraction=0.0,
            imitationWeight=0.0, curriculumFraction=0.0,
            opponents=(OPPONENTS[team],), frozenGhostCheckpoint=ghosts.as_posix() if team == 'G1' else None,
        ))
        schedule.validate(trainer.config)
        trainer.initializeFromPolicyCheckpoint(p0)
        trainers[arm] = trainer
    left, right = trainers.values()
    for network in (left.policy.network, right.policy.network, right.target):
        weights = left.target.state_dict()
        if any(not torch.equal(value, weights[key]) for key, value in network.state_dict().items()):
            raise RuntimeError('P1 arms do not start with identical online and target weights')
    if any(trainer.optimizer.state or trainer.replay or trainer.updates for trainer in trainers.values()):
        raise RuntimeError('Adaptation did not start with fresh optimizer/replay state')
    return trainers


def trainArm(trainer: PacmanTimeTrainer, schedule: PacmanFrameSchedule, checkBudget, progress=None) -> None:
    while trainer.steps < schedule.frames:
        checkBudget()
        row = trainer.runEpisode(trainer.completedEpisodes, frameSchedule=schedule, checkBudget=checkBudget)
        if not row['budgetCutoff']:
            trainer.completedEpisodes += 1
        if progress is not None:
            progress()
    expected = list(range(schedule.firstUpdateFrame, schedule.frames + 1, schedule.updateEveryFrames))
    if trainer.steps != schedule.frames or trainer.updates != len(expected) or trainer.scheduledUpdateFrames != expected:
        raise RuntimeError('The arm did not honor the prescribed frame and update schedule')


def comparePolicyRows(reference: list[dict], candidate: list[dict]) -> dict:
    if len(reference) != len(candidate) or [row['episodeId'] for row in reference] != [
            row['episodeId'] for row in candidate]:
        raise ValueError('The evaluation cases do not match')
    pairs = list(zip(reference, candidate))
    times = [b['elapsedSeconds'] - a['elapsedSeconds'] for a, b in pairs
             if a['outcome'] == b['outcome'] == 'escaped']
    return {
        'matchedCases': len(pairs),
        'meanCandidateMinusReferenceObjectiveSeconds': statistics.mean(
            b['objectiveSeconds'] - a['objectiveSeconds'] for a, b in pairs),
        'gainedEscapes': sum(b['outcome'] == 'escaped' and a['outcome'] != 'escaped' for a, b in pairs),
        'lostEscapes': sum(a['outcome'] == 'escaped' and b['outcome'] != 'escaped' for a, b in pairs),
        'bothEscaped': len(times),
        'meanCandidateMinusReferenceEscapeSeconds': statistics.mean(times) if times else None,
    }


def evaluatePair(cases: list[dict], policies: dict[str, Path], ghosts: Path, horizon: int, checkBudget,
                 *, caseDirectory: Path | None = None, reuseDeterministicLayouts: bool = False,
                 opponents: dict[str, str] | None = None) -> dict:
    results = {}
    if caseDirectory is not None:
        caseDirectory.mkdir(parents=True, exist_ok=True)

    def checkFrame(environment, observations):
        checkBudget()

    for team, opponent in (OPPONENTS if opponents is None else opponents).items():
        rows = {}
        for name, path in policies.items():
            policy, _ = PacmanTimePolicy.loadCheckpoint(path)
            rows[name] = []
            layoutRows = {}
            for case in cases:
                checkBudget()
                layout = (case['mazeIndex'], tuple(case['exitColumns']))
                path = (caseDirectory / f"{team}-{name}-{case['episodeId']:04d}.json"
                        if caseDirectory is not None else None)
                cached = path is not None and path.is_file()
                if cached:
                    row = json.loads(path.read_text(encoding='utf-8'))
                elif reuseDeterministicLayouts and opponent in ('coordinated', 'pursuit') and layout in layoutRows:


                    recorded = layoutRows[layout]
                    row = {**recorded, **case, 'seed': case['environmentSeed'],
                           'reusedLayoutFromCaseId': recorded['episodeId']}
                else:
                    row = runTimeEpisode(case, policy, opponent, maxSteps=horizon, renderer=checkFrame,
                                         opponentCheckpoint=ghosts if opponent == FROZEN_OPPONENT else None)
                if (any(row[key] != case[key] for key in ('episodeId', *RESET_FIELDS))
                        or row['opponent'] != opponent
                        or [round(position[0] / 16) for position in row['exits']] != case['exitColumns']):
                    raise RuntimeError('An evaluation case does not match the recorded reset')
                if path is not None and not cached:
                    writeJson(path, row)
                layoutRows.setdefault(layout, row)
                rows[name].append(row)
            print(f'Evaluation: {name} vs {team}, {len(rows[name])}/{len(cases)} cases', flush=True)
        results[team] = {
            'summaries': {name: summarizeTimeEpisodes(games) for name, games in rows.items()},
            'paired': {
                'P1VsControl': comparePolicyRows(rows['P1-Control'], rows['P1']),
                'P1VsP0': comparePolicyRows(rows['P0'], rows['P1']),
                'ControlVsP0': comparePolicyRows(rows['P0'], rows['P1-Control']),
            },
            'episodes': rows,
        }
    return results


def armReport(trainer: PacmanTimeTrainer) -> dict:
    return {'frames': trainer.steps, 'updates': trainer.updates, 'decisions': trainer.decisions,
            'completedEpisodes': trainer.completedEpisodes, 'updateFrames': trainer.scheduledUpdateFrames,
            'startingPolicy': trainer.startingPolicyCheckpoint, 'frozenOpponent': trainer.frozenOpponentIdentity,
            'history': trainer.history}


def runPair(profile: dict, output: Path, *, trainOnly: bool = False) -> dict:
    schedule = PacmanFrameSchedule(**profile['schedule'])
    suite = profile['evaluation']
    if not 1 <= profile['wallSeconds'] <= 1800 or schedule.frames > 100000:
        raise ValueError('Profile exceeds the paired runner limits')
    if suite['cases'] > 28 or not 1 <= profile['episodeSteps'] <= 3600:
        raise ValueError('Evaluation suite or round horizon exceeds runner limits')
    if not 0 <= profile['trainingSeed'] < 2**32:
        raise ValueError('Training seed must fit the seeded NumPy/Torch initialization')
    if profile['purpose'] == 'smoke' and (schedule.frames > 1000 or suite['cases'] > 4 or profile['wallSeconds'] > 180):
        raise ValueError('Smoke profile exceeds the short integration budget')
    paths = {role: ROOT / profile[role]['checkpoint'] for role in ('p0', 'g1')}
    expectedHashes = {role: profile[role]['sha256'] for role in paths}

    def checkInputs():
        if {role: fileHash(path) for role, path in paths.items()} != expectedHashes:
            raise ValueError('Pinned P0 or G1 checkpoint hash differs')

    checkInputs()
    ghostData = torch.load(paths['g1'], map_location='cpu', weights_only=True)['metadata']
    validateGhostOpponent(profile, ghostData, expectedHashes['p0'])
    cases = buildEpisodeSuite(suite['cases'], suite['seed'])
    if any(1000000 <= case['environmentSeed'] < 2000000 for case in cases):
        raise ValueError('Evaluation reset seeds overlap the training seed range')
    trainers = makeArms(profile, paths['p0'], paths['g1'], schedule)
    output.mkdir(parents=True, exist_ok=False)
    sourcePaths = sorted({*ROOT.glob('Source/**/*.py'), *ROOT.glob('Game/**/*.py'),
                          *ROOT.glob('Game/maze*.txt'), *ROOT.glob('Pivot/RunP1Pair.py'),
                          *ROOT.glob('Pivot/RunG1Pilot.py'), ROOT / 'requirements.txt'})
    revision = subprocess.run(['git', '-c', f'safe.directory={ROOT.as_posix()}', 'rev-parse', 'HEAD'],
                              cwd=ROOT, text=True, capture_output=True, check=True).stdout.strip()
    with zipfile.ZipFile(output / 'Source.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sourcePaths:
            archive.write(path, path.relative_to(ROOT))
    writeJson(output / 'Plan.json', {
        'profile': profile, 'gitBase': revision, 'inputHashes': expectedHashes,
        'dateUtc': datetime.now(timezone.utc).isoformat(),
        'runtime': {'python': platform.python_version(), 'platform': platform.platform(), 'torch': str(torch.__version__)},
        'sourceHashes': {path.relative_to(ROOT).as_posix(): fileHash(path) for path in sourcePaths},
        'armConfigs': {arm: asdict(trainer.config) for arm, trainer in trainers.items()},
        'cases': cases, 'startingWeightsMatch': True, 'optimizerAndReplayStartFresh': True,
        'studyCutoff': 'Flush pending returns with bootstrap from the observed board. Preserve natural endings.',
        'frameSchedule': 'Epsilon uses zero-based frame count. Both arms update at the same completed frame numbers.',
    })
    started = time.monotonic()
    lastProgress = started

    def checkBudget():
        if time.monotonic() - started >= profile['wallSeconds']:
            raise TimeoutError('Paired run reached the wall-time limit at a frame boundary')

    policies = {'P0': paths['p0']}
    completed = {}
    writeJson(output / 'Status.json', {'status': 'running'})
    try:
        for name, trainer in trainers.items():
            print(f'{name} training against {ARMS[name]}', flush=True)

            def logProgress():
                nonlocal lastProgress
                now = time.monotonic()
                if now - lastProgress >= 15:
                    writeJson(output / 'Status.json', {
                        'status': 'running', 'activeArm': name,
                        'frames': trainer.steps, 'updates': trainer.updates,
                        'completedEpisodes': trainer.completedEpisodes, 'wallSeconds': now - started,
                    })
                    lastProgress = now

            trainArm(trainer, schedule, checkBudget, logProgress)
            path = output / f'{name}.pt'
            trainer.saveCheckpoint(path)
            policies[name] = path
            completed[name] = {**armReport(trainer), 'checkpointSha256': fileHash(path)}
            writeJson(output / f'{name}Training.json', completed[name])
            print(f'{name}: {trainer.steps} frames, {trainer.updates} updates, {trainer.decisions} decisions', flush=True)
        a, b = trainers.values()
        if any(any(left[field] != right[field] for field in RESET_FIELDS)
               for left, right in zip(a.history, b.history)):
            raise RuntimeError('The arms diverged in their paired training reset sequence')
        checkInputs()
        if not trainOnly:
            results = evaluatePair(cases, policies, paths['g1'], profile['episodeSteps'], checkBudget,
                                   caseDirectory=output / 'EvaluationCases')
            checkInputs()
            writeJson(output / 'Evaluation.json', results)
        report = {'status': 'training_complete' if trainOnly else 'complete',
                  'purpose': profile['purpose'], 'inputsUnchanged': True,
                  'matchedResetPrefixEpisodes': min(len(a.history), len(b.history)),
                  'arms': {name: {key: value for key, value in record.items() if key != 'history'}
                           for name, record in completed.items()},
                  'wallSeconds': time.monotonic() - started}
        writeJson(output / 'Status.json', report)
        return report
    except (Exception, KeyboardInterrupt) as error:
        writeJson(output / 'Status.json', {'status': 'incomplete', 'reason': str(error),
                  'arms': {name: {'frames': trainer.steps, 'updates': trainer.updates,
                                  'recordedEpisodes': len(trainer.history)} for name, trainer in trainers.items()}})
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run-approved', action='store_true', help='Run a reviewed development profile')
    parser.add_argument('--train-only', action='store_true', help='Save both trained checkpoints for separate evaluation')
    args = parser.parse_args()
    profile = json.loads(args.config.read_text(encoding='utf-8'))
    if profile['purpose'] not in ('smoke', 'development'):
        parser.error('Expected a smoke or development profile')
    if profile['purpose'] == 'development' and not args.run_approved:
        parser.error('Review the paired training budget before using --run-approved')
    result = runPair(profile, args.output, trainOnly=args.train_only)
    print(f"Completed {result['purpose']} pair in {result['wallSeconds']:.2f}s. Output: {args.output}")


if __name__ == '__main__':
    main()
