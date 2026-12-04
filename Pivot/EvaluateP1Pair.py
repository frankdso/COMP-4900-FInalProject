"""Evaluate existing P1 checkpoints with a separate wall budget and saved cases."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
import shutil
import time
import tokenize
import zipfile

import torch

from Pivot.ReportP1Pair import verifyTraining
from Pivot.RunP1Pair import ARMS, OPPONENTS, ROOT, evaluatePair, fileHash
from Pivot.RunG1Pilot import writeJson
from Source.Evaluation.PacmanTimeEvaluation import FROZEN_OPPONENT


TRANSFER_OPPONENTS = {'Learned18001': FROZEN_OPPONENT, 'Pursuit': 'pursuit'}
INDEPENDENT_OPPONENTS = {'Independent18003': FROZEN_OPPONENT}


def removeExplanatoryComments(source: bytes) -> bytes:
    """Strip ordinary Python comments while preserving directives and source line numbers."""
    encoding, _ = tokenize.detect_encoding(BytesIO(source).readline)
    tokens = tokenize.tokenize(BytesIO(source).readline)
    lines = list(StringIO(source.decode(encoding), newline=''))
    directives = re.compile(
        r'^#\s*(?:type\s*:|noqa\b|nosec\b|(?:pylint|ruff|fmt|pyright|mypy|isort|flake8|pragma|coverage|'
        r'bandit|pyre)\s*:|SPDX\b|copyright\b|licen[cs]e\b|permission\b|'
        r'adapted\s+from\b|based\s+on\b|source\s*:|attribution\b)', re.IGNORECASE)
    for token in tokens:
        if token.type != tokenize.COMMENT:
            continue
        row, column = token.start
        if (directives.match(token.string) or (row == 1 and token.string.startswith('#!'))
                or (row <= 2 and re.search(r'coding[:=]', token.string))):
            continue
        content = lines[row - 1]
        ending = content[len(content.rstrip('\r\n')):]
        lines[row - 1] = content[:column].rstrip() + ending
    return ''.join(lines).encode(encoding)


def verifyRuntimeSources(training: Path, sourceHashes: dict) -> dict:
    """Compare runtime sources against an archive already verified by verifyTraining."""
    actual = {name: fileHash(ROOT / name) for name in sourceHashes if name.startswith(('Source/', 'Game/'))}
    changed = [name for name, digest in actual.items() if digest != sourceHashes[name]]
    if not changed:
        return actual
    with zipfile.ZipFile(training / 'Source.zip') as archive:
        for name in changed:
            if (not name.endswith('.py')
                    or (ROOT / name).read_bytes() != removeExplanatoryComments(archive.read(name))):
                raise ValueError(f'{name} differs from the source saved with the training run')
    return actual


def verifyIndependentGhost(suite: dict, suitePath: Path) -> dict:
    run = ROOT / suite['ghostRun']
    trainingPlan = json.loads((run / 'Plan.json').read_text(encoding='utf-8'))
    report = json.loads((run / 'Report.json').read_text(encoding='utf-8'))
    profile = json.loads((ROOT / suite['ghostTrainingProfile']).read_text(encoding='utf-8'))
    opponent = suite['trainingPacman']
    layouts = Counter((row['mazeIndex'], tuple(row['exitColumns'])) for row in suite['cases'])
    checkpoint = run / suite['ghostCheckpoint']
    checkpointHash = fileHash(checkpoint)
    if (suite['opponents'] != INDEPENDENT_OPPONENTS or len(layouts) != 7 or set(layouts.values()) != {4}
            or trainingPlan['profile'] != profile or profile['trainingPacman'] != opponent
            or fileHash(suitePath) != profile['reservedHoldout']['sha256']
            or fileHash(ROOT / opponent['checkpoint']) != opponent['sha256']
            or fileHash(ROOT / opponent['lineagePlan']) != opponent['lineagePlanSha256']
            or opponent['sha256'] == suite['fixedInputHashes']['p0']
            or report['status'] != 'completed_episode_budget' or report['episodesCompleted'] != profile['config']['episodes']
            or not (report['trainingPacmanUnchanged'] and report['senderUnchanged'] and report['parametersFinite'])
            or report['trainingDevelopmentResetSeedOverlap'] or report['trainingHoldoutResetSeedOverlap']
            or report['checkpointHashes'][checkpoint.name] != checkpointHash
            or checkpointHash == suite['fixedInputHashes']['g1']):
        raise ValueError('The independent ghost run does not match the locked protocol')
    metadata = torch.load(checkpoint, map_location='cpu', weights_only=True)['metadata']
    if (metadata['trainingConfig'] != profile['config'] or metadata['trainingConfig']['seed'] != suite['ghostTrainingSeed']
            or metadata['pacmanCheckpointHash'] != opponent['sha256']
            or metadata['demonstrationAssisted'] or metadata['communicationEnabled']):
        raise ValueError('The frozen independent ghost checkpoint has unexpected training provenance')
    return {'checkpoint': checkpoint.relative_to(ROOT).as_posix(), 'sha256': checkpointHash,
            'trainingPacman': opponent, 'ghostTrainingSeed': suite['ghostTrainingSeed']}


def evaluateSavedPair(training: Path, output: Path, wallSeconds: int, resumeFrom: Path | None = None,
                      suitePath: Path | None = None) -> dict:
    if not 1 <= wallSeconds <= 900:
        raise ValueError('Evaluation wall budget must be between 1 and 900 seconds')
    planPath = training / 'Plan.json'
    plan = json.loads(planPath.read_text(encoding='utf-8'))
    trials, _ = verifyTraining(training, plan)
    profile = plan['profile']
    runtimeHashes = verifyRuntimeSources(training, plan['sourceHashes'])
    cases = plan['cases']
    suiteHash = None
    opponents = OPPONENTS
    ghosts = ROOT / profile['g1']['checkpoint']
    transferGhost = None
    if suitePath is not None:
        suite = json.loads(suitePath.read_text(encoding='utf-8'))
        cases = suite['cases']
        suiteHash = fileHash(suitePath)
        if (suite['kind'] not in ('locked_seed_test', 'locked_transfer_test', 'locked_independent_ghost_test')
                or suite['fixedInputHashes'] != plan['inputHashes']
                or profile['trainingSeed'] not in suite['trainingSeeds']
                or len(cases) != 28 or {case['episodeId'] for case in cases} != set(range(28))):
            raise ValueError('Test suite does not match the locked inputs and training seeds')
        previousCases = plan['cases']
        if suite['kind'] == 'locked_transfer_test':
            transferGhost = suite['transferGhost']
            ghosts = ROOT / transferGhost['checkpoint']
            layouts = Counter((row['mazeIndex'], tuple(row['exitColumns'])) for row in cases)
            if (suite['opponents'] != TRANSFER_OPPONENTS or len(layouts) != 7 or set(layouts.values()) != {4}
                    or transferGhost['sha256'] == plan['inputHashes']['g1']
                    or fileHash(ghosts) != transferGhost['sha256']
                    or 'pursuit' in plan['armConfigs']['P1-Control']['opponents']
                    or 'pursuit' in plan['armConfigs']['P1']['opponents']):
                raise ValueError('Transfer test must use the declared new opponents and balanced layouts')
            opponents = TRANSFER_OPPONENTS
            previous = ROOT / 'Docs/Experiments/P1LockedTestSuite.json'
            previousCases = previousCases + json.loads(previous.read_text(encoding='utf-8'))['cases']
        if suite['kind'] == 'locked_independent_ghost_test':
            transferGhost = verifyIndependentGhost(suite, suitePath)
            ghosts = ROOT / transferGhost['checkpoint']
            opponents = INDEPENDENT_OPPONENTS
            for name in ('P1LockedTestSuite.json', 'P1TransferTestSuite.json'):
                previous = ROOT / 'Docs/Experiments' / name
                previousCases = previousCases + json.loads(previous.read_text(encoding='utf-8'))['cases']
        for key, low, high in (('environmentSeed', 1000000, 2000000), ('ghostSeed', 3000000, 4000000)):
            testSeeds = {row[key] for row in cases}
            if any(low <= seed < high for seed in testSeeds) or testSeeds & {row[key] for row in previousCases}:
                raise ValueError(f'Test suite overlaps the development or training {key} range')
    reuseDeterministicLayouts = suitePath is not None and opponents != INDEPENDENT_OPPONENTS
    identity = {
        'trainingPlanSha256': fileHash(planPath), 'inputs': plan['inputHashes'],
        'trainedPolicies': {arm: trial['checkpointSha256'] for arm, trial in trials.items()},
        'evaluationSource': {name: fileHash(ROOT / name) for name in
                             ('Pivot/RunP1Pair.py', 'Pivot/EvaluateP1Pair.py')},
        'horizonFrames': profile['episodeSteps'], 'cases': cases,
        'lockedSuiteSha256': suiteHash, 'reuseHandwrittenLayouts': reuseDeterministicLayouts,
    }
    if transferGhost is not None:
        identity.update({'opponents': opponents, 'transferGhost': transferGhost,
                         'reuseDeterministicLayouts': reuseDeterministicLayouts})
    if resumeFrom is not None:
        old = json.loads((resumeFrom / 'EvaluationPlan.json').read_text(encoding='utf-8'))
        if old['identity'] != identity:
            raise ValueError('The previous evaluation used a different model, source, or suite')

    output.mkdir(parents=True, exist_ok=False)
    for name in ('Plan.json', 'Source.zip', *(f'{arm}{suffix}' for arm in ARMS
                  for suffix in ('.pt', 'Training.json'))):
        shutil.copyfile(training / name, output / name)
    if suitePath is not None:
        shutil.copyfile(suitePath, output / 'LockedSuite.json')
    writeJson(output / 'EvaluationPlan.json', {
        'dateUtc': datetime.now(timezone.utc).isoformat(), 'trainingRun': training.as_posix(),
        'wallSeconds': wallSeconds, 'identity': identity,
        'runtimeSourceHashes': runtimeHashes,
        'resumedFrom': resumeFrom.as_posix() if resumeFrom is not None else None,
    })
    caseDirectory = output / 'EvaluationCases'
    if resumeFrom is not None:
        caseDirectory.mkdir()
        for path in (resumeFrom / 'EvaluationCases').glob('*.json'):
            shutil.copyfile(path, caseDirectory / path.name)

    started = time.monotonic()

    def checkBudget():
        if time.monotonic() - started >= wallSeconds:
            raise TimeoutError('Evaluation reached its wall-time limit at a frame boundary')

    policies = {'P0': ROOT / profile['p0']['checkpoint'],
                **{arm: output / f'{arm}.pt' for arm in ARMS}}
    writeJson(output / 'Status.json', {'status': 'running', 'evaluationOnly': True})
    try:
        result = evaluatePair(cases, policies, ghosts, profile['episodeSteps'], checkBudget,
                              caseDirectory=caseDirectory, reuseDeterministicLayouts=reuseDeterministicLayouts,
                              opponents=opponents)
        verifyTraining(output, plan)
        if transferGhost is not None and fileHash(ghosts) != transferGhost['sha256']:
            raise ValueError('Transfer ghost checkpoint changed during evaluation')
        writeJson(output / 'Evaluation.json', result)
        status = {'status': 'complete', 'purpose': profile['purpose'], 'inputsUnchanged': True,
                  'evaluationOnly': True, 'wallSeconds': time.monotonic() - started,
                  'completedCases': len(list(caseDirectory.glob('*.json')))}
    except (Exception, KeyboardInterrupt) as error:
        writeJson(output / 'Status.json', {'status': 'incomplete', 'evaluationOnly': True,
                  'reason': str(error), 'wallSeconds': time.monotonic() - started,
                  'completedCases': len(list(caseDirectory.glob('*.json')))})
        raise
    writeJson(output / 'Status.json', status)
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='Folder containing the original paired training run')
    parser.add_argument('--output', type=Path, required=True, help='New folder for evaluation results')
    parser.add_argument('--wall-seconds', type=int, required=True, help='Maximum number of seconds for evaluation')
    parser.add_argument('--resume-from', type=Path, help='Folder containing completed cases from a previous evaluation')
    parser.add_argument('--suite', type=Path, help='JSON file listing the fixed test cases and seeds')
    parser.add_argument('--run-approved', action='store_true')
    args = parser.parse_args()
    if not args.run_approved:
        parser.error('Review the separate evaluation budget before using --run-approved')
    result = evaluateSavedPair(args.run, args.output, args.wall_seconds, args.resume_from, args.suite)
    print(f"Finished {result['completedCases']} test cases in {result['wallSeconds']:.1f} seconds.")


if __name__ == '__main__':
    main()
