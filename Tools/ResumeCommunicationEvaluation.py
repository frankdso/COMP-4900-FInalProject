"""Resume the frozen evaluation only, after all prescribed training is saved."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import zipfile
from Source.Evaluation.ReplicationAnalysis import comparePolicies
from Tools.TrainCommunicatingGhosts import evaluateVariant
from Tools.RunGhostReplication import writeJson


def readCompleted(path, name, suite, maxSteps):
    if not path.exists():
        return None
    result = json.loads(path.read_text(encoding='utf-8'))
    expected = {case['episodeId']: case for case in suite}
    rows = result.get('episodes', [])
    if result.get('name') != name or len(rows) != len(suite) or len({row['episodeId'] for row in rows}) != len(suite):
        raise RuntimeError(f'Invalid completed evaluation: {path}')
    for row in rows:
        if row['episodeId'] not in expected or any(row[key] != value for key, value in expected[row['episodeId']].items()):
            raise RuntimeError(f'Unmatched saved case: {path}')
        if row['config']['maxEpisodeSteps'] != maxSteps or row['config']['ghostCapturePenaltySeconds'] != 2:
            raise RuntimeError(f'Unmatched saved rules: {path}')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', type=Path, default=Path('Artifacts/CommunicatingGhosts'))
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Workers must be positive')
    plan = json.loads((args.experiment / 'Plan.json').read_text(encoding='utf-8'))
    if not plan['opponentAccepted']:
        raise RuntimeError('Unqualified opponent')
    for path, digest in plan['sourceHashes'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'Frozen source changed: {path}')
    if hashlib.sha256(Path(plan['pacmanCheckpoint']).read_bytes()).hexdigest() != plan['pacmanHash']:
        raise RuntimeError('Frozen opponent changed')
    checkpoints = {}
    for config in plan['configs']:
        key = (config['seed'], config['communication'])
        directory = args.experiment / f'Seed{key[0]}' / ('Communication' if key[1] else 'NoCommunication')
        training = json.loads((directory / 'Training.json').read_text(encoding='utf-8'))
        if training['config'] != config or len(training['episodes']) != config['episodes'] or training['pacmanHash'] != plan['pacmanHash']:
            raise RuntimeError(f'Training incomplete or mismatched: {directory}')
        if {row['seed'] for row in training['episodes'] + training['demonstrations']}.intersection(case['environmentSeed'] for case in plan['suite']):
            raise RuntimeError('Training and evaluation seeds overlap')
        checkpoints[key] = directory / 'FinalGhosts.pt'
    seeds = sorted({key[0] for key in checkpoints})
    hashes = {path.as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in checkpoints.values()}
    runnerPath = Path(__file__)
    execution = {'workers': args.workers, 'trainingUnchanged': True, 'suiteUnchanged': True,
                 'checkpointHashes': hashes, 'runnerHash': hashlib.sha256(runnerPath.read_bytes()).hexdigest(),
                 'reason': 'Evaluate already saved prescribed final checkpoints with a larger worker pool', 'reused': []}
    with zipfile.ZipFile(args.experiment / 'EvaluationSource.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in plan['sourceHashes']:
            archive.write(path, path)
        archive.write(runnerPath, 'Tools/ResumeCommunicationEvaluation.py')
    maxSteps = plan['configs'][0]['maxEpisodeSteps']
    specs = {}
    for seed in seeds:
        for name in ('normal', 'muted', 'shuffled', 'noCommunication'):
            specs[(seed, name)] = (checkpoints[(seed, name != 'noCommunication')],
                                  args.experiment / f'Seed{seed}' / f'Evaluation{name.title()}.json')
    for name in ('teacher', 'legacy'):
        specs[(0, name)] = (None, args.experiment / f'Evaluation{name.title()}.json')
    results = {}
    for key, (_, path) in specs.items():
        result = readCompleted(path, key[1], plan['suite'], maxSteps)
        if result is not None:
            results[key] = result
            execution['reused'].append(path.as_posix())
    writeJson(args.experiment / 'EvaluationExecution.json', execution)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs = {pool.submit(evaluateVariant, key[1], str(checkpoint) if checkpoint else None,
                plan['pacmanCheckpoint'], plan['suite'], maxSteps, str(path)): key
                for key, (checkpoint, path) in specs.items() if key not in results}
        for job in as_completed(jobs):
            key = jobs[job]
            results[key] = job.result()
            print(f'Frozen evaluation {key}: {len(results)}/{len(specs)} complete', flush=True)
    for path, digest in {**plan['sourceHashes'], **hashes, plan['pacmanCheckpoint']: plan['pacmanHash']}.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'Frozen input changed: {path}')
    comparisons = {str(seed): {name: comparePolicies(results[(seed, name)]['episodes'], results[(seed, 'normal')]['episodes'])
                  for name in ('muted', 'shuffled', 'noCommunication')} for seed in seeds}
    writeJson(args.experiment / 'Report.json', {'pacmanHash': plan['pacmanHash'], 'sourceHashes': plan['sourceHashes'],
        'evaluationExecution': execution,
        'results': {f'{key[0]}-{key[1]}': results[key] for key in sorted(results)}, 'comparisons': comparisons,
        'limitations': ['Two mazes', 'Two training seeds', 'Semantic messages and planner demonstrations provided',
                       'Full-state actors; no private perception', 'Nearby exit coverage is not proof of blocking']})
    references = Path('Artifacts/NeuralReferences/Report.json')
    if references.exists():
        reference = json.loads(references.read_text(encoding='utf-8'))
        if reference['pacmanHash'] != plan['pacmanHash']:
            raise RuntimeError('Additional references used a different opponent')
        writeJson(args.experiment / 'ReferenceComparisons.json', {str(seed): {name:
            comparePolicies(reference['results'][name]['episodes'], results[(seed, 'normal')]['episodes'])
            for name in ('random', 'pursuit')} for seed in seeds})
    print(comparisons, flush=True)


if __name__ == '__main__':
    main()
