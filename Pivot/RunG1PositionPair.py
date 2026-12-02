"""Run the bounded original-versus-position-shaped G1 comparison."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

import torch

from Pivot.AuditG1PositionSignal import positionScore
from Pivot.RunG1Pilot import (ROOT, PilotLimit, evaluateCase, pairedComparison, restoreEpisodeBoundary,
                              summarize, writeJson)
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy
from Source.Training.CommunicationPPOTrainer import CommunicationPPOConfig, CommunicationPPOTrainer


PARENT = ROOT / 'Pivot/Runs/G1LongerTrainingSeed18002'
PROVENANCE = ROOT / 'Docs/Experiments/G1Strengthening18002Through400.json'
FRAMES = 20000
ARMS = ('Original', 'Position')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weightedPotential(obs, config):
    return 0.5 * positionScore(obs, config)['teamScore']


def prepare(output):
    provenance = read(PROVENANCE)
    for filename, key in (('Plan.json', 'parentPlanSha256'), ('Final.pt', 'parentFinalSha256'),
                          ('Recovery.Training.pt', 'parentTrainingStateSha256')):
        if digest(PARENT / filename) != provenance[key]:
            raise ValueError(f'Parent provenance mismatch for {filename}')
    profile = read(PARENT / 'Plan.json')['profile']
    if digest(ROOT / profile['p0Checkpoint']) != profile['p0Sha256']:
        raise ValueError('P0 checksum mismatch')
    config = profile['config']
    if (config['seed'], config['episodes'], config['batchEpisodes'], config['capturePenaltySeconds'],
        config['communication'], config['demonstrationEpisodes'], config['demonstrationUpdates']) != (
            18002, 300, 4, 2, False, 0, 0):
        raise ValueError('Parent settings mismatch')
    with ZipFile(PARENT / 'Source.zip') as old:
        for name in old.namelist():
            if not name.startswith('Source/') or name.endswith('/PacmanTimeTrainer.py'):
                continue
            before, after = [ast.parse(data) for data in (old.read(name), (ROOT / name).read_bytes())]
            if name.endswith('/CommunicationPPOTrainer.py'):
                for tree in (before, after):
                    cls = next(node for node in tree.body if getattr(node, 'name', '') == 'CommunicationPPOTrainer')
                    cls.body = [node for node in cls.body if getattr(node, 'name', '') != 'train']
            if ast.dump(before) != ast.dump(after):
                raise ValueError(f'Parent source compatibility check failed for {name}')
    cases = read(PARENT / 'DevelopmentCases.json')
    if cases != [{k: row[k] for k in cases[0]} for row in read(PARENT / 'Evaluations.json')['Episode300']['episodes']]:
        raise ValueError('Parent development cases differ')
    reserved = {row['environmentSeed'] for row in cases}
    for path in (ROOT / 'Docs/Experiments').glob('*Suite.json'):
        reserved.update(row['environmentSeed'] for row in read(path).get('cases', []) if 'environmentSeed' in row)
    reserved.update(row['environmentSeed'] for row in read(PARENT / 'TrainingHistory.json'))
    rng = random.Random(31718002)
    seeds = []
    while len(seeds) < 2000:
        seed = rng.randrange(2**31)
        if seed not in reserved:
            seeds.append(seed)
            reserved.add(seed)
    output.mkdir(parents=True, exist_ok=False)
    files = sorted(p for folder in ('Source', 'Game', 'Pivot') for p in (ROOT / folder).glob('**/*.py')
                   if 'Runs' not in p.relative_to(ROOT).parts)
    files += sorted((ROOT / 'Game').glob('maze*.txt'))
    with ZipFile(output / 'Source.zip', 'w', ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT))
    revision = subprocess.check_output(['git', '-c', f'safe.directory={ROOT.as_posix()}', 'rev-parse', 'HEAD'],
                                       cwd=ROOT, text=True).strip()
    writeJson(output / 'Plan.json', {
        'dateUtc': datetime.now(timezone.utc).isoformat(), 'owner': 'Francis D Souza', 'revision': revision,
        'sourceArchiveSha256': digest(output / 'Source.zip'), 'parentPlan': digest(PARENT / 'Plan.json'),
        'parentFinal': digest(PARENT / 'Final.pt'), 'parentRecovery': digest(PARENT / 'Recovery.Training.pt'),
        'p0Sha256': profile['p0Sha256'], 'p0Checkpoint': profile['p0Checkpoint'], 'config': config,
        'trainingFramesPerArm': FRAMES, 'trainSeconds': 600, 'evaluationSeconds': 300,
        'trainingSeeds': seeds, 'scheduleSeed': 31718002, 'developmentCases': cases,
        'positionCoefficientSeconds': 0.5, 'target': 'escapes <= 14 and eliminations <= 1 of 28',
        'comparison': 'Fixed endpoint. Feasibility only if wall-limited or either updates or optimized frames differ by >5% of original.',
        'python': sys.version, 'torch': str(torch.__version__)})


def train(output, arm, smoke):
    plan = read(output / 'Plan.json')
    config = CommunicationPPOConfig(**{**plan['config'], 'episodes': 300 + len(plan['trainingSeeds'])})
    trainer = CommunicationPPOTrainer(config, ROOT / plan['p0Checkpoint'])
    parent = read(PARENT / 'Report.json')
    batch = restoreEpisodeBoundary(trainer, PARENT, parent, continueCompleted=True)
    if trainer.pacmanHash != plan['p0Sha256'] or trainer.pacmanVersion != PacmanTimePolicy.VERSION or batch:
        raise ValueError('Unexpected training start')
    start = time.monotonic()
    sender = {k: v.clone() for k, v in trainer.team.sender.state_dict().items()}
    frozen = {k: v.clone() for k, v in trainer.pacman.network.state_dict().items()}
    base = parent['metrics']
    path = output / ('Smoke' if smoke else arm)
    path.mkdir()
    seeds = {300 + i: seed for i, seed in enumerate(plan['trainingSeeds'])}
    reserved = {(case['mazeIndex'], case['environmentSeed']) for case in plan['developmentCases']}

    def stopCheck():
        if time.monotonic() - start > (85 if smoke else 585):
            raise PilotLimit('wall')
        partial = trainer.partialEpisode
        if partial is not None and trainer.metrics['simulationFrames'] - base['simulationFrames'] + len(partial['rows']) >= FRAMES:
            raise PilotLimit('frames')

    def progress(current, stage):
        completed = len(current.history)
        if smoke and (completed >= 303 or current.history[-1]['respawnBonusesSeconds']):
            raise PilotLimit('smoke')
        if completed % config.batchEpisodes == 0:
            current.saveCheckpoint(path / f'Batch{completed}.pt')
            writeJson(path / 'Progress.json', {'episode': completed, 'metrics': current.metrics})

    try:
        trainer.train(progress, progressEvery=1, resumeBatch=batch, stopCheck=stopCheck, episodeSeeds=seeds,
                      reservedScenarios=reserved, potentialSeconds=weightedPotential if arm == 'Position' else None)
    except PilotLimit as limit:
        reason = str(limit)
    else:
        raise RuntimeError('Training unexpectedly exhausted the reset schedule')
    history = trainer.history[300:]
    for i, row in enumerate(history):
        original = (0 if row['outcome'] == 'lives_exhausted' else row['elapsedSeconds']) - 2 * row['captures']
        if not math.isclose(row['teamScoreSeconds'], original, abs_tol=1e-7) or row['environmentSeed'] != seeds[300+i]:
            raise ValueError('Task score or reset schedule mismatch')
    if any(not torch.equal(v, trainer.pacman.network.state_dict()[k]) for k, v in frozen.items()) or any(
            not torch.equal(v, trainer.team.sender.state_dict()[k]) for k, v in sender.items()):
        raise ValueError('Frozen parameters changed')
    if digest(ROOT / plan['p0Checkpoint']) != plan['p0Sha256'] or any(not torch.isfinite(p).all().item()
            for net in (trainer.team.actor, trainer.team.critic) for p in net.parameters()):
        raise ValueError('Integrity failure')
    updates = trainer.updateHistory[base['gradientUpdates']:]
    if any(not math.isfinite(value) for row in updates for value in row.values()):
        raise ValueError('Nonfinite PPO diagnostics')
    partial = trainer.partialEpisode
    partialRows = partial['rows'] if partial else []
    metrics = {k: v - base[k] for k, v in trainer.metrics.items()}
    frames = metrics['simulationFrames'] + len(partialRows)
    if not smoke and reason == 'frames' and frames != FRAMES:
        raise ValueError('Interaction budget mismatch')
    if smoke and (reason != 'smoke' or not any(row['respawnBonusesSeconds'] for row in history)):
        raise ValueError('Preflight did not exercise a nonfinal respawn')
    trainer.team.saveCheckpoint(path / 'Endpoint.pt', {
        'trainingConfig': vars(config), 'parentCheckpointSha256': plan['parentFinal'],
        'pacmanCheckpointHash': plan['p0Sha256'], 'arm': arm, 'positionCoefficientSeconds': 0.5 if arm == 'Position' else 0,
        'communicationEnabled': False, 'demonstrationAssisted': False, 'returnScaleSeconds': 10, 'discount': 1.0})
    writeJson(path / 'History.json', history)
    writeJson(path / 'Updates.json', updates)
    writeJson(path / 'Training.json', {'stop': reason, 'frames': frames, 'partialFrames': len(partialRows),
        'partialResetSeed': partial['environmentSeed'] if partial else None, 'pendingFrames': len(trainer.pendingBatch),
        'optimizedFrames': sum(u['samples'] for u in updates) / config.epochs, 'completeBatches': len(history)//4,
        'metricsCompletedEpisodes': metrics, 'trainingSeconds': time.monotonic()-start,
        'partialChoiceFrames': sum(bool((r['masks'].sum(axis=1) > 1).any()) for r in partialRows),
        'checkpointSha256': digest(path / 'Endpoint.pt')})


def evaluate(output, arm):
    plan = read(output / 'Plan.json')
    path = output / arm
    endpoint = path / 'Endpoint.pt'
    if digest(endpoint) != read(path / 'Training.json')['checkpointSha256'] or digest(ROOT / plan['p0Checkpoint']) != plan['p0Sha256']:
        raise ValueError('Evaluation checkpoint mismatch')
    pacman, _ = PacmanTimePolicy.loadCheckpoint(ROOT / plan['p0Checkpoint'])
    start = time.monotonic()

    def check():
        if time.monotonic()-start > 285:
            raise PilotLimit('Evaluation time budget')

    rows = []
    for case in plan['developmentCases']:
        rows.append(evaluateCase(case, pacman, 'frozenLearned', endpoint, 3600, 2, check))
        writeJson(path / 'EvaluationCases.json', rows)
    writeJson(path / 'Evaluation.json', summarize(rows))


def launch(output, mode, arm):
    subprocess.run([sys.executable, '-m', 'Pivot.RunG1PositionPair', '--output', str(output),
                    '--worker', mode, '--arm', arm], cwd=ROOT, check=True,
                   timeout={'smoke': 100, 'train': 600, 'evaluate': 300}[mode])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--worker', choices=('smoke', 'train', 'evaluate'))
    parser.add_argument('--arm', choices=ARMS)
    args = parser.parse_args()
    output = args.output.resolve()
    torch.set_num_threads(1)
    if args.worker == 'evaluate':
        evaluate(output, args.arm)
    elif args.worker:
        train(output, args.arm, args.worker == 'smoke')
    else:
        prepare(output)
        launch(output, 'smoke', 'Position')
        for phase in ('train', 'evaluate'):
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(lambda arm: launch(output, phase, arm), ARMS))
        rows = [read(output / arm / 'EvaluationCases.json') for arm in ARMS]
        writeJson(output / 'Paired.json', pairedComparison(*rows))


if __name__ == '__main__':
    main()
