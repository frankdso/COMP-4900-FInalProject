import argparse
from dataclasses import replace
from pathlib import Path
import time

import torch

from Pivot.AuditG1JunctionTurns import balancedCases
from Pivot.ReportP1Pair import verifyTraining
from Pivot.RunG1Pilot import ROOT, writeJson
from Pivot.RunG1PositionPair import digest, read
from Pivot.RunP1Pair import comparePolicyRows, validateGhostOpponent
from Source.Evaluation.PacmanTimeEvaluation import FROZEN_OPPONENT, runTimeEpisode, summarizeTimeEpisodes
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy
from Source.Training.PacmanTimeTrainer import PacmanFrameSchedule, PacmanTimeConfig, PacmanTimeTrainer


ORIGINAL = ROOT/'Pivot/Runs/P1CaptureQualified23001'
EXTENDED_P1 = ROOT/'Pivot/Runs/P1ExtraPractice23002'
SEED = 23002
MILESTONES = (25000, 50000, 75000, 100000)


def configure(output, arm='p1'):
    archived = read(ORIGINAL/'Plan.json')
    trials, _ = verifyTraining(ORIGINAL, archived)
    profile = archived['profile']
    past = read(ROOT/'Pivot/Runs/G1PursuitLearning/Plan.json')
    used = {row['environmentSeed'] for name in ('training', 'development', 'qualification') for row in past[name]}
    used.update(row['environmentSeed'] for row in archived['cases'])
    fresh = balancedCases(644000000, used)
    configName = 'P1' if arm == 'p1' else 'P1-Control'
    plan = {
        'seed': SEED,
        'milestones': MILESTONES,
        'trainWallSeconds': 1000,
        'arm': arm,
        'config': {**archived['armConfigs'][configName], 'seed': SEED},
        'schedule': profile['schedule'],
        'episodeSteps': profile['episodeSteps'],
        'p0': profile['p0'],
        'g1': profile['g1'],
        'development': archived['cases'],
        'qualification': fresh,
        'p1': {
            'checkpoint': (ORIGINAL / 'P1.pt').relative_to(ROOT).as_posix(),
            'sha256': trials['P1']['checkpointSha256'],
        },
        'control': {
            'checkpoint': (ORIGINAL / 'P1-Control.pt').relative_to(ROOT).as_posix(),
            'sha256': trials['P1-Control']['checkpointSha256'],
        },
        'selection': (
            'Highest development mean objective, then most escapes, then earliest step. '
            'Select only from extended checkpoints.'
        ),
        'sourceHashes': {
            name: digest(ROOT / name)
            for name in (
                'Pivot/RunP1ExtraPractice.py',
                'Source/Training/PacmanTimeTrainer.py',
                'Source/Evaluation/PacmanTimeEvaluation.py',
            )
        },
    }
    if arm == 'control':
        extended = read(EXTENDED_P1/'Plan.json')
        changed = {key for key in plan['config'] if plan['config'][key] != extended['config'][key]}
        if changed != {'opponents', 'frozenGhostCheckpoint'} or plan['schedule'] != extended['schedule']:
            raise ValueError('The extensions differ in settings beyond the opponent')
        for name in ('Source/Training/PacmanTimeTrainer.py', 'Source/Evaluation/PacmanTimeEvaluation.py'):
            if plan['sourceHashes'][name] != extended['sourceHashes'][name]:
                raise ValueError(f'{name} differs from extended P1')
        used.update(row['environmentSeed'] for row in fresh)
        plan['matched'] = balancedCases(645000000, used)
    output.mkdir(parents=True, exist_ok=False)
    writeJson(output/'Plan.json', plan)
    return plan


def inputs(plan):
    paths = {key: ROOT/plan[key]['checkpoint'] for key in ('p0', 'p1', 'control', 'g1')}
    for key, path in paths.items():
        if digest(path) != plan[key]['sha256']:
            raise ValueError(f'{key} checkpoint hash changed')
    return paths


def train(output, plan):
    paths = inputs(plan)
    metadata = torch.load(paths['g1'], map_location='cpu', weights_only=True)['metadata']
    validateGhostOpponent(plan, metadata, plan['p0']['sha256'])
    arm = plan.get('arm', 'p1')
    config = replace(
        PacmanTimeConfig(**plan['config']),
        frozenGhostCheckpoint=paths['g1'].as_posix() if arm == 'p1' else None,
    )
    schedule = PacmanFrameSchedule(**plan['schedule'])
    schedule.validate(config)
    trainer = PacmanTimeTrainer(config)
    trainer.initializeFromPolicyCheckpoint(paths[arm])
    states = output/'Saved'
    states.mkdir()
    progress = []
    started = time.monotonic()

    def limit():
        if time.monotonic()-started >= plan['trainWallSeconds']:
            raise TimeoutError('Training reached the extra practice wall limit')

    reason = 'frame_limit'
    try:
        while trainer.steps < schedule.frames:
            limit()
            row = trainer.runEpisode(trainer.completedEpisodes, frameSchedule=schedule, checkBudget=limit)
            if not row['budgetCutoff']:
                trainer.completedEpisodes += 1
            writeJson(output/'History.json', trainer.history)
            if len(progress) < len(MILESTONES) and trainer.steps >= MILESTONES[len(progress)]:
                label = MILESTONES[len(progress)]
                model = states/f'Frame{label}.pt'
                state = states/f'Frame{label}.Training.pt'
                trainer.saveCheckpoint(model)
                trainer.saveTrainingState(state)
                progress.append({
                    'label': label,
                    'checkpoint': model.relative_to(output).as_posix(),
                    'sha256': digest(model),
                    'trainingState': state.relative_to(output).as_posix(),
                    'trainingStateSha256': digest(state),
                    'steps': trainer.steps,
                    'updates': trainer.updates,
                    'decisions': trainer.decisions,
                    'completedEpisodes': trainer.completedEpisodes,
                })
                writeJson(output / 'SavedCheckpoints.json', progress)
            writeJson(output / 'Status.json', {
                'status': 'training',
                'frames': trainer.steps,
                'updates': trainer.updates,
                'wallSeconds': time.monotonic() - started,
                'savedCheckpoints': len(progress),
            })
    except TimeoutError:
        reason = 'wall_limit'
    nextUpdate = list(range(schedule.firstUpdateFrame, trainer.steps + 1, schedule.updateEveryFrames))
    if reason == 'frame_limit' and (
        trainer.steps != schedule.frames
        or trainer.scheduledUpdateFrames != nextUpdate
        or trainer.updates != len(nextUpdate)
        or len(progress) != len(MILESTONES)
    ):
        raise RuntimeError('Frame or update schedule mismatch')
    inputs(plan)
    writeJson(output / 'Status.json', {
        'status': 'training_complete' if reason == 'frame_limit' else 'bounded_stop',
        'reason': reason,
        'frames': trainer.steps,
        'updates': trainer.updates,
        'wallSeconds': time.monotonic() - started,
        'savedCheckpoints': len(progress),
    })


def evaluate(output, plan, group, label, model, expectedHash, *, opponent=FROZEN_OPPONENT):
    paths = inputs(plan)
    if digest(model) != expectedHash:
        raise ValueError('Evaluation checkpoint changed')
    torch.set_num_threads(1)
    pacman, _ = PacmanTimePolicy.loadCheckpoint(model)
    path = output/group/label
    path.mkdir(parents=True, exist_ok=False)
    rows = []
    started = time.monotonic()

    def limit(env, observations):
        if time.monotonic()-started > 180:
            raise TimeoutError('Evaluation reached the wall limit')

    for case in plan[group]:
        row = runTimeEpisode(
            case,
            pacman,
            opponent,
            maxSteps=plan['episodeSteps'],
            renderer=limit,
            opponentCheckpoint=paths['g1'] if opponent == FROZEN_OPPONENT else None,
        )
        if [int(x/16) for x, _ in row['exits']] != case['exitColumns']:
            raise ValueError('Evaluation layout mismatch')
        rows.append(row)
        writeJson(path/'Cases.json', rows)
    if digest(model) != expectedHash:
        raise ValueError('Evaluation checkpoint changed')
    inputs(plan)
    writeJson(path/'Summary.json', {**summarizeTimeEpisodes(rows), 'checkpointSha256': expectedHash,
                                   'wallSeconds': time.monotonic()-started})


def matchedEndpoints(output, plan):
    models = {'p0': (ROOT/plan['p0']['checkpoint'], plan['p0']['sha256'])}
    expected = plan['schedule']
    histories = []
    for name, run in (('p1', EXTENDED_P1), ('control', output)):
        status = read(run/'Status.json')
        last = read(run/'SavedCheckpoints.json')[-1]
        if (status['status'] != 'training_complete' or last['steps'] != expected['frames']
                or last['updates'] != len(range(expected['firstUpdateFrame'], expected['frames']+1,
                                               expected['updateEveryFrames']))):
            raise ValueError('Matched evaluation requires both full-budget endpoints')
        models[name] = (run/last['checkpoint'], last['sha256'])
        histories.append(read(run/'History.json'))
    for a, b in zip(*histories):
        if any(a[k] != b[k] for k in ('mazeIndex', 'environmentSeed', 'ghostSeed')):
            raise ValueError('The extensions used different reset sequences')
    return models


def compareMatched(output, plan):
    models = matchedEndpoints(output, plan)
    results = {}
    for opponent in (FROZEN_OPPONENT, 'coordinated'):
        rows = {}
        for label, (_, expectedHash) in models.items():
            path = output/'matched'/f'{opponent}-{label}'
            games = read(path/'Cases.json')
            if read(path/'Summary.json')['checkpointSha256'] != expectedHash:
                raise ValueError('Matched evaluation scored a different checkpoint')
            for row, case in zip(games, plan['matched'], strict=True):
                if row['opponent'] != opponent or any(row[k] != case[k] for k in
                        ('episodeId', 'environmentSeed', 'ghostSeed', 'mazeIndex')):
                    raise ValueError('Matched evaluation case differs from the plan')
            rows[label] = games
        results[opponent] = {
            'stats': {label: summarizeTimeEpisodes(games) for label, games in rows.items()},
            'p1VsControl': comparePolicyRows(rows['control'], rows['p1']),
            'p1VsP0': comparePolicyRows(rows['p0'], rows['p1']),
            'controlVsP0': comparePolicyRows(rows['p0'], rows['control']),
        }
    writeJson(output/'MatchedSummary.json', results)


def select(output):
    candidates = []
    for record in read(output/'SavedCheckpoints.json'):
        stats = read(output/'development'/str(record['label'])/'Summary.json')
        if stats['checkpointSha256'] != record['sha256']:
            raise ValueError('Development result does not match the recorded checkpoint')
        candidates.append((stats['meanObjectiveSeconds'], stats['escapes'], -record['steps'], record))
    chosen = max(candidates, key=lambda item: item[:3])[-1]
    writeJson(output/'Selection.json', chosen)


def compare(output, plan):
    chosen = read(output/'Selection.json')
    rows = {label: read(output/'qualification'/label/'Cases.json') for label in ('p0', 'p1', 'control', 'extended')}
    for games in rows.values():
        for row, case in zip(games, plan['qualification'], strict=True):
            if any(row[key] != case[key] for key in ('episodeId', 'environmentSeed', 'ghostSeed', 'mazeIndex')):
                raise ValueError('Qualification cases do not match')
    writeJson(output/'Summary.json', {'selection': chosen, 'stats': {k: summarizeTimeEpisodes(v) for k, v in rows.items()},
                                     'paired': {label: comparePolicyRows(other, rows['extended']) for label, other in
                                                rows.items() if label != 'extended'}})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--stage', choices=('develop', 'holdout', 'select', 'compare', 'matched', 'compare-matched'))
    parser.add_argument('--label')
    parser.add_argument('--control', action='store_true')
    parser.add_argument('--opponent', choices=(FROZEN_OPPONENT, 'coordinated'), default=FROZEN_OPPONENT)
    args = parser.parse_args()
    output = args.output.resolve()
    if not args.stage:
        train(output, configure(output, 'control' if args.control else 'p1'))
        return
    plan = read(output/'Plan.json')
    if args.stage == 'develop':
        record = next(r for r in read(output/'SavedCheckpoints.json') if str(r['label']) == args.label)
        evaluate(output, plan, 'development', args.label, output/record['checkpoint'], record['sha256'])
    elif args.stage == 'select':
        select(output)
    elif args.stage == 'holdout':
        if args.label == 'extended':
            record = read(output/'Selection.json')
            evaluate(output, plan, 'qualification', args.label, output/record['checkpoint'], record['sha256'])
        elif args.label in ('p0', 'p1', 'control'):
            record = plan[args.label]
            evaluate(output, plan, 'qualification', args.label, ROOT/record['checkpoint'], record['sha256'])
        else:
            parser.error('holdout requires p0, p1, control or extended for --label')
    elif args.stage == 'matched':
        model, expectedHash = matchedEndpoints(output, plan)[args.label]
        evaluate(output, plan, 'matched', f'{args.opponent}-{args.label}', model, expectedHash, opponent=args.opponent)
    elif args.stage == 'compare-matched':
        compareMatched(output, plan)
    else:
        compare(output, plan)


if __name__ == '__main__':
    main()
