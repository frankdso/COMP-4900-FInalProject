"""Evaluate the approved two-primary, one-secondary independent ghost panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

from Pivot.ValidationG.Common import ROOT, digest, play, read, summarize, write
from Pivot.ValidationG.GhostTeam import ValidationGhostTeam
from Pivot.ValidationG.Validate import checkApproval


PRIMARY = ('31003', '31004')
SECONDARY = '31002'
PACMEN = ('P0', 'P1', 'P1-Control')


def checkPanel(run, original, approvalPath):
    plan, frozen = checkApproval(run, approvalPath)
    approval = read(approvalPath)
    originalFrozen = read(original/'Frozen.json')
    reference = run/'References/31002Cases.json'
    expected = {'secondaryPlanSha256': digest(original/'Plan.json'),
                'secondaryFrozenSha256': digest(original/'Frozen.json'),
                'secondaryCalibrationSha256': digest(original/'Calibration/Decision.json'),
                'secondaryReferenceSha256': digest(reference),
                'primarySeeds': list(PRIMARY), 'secondarySeed': SECONDARY}
    if any(approval.get(key) != value for key, value in expected.items()):
        raise PermissionError('Approval does not match the primary and secondary G lineup')
    if set(frozen['teams']) != set(PRIMARY):
        raise ValueError('Frozen primary G seeds differ from the approved lineup')
    oldDecision = read(original/'Calibration/Decision.json')
    if (originalFrozen['planSha256'] != expected['secondaryPlanSha256']
            or oldDecision['planSha256'] != expected['secondaryPlanSha256']
            or oldDecision['frozenSha256'] != expected['secondaryFrozenSha256']
            or oldDecision['qualified'].get(SECONDARY) is not True):
        raise ValueError('Secondary G lacks matching calibration provenance')
    rows = read(reference)
    for row, case in zip(rows, plan['calibration'], strict=True):
        if any(row[key] != value for key, value in case.items()):
            raise ValueError('Secondary G calibration cases differ from the primary panel')
    if summarize(rows)['wins'] < plan['minimumCalibrationWins']:
        raise ValueError('Secondary G did not reach the required strength')
    models = {seed: (run/frozen['teams'][seed]['name'], frozen['teams'][seed]['sha256']) for seed in PRIMARY}
    item = originalFrozen['teams'][SECONDARY]
    models[SECONDARY] = (original/item['name'], item['sha256'])
    for checkpoint, sha256 in models.values():
        if digest(checkpoint) != sha256:
            raise ValueError('An approved G changed')
    return plan, models


def pacmanEndpoints(approval):
    paired = ROOT/'Pivot/Runs/P1CaptureQualified23001'
    base = read(paired/'Plan.json')['profile']['p0']
    policies = {'P0': (ROOT/base['checkpoint'], base['sha256'])}
    for name, folder in (('P1', 'P1ExtraPractice23002'), ('P1-Control', 'P1ControlExtraPractice23002')):
        run = ROOT/'Pivot/Runs'/folder
        status = read(run/'Status.json')
        endpoint = read(run/'SavedCheckpoints.json')[-1]
        initial = read(paired/f'{name}Training.json')
        if (status['status'] != 'training_complete' or initial['frames']+endpoint['steps'] != 200000
                or initial['updates']+endpoint['updates'] != 16568):
            raise ValueError('Expected the matched full-budget Pac-Man endpoints')
        policies[name] = (run/endpoint['checkpoint'], endpoint['sha256'])
    if approval.get('pacmanSha256') != {name: h for name, (_, h) in policies.items()}:
        raise PermissionError('The Pac-Man endpoints differ from the approved comparison')
    for path, sha256 in policies.values():
        if digest(path) != sha256:
            raise ValueError('An approved Pac-Man checkpoint changed')
    return policies


def evaluate(output, seed, name, ghostInfo, pacmanInfo, suite):
    import torch
    from Source.Policies.PacmanTimePolicy import PacmanTimePolicy
    torch.set_num_threads(1)
    ghostPath, ghostHash = ghostInfo
    pacmanPath, pacmanHash = pacmanInfo
    if digest(ghostPath) != ghostHash or digest(pacmanPath) != pacmanHash:
        raise ValueError('Evaluation inputs changed')
    ghost = read(ghostPath)
    if ghost['version'] != ValidationGhostTeam.VERSION or str(ghost['seed']) != seed:
        raise ValueError('Unexpected ghost checkpoint version or seed')
    team = ValidationGhostTeam(ghost['parameters'])
    pacman, _ = PacmanTimePolicy.loadCheckpoint(pacmanPath)
    rows = []
    started = time.monotonic()
    def limit():
        if time.monotonic()-started > 220:
            raise TimeoutError('Validation matchup reached its wall limit')
    for case in suite:
        rows.append(play(case, pacman, team, limit))
        write(output/f'G{seed}-{name}.json', rows)
    if digest(ghostPath) != ghostHash or digest(pacmanPath) != pacmanHash:
        raise ValueError('Evaluation inputs changed')
    return rows


def reportTeam(rows, suite):
    from Pivot.RunP1Pair import comparePolicyRows
    for games in rows.values():
        for row, case in zip(games, suite, strict=True):
            if any(row[k] != v for k, v in case.items()):
                raise ValueError('Validation games do not match the locked cases')
    canonical = {name: [{**row, 'objectiveSeconds': row['pacmanObjective'], 'elapsedSeconds': row['seconds']}
                        for row in games] for name, games in rows.items()}
    return {'stats': {name: summarize(games) for name, games in rows.items()},
            'p1VsControl': comparePolicyRows(canonical['P1-Control'], canonical['P1']),
            'p1VsP0': comparePolicyRows(canonical['P0'], canonical['P1']),
            'controlVsP0': comparePolicyRows(canonical['P0'], canonical['P1-Control']),
            'layouts': {name: [summarize([row for row in games
                                         if (row['mazeIndex'], tuple(row['exitColumns'])) == key])
                               | {'mazeIndex': key[0], 'exitColumns': key[1]}
                               for key in sorted({(r['mazeIndex'], tuple(r['exitColumns'])) for r in games})]
                        for name, games in rows.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--original', required=True, type=Path)
    parser.add_argument('--approval', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    plan, ghosts = checkPanel(args.run, args.original, args.approval)
    pacmen = pacmanEndpoints(read(args.approval))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    suite = plan['validation']
    write(output/'Plan.json', {'approvalSha256': digest(args.approval), 'sourceSha256': digest(Path(__file__)),
                              'primarySeeds': PRIMARY, 'secondarySeed': SECONDARY, 'cases': suite,
                              'ghosts': {s: {'path': p.as_posix(), 'sha256': h} for s, (p, h) in ghosts.items()},
                              'pacmen': {n: {'path': p.as_posix(), 'sha256': h} for n, (p, h) in pacmen.items()}})
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=5) as pool:
        work = {(seed, name): pool.submit(evaluate, output, seed, name, ghost, pacmen[name], suite)
                for seed, ghost in ghosts.items() for name in PACMEN}
        results = {}
        for seed in ghosts:
            rows = {name: work[seed, name].result() for name in PACMEN}
            results[seed] = reportTeam(rows, suite)
            print(f'G{seed}: '+', '.join(f'{name} {summary["escapes"]}/28 escapes'
                  for name, summary in results[seed]['stats'].items()), flush=True)
    write(output/'Summary.json', {'teams': results, 'wallSeconds': time.monotonic()-started})


if __name__ == '__main__':
    main()
