"""Evaluate the three frozen Pac-Man policies after calibration and explicit approval."""

import argparse
from pathlib import Path

from Pivot.ValidationG.Common import ROOT, digest, play, read, summarize, write
from Pivot.ValidationG.GhostTeam import ValidationGhostTeam


def checkApproval(run, approvalPath):
    if not approvalPath.is_file():
        raise PermissionError('Explicit approval of the frozen G teams is required before evaluating Pac-Man')
    approval = read(approvalPath)
    expected = {'planSha256': digest(run/'Plan.json'), 'frozenSha256': digest(run/'Frozen.json'),
                'calibrationSha256': digest(run/'Calibration/Decision.json')}
    if approval.get('approved') is not True or any(approval.get(k) != h for k, h in expected.items()):
        raise PermissionError('Approval does not match the recorded checkpoints and evaluation cases')
    frozen = read(run/'Frozen.json')
    decision = read(run/'Calibration/Decision.json')
    plan = read(run/'Plan.json')
    if (plan.get('humanApprovalRequired') is not True or frozen['planSha256'] != expected['planSha256']
            or decision['planSha256'] != expected['planSha256'] or decision['frozenSha256'] != expected['frozenSha256']
            or set(decision['qualified']) != set(frozen['teams'])
            or len(frozen['teams']) != len(plan['seeds']) or not all(decision['qualified'].values())):
        raise PermissionError('Both frozen G teams must qualify on calibration before evaluation')
    for source, sha256 in plan['sourceHashes'].items():
        if digest(ROOT/source) != sha256:
            raise ValueError(f'Locked source changed: {source}')
    for team in frozen['teams'].values():
        if digest(run/team['name']) != team['sha256']:
            raise ValueError('An approved G checkpoint changed')
    return plan, frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--approval', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    plan, frozen = checkApproval(run, args.approval)
    import torch
    from Source.Policies.PacmanTimePolicy import PacmanTimePolicy
    torch.set_num_threads(1)
    training = ROOT/'Pivot/Runs/P1CaptureQualified23001'
    p0 = read(training/'Plan.json')['profile']['p0']
    paths = {'P0': (ROOT/p0['checkpoint'], p0['sha256'])}
    for name, directory in (('P1', 'P1ExtraPractice23002'), ('P1-Control', 'P1ControlExtraPractice23002')):
        path = ROOT/'Pivot/Runs'/directory
        status = read(path/'Status.json')
        last = read(path/'SavedCheckpoints.json')[-1]
        if status['status'] != 'training_complete' or last['steps'] != 100000:
            raise ValueError('Expected the full matched-budget endpoint')
        paths[name] = path/last['checkpoint'], last['sha256']
    for path, sha256 in paths.values():
        if digest(path) != sha256:
            raise ValueError('A Pac-Man checkpoint changed')
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    write(output/'Plan.json', {'approvalSha256': digest(args.approval), 'g': frozen,
                              'pacmanSha256': {name: h for name, (_, h) in paths.items()},
                              'cases': plan['validation']})
    results = {}
    for seed, team in frozen['teams'].items():
        ghost = ValidationGhostTeam(read(run/team['name'])['parameters'])
        results[seed] = {}
        for name, (path, _) in paths.items():
            pacman, _ = PacmanTimePolicy.loadCheckpoint(path)
            rows = []
            for case in plan['validation']:
                rows.append(play(case, pacman, ghost))
                write(output/f'G{seed}-{name}.json', rows)
            results[seed][name] = summarize(rows)
    write(output/'Summary.json', results)


if __name__ == '__main__':
    main()
