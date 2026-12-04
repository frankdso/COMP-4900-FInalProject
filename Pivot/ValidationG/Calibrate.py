"""Score frozen validation G and the G1 benchmark against calibration Pac-Men."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

from Pivot.ValidationG.Common import ROOT, digest, play, read, summarize, write
from Pivot.ValidationG.GhostTeam import ValidationGhostTeam
from Pivot.ValidationG.PracticePacman import CALIBRATION, CalibrationPacman


G1 = ROOT/'Pivot/Runs/G1PursuitLearning/Candidate.pt'
G1_SHA256 = 'f1e989c0a6988d08d02faeff2c33c1e1a65ff7df59a0f6bc78eb172088587cef'


def evaluate(output, run, name, checkpoint, rows):
    if digest(checkpoint) != (G1_SHA256 if name == 'G1' else run['teams'][name]['sha256']):
        raise ValueError('Frozen calibration input changed')
    if name == 'G1':
        import torch
        from Source.Evaluation.PacmanTimeEvaluation import makeOpponent
        torch.set_num_threads(1)
    else:
        actor = read(checkpoint)
        if actor['version'] != ValidationGhostTeam.VERSION or actor['planSha256'] != run['planSha256']:
            raise ValueError('Independent G checkpoint provenance mismatch')

    started = time.monotonic()
    def limit():
        if time.monotonic()-started >= 200:
            raise TimeoutError('Calibration wall limit')

    records = []
    for case in rows:
        pacman = CalibrationPacman(case['pacmanStyle'], case['ghostSeed'])
        ghosts = (makeOpponent('frozenLearned', case['ghostSeed'], checkpoint=checkpoint) if name == 'G1'
                  else ValidationGhostTeam(actor['parameters']))
        records.append(play(case, pacman, ghosts, limit))
        write(output/f'{name}Cases.json', records)
    result = {'overall': summarize(records), 'byStyle': {style: summarize(
              [r for r in records if r['pacmanStyle'] == style]) for style in CALIBRATION},
              'wallSeconds': time.monotonic()-started}
    write(output/f'{name}Summary.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    plan, frozen = read(run/'Plan.json'), read(run/'Frozen.json')
    if digest(run/'Plan.json') != frozen['planSha256']:
        raise ValueError('Locked plan changed')
    for source, sha256 in plan['sourceHashes'].items():
        if digest(ROOT/source) != sha256:
            raise ValueError(f'Locked source changed: {source}')
    output = run/'Calibration'
    output.mkdir(exist_ok=False)
    models = {'G1': G1, **{name: run/item['name'] for name, item in frozen['teams'].items()}}
    with ProcessPoolExecutor(max_workers=3) as pool:
        work = {name: pool.submit(evaluate, output, frozen, name, checkpoint, plan['calibration'])
                for name, checkpoint in models.items()}
        stats = {name: future.result() for name, future in work.items()}
    target = max(plan['minimumCalibrationWins'], stats['G1']['overall']['wins'])
    write(output/'Decision.json', {'planSha256': frozen['planSha256'], 'frozenSha256': digest(run/'Frozen.json'),
                                   'benchmarkSha256': G1_SHA256, 'requiredWins': target,
                                   'stats': stats, 'qualified': {name: stats[name]['overall']['wins'] >= target
                                                                 for name in frozen['teams']},
                                   'humanApprovalRequired': True})


if __name__ == '__main__':
    main()
