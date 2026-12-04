

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import torch

from Pivot.AuditG1JunctionTurns import balancedCases
from Pivot.ComparePressureGhosts import VARIANTS, summarize
from Pivot.PressureGhostTeam import PressureGhostTeam
from Pivot.RescoreG1Streaks import checkHash, read
from Pivot.RunG1Pilot import ROOT, writeJson
from Pivot.TrainTacticalGhosts import episode
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy


RELEASES = {'standard': (0, 1), 'bothImmediate': (0, 0), 'clydeAtTwo': (0, 2), 'bothDelayed': (1, 2)}
SUITE_SEED = 614000000


def layoutKey(case):
    return case['mazeIndex'], tuple(case['exitColumns'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    parent = ROOT/'Pivot/Runs/G1CorridorComparison'
    plan = read(parent/'Plan.json')
    baseline = read(parent/'EvalStandOff/Summary.json')
    genes = VARIANTS['StandOff']
    if (list(genes) != baseline['genes'] or not plan['momentum'] or not plan['corridor']
            or plan.get('safetyFirst') or plan.get('allOut')):
        raise ValueError('Original run did not use the expected corridor stand-off settings')
    checkpoint = ROOT/plan['p0Checkpoint']
    checkHash(checkpoint, plan['p0Sha256'])
    reserved = {case['environmentSeed'] for case in plan['development'] + plan['training']}
    cases = balancedCases(SUITE_SEED, reserved)
    representative = {}
    for case in cases:
        representative.setdefault(layoutKey(case), case)
    layouts = sorted(representative)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    writeJson(output/'Plan.json', {'suiteSeed': SUITE_SEED, 'p0Sha256': plan['p0Sha256'],
                                  'genes': genes, 'momentum': True, 'corridor': True,
                                  'releaseSeconds': RELEASES, 'standardCases': cases,
                                  'releaseStressCases': list(representative.values()),
                                  'maxEpisodeSteps': 3600})
    torch.set_num_threads(1)
    started = time.monotonic()

    def evaluate(regime):
        pacman, _ = PacmanTimePolicy.loadCheckpoint(checkpoint)
        path = output/regime
        path.mkdir()
        rows = []
        def check():
            if time.monotonic() - started > 150:
                raise TimeoutError('Replay wall limit reached')
        for case in cases if regime == 'standard' else representative.values():
            team = PressureGhostTeam(genes, momentum=True, corridor=True)
            rows.append(episode(case, pacman, team, check=check, ghostReleaseSeconds=RELEASES[regime]))
            writeJson(path/'Cases.json', rows)
        return regime, {'overall': summarize(rows), 'layouts': [
            {'mazeIndex': maze, 'exitColumns': exits,
             **summarize([row for row in rows if layoutKey(row) == (maze, exits)])}
            for maze, exits in layouts]}

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = dict(pool.map(evaluate, RELEASES))
    checkHash(checkpoint, plan['p0Sha256'])
    writeJson(output/'Summary.json', {'wallSeconds': time.monotonic()-started, 'results': results})


if __name__ == '__main__':
    main()
