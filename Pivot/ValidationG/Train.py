"""Fit the two independent ghost teams using practice games only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import random
from pathlib import Path
import time

from Pivot.ValidationG.Common import ROOT, cases, digest, play, summarize, write
from Pivot.ValidationG.GhostTeam import RANGES, ValidationGhostTeam
from Pivot.ValidationG.PracticePacman import CALIBRATION, PRACTICE, PracticePacman


SEEDS = (31001, 31002)
GENERATIONS = 3
POPULATION = 7
WALL_CAP = 650


def evaluateCandidate(parameters, scenarios, deadline):
    def limit():
        if time.monotonic() >= deadline:
            raise TimeoutError('Independent training wall limit')
    rows = [play(case, PracticePacman(case['pacmanStyle'], case['ghostSeed']),
                 ValidationGhostTeam(parameters), limit) for case in scenarios]
    return {'parameters': parameters, 'summary': summarize(rows), 'episodes': rows}


def ranking(entry):
    row = entry['summary']
    return row['wins'], row['captures'], -sum(r['frames'] for r in entry['episodes'])


def freshPopulation(rng):
    return [tuple(rng.uniform(low, high) for low, high in RANGES) for _ in range(POPULATION)]


def mutate(rng, parameters, deviation):
    return tuple(max(low, min(high, current+rng.gauss(0., deviation*(high-low))))
                 for current, (low, high) in zip(parameters, RANGES, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    training = {str(seed): cases(650000000+10000*i, 2, PRACTICE) for i, seed in enumerate(SEEDS)}
    calibration = cases(653000000, 4, CALIBRATION)
    validation = cases(654000000, 4)
    groups = [*training.values(), calibration, validation]
    for key in ('environmentSeed', 'ghostSeed'):
        seedGroups = [{r[key] for r in group} for group in groups]
        if any(a & b for i, a in enumerate(seedGroups) for b in seedGroups[i+1:]):
            raise ValueError(f'Manifest leaked {key} across stages')
    output.mkdir(parents=True, exist_ok=False)
    sources = sorted([*ROOT.glob('Pivot/ValidationG/*.py'), *ROOT.glob('Source/Environment/*.py'),
                      *ROOT.glob('Game/maze*.txt')])
    write(output/'Plan.json', {'training': training, 'calibration': calibration, 'validation': validation,
                              'seeds': SEEDS, 'generations': GENERATIONS, 'population': POPULATION,
                              'wallSecondsCap': WALL_CAP, 'minimumCalibrationWins': 24,
                              'mustMatchG1': True, 'humanApprovalRequired': True,
                              'sourceHashes': {p.relative_to(ROOT).as_posix(): digest(p) for p in sources}})
    rng = {seed: random.Random(seed) for seed in SEEDS}
    populations = {seed: freshPopulation(rng[seed]) for seed in SEEDS}
    started = time.monotonic()
    deadline = started+WALL_CAP
    final = {}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for generation in range(GENERATIONS):
            futures = {seed: [pool.submit(evaluateCandidate, params, training[str(seed)], deadline)
                              for params in populations[seed]] for seed in SEEDS}
            for seed, pending in futures.items():
                variants = [future.result() for future in pending]
                variants.sort(key=ranking, reverse=True)
                winner = variants[0]
                write(output/f'Seed{seed}Generation{generation+1}.json', variants)
                final[seed] = winner
                survivors = [variant['parameters'] for variant in variants[:2]]
                populations[seed] = survivors + [mutate(rng[seed], rng[seed].choice(survivors), 0.32/(generation+1))
                                                 for _ in range(POPULATION-2)]
                print(f'G{seed}, generation {generation+1}: {winner["summary"]["wins"]}/14 practice wins', flush=True)
    manifests = {}
    for seed, winner in final.items():
        path = output/f'G{seed}.json'
        write(path, {'version': ValidationGhostTeam.VERSION, 'seed': seed, 'parameters': winner['parameters'],
                     'trainingSummary': winner['summary'], 'planSha256': digest(output/'Plan.json')})
        manifests[str(seed)] = {'name': path.name, 'sha256': digest(path)}
    write(output/'Frozen.json', {'teams': manifests, 'planSha256': digest(output/'Plan.json'),
                                'wallSeconds': time.monotonic()-started})


if __name__ == '__main__':
    main()
