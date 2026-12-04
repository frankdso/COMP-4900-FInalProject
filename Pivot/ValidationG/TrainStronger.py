"""Train two fresh G contenders on a wider set of independent Pac-Man styles."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path
import random
import time

from Source.Environment.Action import Action
from Pivot.ValidationG.Common import ROOT, cases, digest, play, read, summarize, write
from Pivot.ValidationG.GhostTeam import RANGES, ValidationGhostTeam
from Pivot.ValidationG.PracticePacman import CALIBRATION, PRACTICE, PracticePacman
from Pivot.ValidationG.Routes import clearance, graph, pathToward, routeCosts
from Pivot.ValidationG.Train import mutate, ranking


SEEDS = (31003, 31004)
POPULATION = 8
GENERATIONS = 4
WALL_CAP = 650
EVASIVE = ('reverseWhenThreatened', 'routeSwitch')


class EvasivePracticePacman:
    def __init__(self, style, seed):
        self.style = style
        self.rng = random.Random(seed)
        self.lastReverse = -30
        self.lives = None
        self.visits = {}

    def selectAction(self, observation):
        state = observation.state
        pac, *ghosts = state.agents
        if self.lives != state.lives:
            self.lives = state.lives
            self.visits.clear()
            self.lastReverse = state.stepCount-30
        if not pac.decisionReady:
            reverse = Action(-pac.direction)
            if self.style == 'reverseWhenThreatened' and reverse in pac.legalActions:
                front = min(clearance(pac.position, pac.target, g.position) for g in ghosts)
                back = min(clearance(pac.position, pac.node, g.position) for g in ghosts)
                if front < 21 and back > front + 12 and state.stepCount-self.lastReverse >= 21:
                    self.lastReverse = state.stepCount
                    return reverse
            return pac.direction
        self.visits[pac.node] = self.visits.get(pac.node, 0)+1
        links, _, _ = graph(observation.connections, 'pacman')
        edges = links.get(pac.node, {})
        legal = [a for a in pac.legalActions if a in edges]
        if not legal:
            return pac.legalActions[0]
        riskWeight = 5.5 if self.style == 'reverseWhenThreatened' else 3.0
        def score(action):
            node, length = edges[action]
            nearby = min(clearance(pac.position, node, g.position) for g in ghosts)
            distances = []
            for exit in state.exits:
                walk = pathToward(observation.connections, node, exit)[:4]
                traffic = sum(max(0., 48-min(dist(point, g.target) for g in ghosts)) for point in walk)
                route = routeCosts(observation.connections, 'pacman', exit).get((node, 0), 2000)
                distances.append(route + (riskWeight if self.style == 'routeSwitch' else 0.8)*traffic)
            return (length + min(distances) + riskWeight*max(0., 38-nearby)
                    + 25*self.visits.get(node, 0) + self.rng.random()*.05)
        return min(legal, key=score)


def evaluateCandidate(parameters, scenarios, deadline):
    def limit():
        if time.monotonic() >= deadline:
            raise TimeoutError('Independent training wall limit')
    rows = []
    for case in scenarios:
        style = case['pacmanStyle']
        factory = EvasivePracticePacman if style in EVASIVE else PracticePacman
        rows.append(play(case, factory(style, case['ghostSeed']), ValidationGhostTeam(parameters), limit))
    return {'parameters': parameters, 'summary': summarize(rows), 'episodes': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    past = read(ROOT/'Pivot/Runs/ValidationG/First/Plan.json')
    training = {str(seed): cases(660000000+i*10000, 3, (*PRACTICE, *EVASIVE)) for i, seed in enumerate(SEEDS)}
    calibration = cases(663000001, 4, (*CALIBRATION[1:], CALIBRATION[0]))
    validation = cases(664000000, 4)
    groups = [*past['training'].values(), past['calibration'], past['validation'],
              *training.values(), calibration, validation]
    for key in ('environmentSeed', 'ghostSeed'):
        sets = [{r[key] for r in group} for group in groups]
        if any(a & b for i, a in enumerate(sets) for b in sets[i+1:]):
            raise ValueError(f'Manifest leaked {key} across stages')
    output.mkdir(parents=True, exist_ok=False)
    sources = sorted([*ROOT.glob('Pivot/ValidationG/*.py'), *ROOT.glob('Source/Environment/*.py'),
                      *ROOT.glob('Game/maze*.txt')])
    write(output/'Plan.json', {'training': training, 'calibration': calibration, 'validation': validation,
                              'seeds': SEEDS, 'generations': GENERATIONS, 'population': POPULATION,
                              'wallSecondsCap': WALL_CAP, 'minimumCalibrationWins': 24,
                              'mustMatchG1': True, 'humanApprovalRequired': True,
                              'sourceHashes': {p.relative_to(ROOT).as_posix(): digest(p) for p in sources}})
    rngs = {seed: random.Random(seed) for seed in SEEDS}
    def initial(seed):
        return tuple(rngs[seed].uniform(low, high) for low, high in RANGES)
    populations = {seed: [initial(seed) for _ in range(POPULATION)] for seed in SEEDS}
    started = time.monotonic()
    deadline = started+WALL_CAP
    winners = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for generation in range(GENERATIONS):
            work = {seed: [pool.submit(evaluateCandidate, params, training[str(seed)], deadline)
                           for params in population] for seed, population in populations.items()}
            for seed, futures in work.items():
                variants = [future.result() for future in futures]
                variants.sort(key=ranking, reverse=True)
                winner = winners[seed] = variants[0]
                write(output/f'Seed{seed}Generation{generation+1}.json', variants)
                top = [row['parameters'] for row in variants[:2]]
                populations[seed] = top + [mutate(rngs[seed], rngs[seed].choice(top), 0.36/(generation+1))
                                           for _ in range(POPULATION-3)] + [initial(seed)]
                print(f'G{seed}, generation {generation+1}: {winner["summary"]["wins"]}/21 wins', flush=True)
    frozen = {}
    planHash = digest(output/'Plan.json')
    for seed, winner in winners.items():
        path = output/f'G{seed}.json'
        write(path, {'version': ValidationGhostTeam.VERSION, 'seed': seed, 'parameters': winner['parameters'],
                     'trainingSummary': winner['summary'], 'planSha256': planHash})
        frozen[str(seed)] = {'name': path.name, 'sha256': digest(path)}
    write(output/'Frozen.json', {'teams': frozen, 'planSha256': planHash, 'wallSeconds': time.monotonic()-started})


if __name__ == '__main__':
    main()
