

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
from statistics import mean
import subprocess
import sys
import time

import torch

from Pivot.AuditG1JunctionTurns import balancedCases
from Pivot.PressureGhostTeam import PressureGhostTeam
from Pivot.RescoreG1Streaks import checkHash, read
from Pivot.RunG1Pilot import ROOT, writeJson
from Pivot.TrainTacticalGhosts import episode
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy


DEFAULT = (0, 36, 4, 72, 2)
VARIANTS = {
    'ClosestGuard': DEFAULT,
    'FarGuard': (1, 36, 4, 72, 2),
    'DirectPursuit': (0, 0, 3, 144, 0),
    'StandOff': (0, 64, 8, 0, 3),
}
LIFE_VARIANTS = {
    'OneCaptureThenYield': (VARIANTS['DirectPursuit'], VARIANTS['FarGuard'], VARIANTS['FarGuard']),
    'SwitchGuardOnRespawn': (VARIANTS['ClosestGuard'], VARIANTS['FarGuard'], VARIANTS['StandOff']),
    'ConserveThenPress': (VARIANTS['StandOff'], VARIANTS['DirectPursuit'], VARIANTS['FarGuard']),
}
CHOICES = ((0, 1), (0, 24, 36, 48, 64, 96), (1, 3, 4, 6, 8, 12),
           (0, 48, 72, 96, 144, 210), (0, 1, 2, 3, 5))
EVALUATIONS = ('Delay', 'SameLife', 'Timeout')


class LifeAdaptiveTeam(PressureGhostTeam):
    def __init__(self, phases):
        self.phases = phases
        super().__init__(phases[0])

    def selectActions(self, observations):
        lives = observations['pacman'].state.lives
        captures = 0 if self.initialLives is None else self.initialLives - lives
        self.genes = self.phases[min(captures, len(self.phases)-1)]
        return super().selectActions(observations)


def objective(row, reward):
    if row['violation']:
        return -60.0
    if reward == 'Delay':
        return row['score']
    if reward == 'SameLife':
        return row['firstLifeSeconds'] - 2 * row['captures']
    if reward == 'Timeout':
        return (120.0 if row['outcome'] == 'timeout' else row['firstLifeSeconds']) - 5 * row['captures']
    raise ValueError(f'Unknown reward {reward}')


def summarize(rows):
    outcomes = Counter(row['outcome'] for row in rows)
    times = [row['seconds'] for row in rows if row['outcome'] == 'escaped']
    return {
        'games': len(rows),
        'escapes': outcomes['escaped'],
        'eliminations': outcomes['lives_exhausted'],
        'aliveTimeouts': outcomes['timeout'],
        'budgetViolations': sum(row['violation'] for row in rows),
        'compliantTimeouts': sum(row['outcome'] == 'timeout' and not row['violation'] for row in rows),
        'meanFirstLifeSeconds': mean(row['firstLifeSeconds'] for row in rows),
        'meanSuccessfulSeconds': mean(times) if times else None,
        'meanCaptures': mean(row['captures'] for row in rows),
        'meanGhostScore': mean(row['historicalScore'] for row in rows),
    }


def screen(path, plan, pacman, name):
    path.mkdir()
    rng = random.Random(48920)
    started = time.monotonic()
    trials = []
    bestGenes = DEFAULT
    bestScore = float('-inf')
    attempted = set()
    for index in range(18):
        if index < len(VARIANTS):
            genes = tuple(list(VARIANTS.values())[index])
        else:
            mutated = list(bestGenes)
            while tuple(mutated) in attempted:
                for dim in rng.sample(range(len(CHOICES)), rng.choice((1, 2, 3))):
                    mutated[dim] = rng.choice(CHOICES[dim])
            genes = tuple(mutated)
        rows = []
        try:
            for case in plan['training']:
                def check():
                    if time.monotonic() - started > 145:
                        raise TimeoutError('Training wall limit reached')
                team = PressureGhostTeam(genes, plan.get('momentum', False), plan.get('safetyFirst', False),
                                         plan.get('corridor', False))
                rows.append(episode(case, pacman, team, check=check))
        except TimeoutError:
            writeJson(path/'Partial.json', {'index': index, 'genes': genes, 'rows': rows})
            break
        score = mean(objective(row, name) for row in rows)
        trials.append({'trial': index, 'genes': genes, 'reward': score, 'rows': rows})
        attempted.add(genes)
        if score > bestScore:
            bestScore, bestGenes = score, genes
        writeJson(path/'Training.json', trials)
        writeJson(path/'Selected.json', {'genes': bestGenes, 'trainReward': bestScore,
                                        'trials': len(trials), 'wallSeconds': time.monotonic()-started})
    if not trials:
        raise RuntimeError('Training cap reached before one candidate was evaluated')


def evaluate(path, cases, pacman, genes, momentum=False, safetyFirst=False, corridor=False, allOut=False):
    path.mkdir()
    rows = []
    started = time.monotonic()
    for case in cases:
        def check():
            if time.monotonic() - started > 175:
                raise TimeoutError('Evaluation wall limit reached')
        team = (LifeAdaptiveTeam(genes) if isinstance(genes[0], (list, tuple))
                else PressureGhostTeam(genes, momentum, safetyFirst, corridor, allOut))
        rows.append(episode(case, pacman, team, check=check, maxEpisodeSteps=18000 if allOut else 3600))
        writeJson(path/'Cases.json', rows)
    writeJson(path/'Summary.json', {**summarize(rows), 'genes': genes,
                                   'wallSeconds': time.monotonic()-started})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--worker', choices=(*VARIANTS, *EVALUATIONS, *LIFE_VARIANTS))
    parser.add_argument('--life-adaptive', action='store_true')
    parser.add_argument('--momentum', action='store_true')
    parser.add_argument('--safety-first', action='store_true')
    parser.add_argument('--corridor', action='store_true')
    parser.add_argument('--optimize-timeout', action='store_true')
    parser.add_argument('--all-out', action='store_true')
    args = parser.parse_args()
    if args.life_adaptive and (args.momentum or args.safety_first or args.corridor or args.optimize_timeout or args.all_out):
        parser.error('--life-adaptive uses its own movement settings')
    if args.all_out and (args.safety_first or args.optimize_timeout):
        parser.error('--all-out pursues captures throughout the episode')
    output = args.output.resolve()
    if args.worker:
        plan = read(output/'Plan.json')
        torch.set_num_threads(1)
        checkpoint = ROOT/plan['p0Checkpoint']
        checkHash(checkpoint, plan['p0Sha256'])
        pacman, _ = PacmanTimePolicy.loadCheckpoint(checkpoint)
        name = args.worker
        genes = VARIANTS.get(name, LIFE_VARIANTS.get(name))
        if genes is None:
            screen(output/name, plan, pacman, name)
            genes = read(output/name/'Selected.json')['genes']
        evaluate(output/f'Eval{name}', plan['development'], pacman, genes, plan.get('momentum', False),
                 plan.get('safetyFirst', False), plan.get('corridor', False), plan.get('allOut', False))
        checkHash(checkpoint, plan['p0Sha256'])
        return

    parent = read(ROOT/'Pivot/Runs/G1TacticalLearningV1/Plan.json')
    cases = parent['development']
    candidates = balancedCases(516000000, {case['environmentSeed'] for case in cases})
    training = {}
    for case in candidates:
        key = case['mazeIndex'], tuple(case['exitColumns'])
        training.setdefault(key, case)
    slots = sorted(training)
    trainCases = [training[slots[i]] for i in (0, 1, 3, 4, 5)]
    output.mkdir(parents=True, exist_ok=False)
    rewards = (('Timeout',) if args.optimize_timeout else
               () if (args.life_adaptive or args.momentum or args.safety_first or args.corridor or args.all_out)
               else EVALUATIONS)
    writeJson(output/'Plan.json', {'p0Checkpoint': parent['p0Checkpoint'], 'p0Sha256': parent['p0Sha256'],
                                  'development': cases, 'training': trainCases, 'seed': 48920,
                                  'momentum': args.momentum,
                                  'safetyFirst': args.safety_first,
                                  'corridor': args.corridor,
                                  'allOut': args.all_out, 'maxEpisodeSteps': 18000 if args.all_out else 3600,
                                  'rewardNames': rewards,
                                  'initialVariants': LIFE_VARIANTS if args.life_adaptive else VARIANTS,
                                  'optimizer': '18 candidates per objective, greedy mutation with common seed',
                                  'roleAssignment': 'one guard, two flankers, one direct pursuer'})
    def launch(name):
        subprocess.run([sys.executable, '-m', 'Pivot.ComparePressureGhosts', '--output', str(output),
                        '--worker', name], check=True, cwd=ROOT, timeout=330)
    with ThreadPoolExecutor(max_workers=4) as pool:
        names = (('Timeout',) if args.optimize_timeout else ('DirectPursuit',) if args.all_out else
                 (*rewards, *(LIFE_VARIANTS if args.life_adaptive else VARIANTS)))
        list(pool.map(launch, names))


if __name__ == '__main__':
    main()
