"""Replay frozen development games and score the longest capture-free spell."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from Pivot.RunG1Pilot import ROOT, writeJson
from Source.Environment.Action import Action
from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Evaluation.PacmanTimeEvaluation import runTimeEpisode
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def checkHash(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Unexpected checkpoint at {path}')


def replay(case, pacman, team, checkpoint, original):
    config = EnvironmentConfig(mazeIndex=case['mazeIndex'])
    spells = []
    start = 0
    lives = config.initialLives
    previous = None
    motionSamples = stationary = reversals = nearby = 0

    def observe(_, observations):
        nonlocal previous, start, lives, motionSamples, stationary, reversals, nearby
        state = observations['pacman'].state
        captured = state.lives < lives
        actor = state.agents[0]
        if not captured:
            if previous is not None:
                motionSamples += 1
                stationary += actor.position == previous.position
                reversals += previous.direction != Action.STAY and actor.direction == -previous.direction
            nearby += any(math.dist(actor.position, g.position) <= 32 for g in state.agents[1:])
            previous = actor
        if captured or state.terminated or state.truncated:
            spells.append({'frames': state.stepCount - start, 'end': 'capture' if captured else state.outcome,
                           'motionSamples': motionSamples, 'stationaryFrames': stationary,
                           'reversals': reversals, 'framesWithin32Pixels': nearby})
            start, lives = state.stepCount, state.lives
            previous = None
            motionSamples = stationary = reversals = nearby = 0

    row = runTimeEpisode(case, pacman, team, renderer=observe, opponentCheckpoint=checkpoint)
    for key in (*case, 'captures', 'stepCount', 'outcome'):
        if row[key] != original[key]:
            raise ValueError(f'Replay mismatch for {key}, case {case}')
    if (sum(s['frames'] for s in spells) != row['stepCount']
            or sum(s['end'] == 'capture' for s in spells) != row['captures']):
        raise ValueError('Life segments do not match the recorded episode')
    longest = max(s['frames'] for s in spells) * config.stepSeconds
    eliminated = row['outcome'] == 'lives_exhausted'
    cost = 2 * row['captures']
    if not math.isclose(original['score'], (0 if eliminated else row['elapsedSeconds']) - cost, abs_tol=1e-7):
        raise ValueError('Original task score mismatch')
    return {**case, 'outcome': row['outcome'], 'frames': row['stepCount'], 'captures': row['captures'],
            'originalScore': original['score'], 'longestSeconds': longest,
            'candidateScore': (0 if eliminated else longest) - cost, 'spells': spells}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    plan = read(args.pair / 'Plan.json')
    parent = ROOT / 'Pivot/Runs/G1LongerTrainingSeed18002'
    cases = plan['developmentCases']
    p0 = ROOT / plan['p0Checkpoint']
    checkHash(p0, plan['p0Sha256'])
    checkHash(parent / 'Final.pt', plan['parentFinal'])
    teams = {'Parent': (parent / 'Final.pt', read(parent / 'Evaluations.json')['Episode300']['episodes']),
             'Handwritten': (None, read(args.pair / 'HandwrittenRecheck/Cases.json'))}
    for arm in ('Original', 'Position'):
        checkpoint = args.pair / arm / 'Endpoint.pt'
        checkHash(checkpoint, read(checkpoint.parent / 'Training.json')['checkpointSha256'])
        teams[arm] = checkpoint, read(checkpoint.parent / 'EvaluationCases.json')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    pacman, _ = PacmanTimePolicy.loadCheckpoint(p0)
    for name, (checkpoint, reference) in teams.items():
        rows = []
        for case, original in zip(cases, reference, strict=True):
            rows.append(replay(case, pacman, 'frozenLearned' if checkpoint else 'coordinated', checkpoint, original))
            writeJson(args.output / f'{name}.json', rows)
    solo = []
    seen = set()
    for case in cases:
        layout = (case['mazeIndex'], tuple(case['exitColumns']))
        if layout not in seen:
            seen.add(layout)
            row = runTimeEpisode(case, pacman, 'solo')
            solo.append({key: row[key] for key in (*case, 'outcome', 'stepCount', 'elapsedSeconds', 'behavior')})
    writeJson(args.output / 'SoloLayouts.json', solo)
    checkHash(p0, plan['p0Sha256'])


if __name__ == '__main__':
    main()
