

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from heapq import heappop, heappush
from itertools import product
from math import dist
from pathlib import Path
import random
import time

import torch

from Pivot.RescoreG1Streaks import checkHash, read
from Pivot.RunG1Pilot import ROOT, writeJson
from Source.Environment.Action import Action
from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanEnvironment import PacmanEnvironment
from Source.Environment.PacmanTimeFeatures import getExitDistance
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy


def applyPrefix(env, pacman, obs, choices, limit):
    schedule = dict(choices)
    for frame in range(limit):
        legal = [g.legalActions for g in obs['pacman'].state.agents[1:]]
        if frame not in schedule and any(len(actions) > 1 for actions in legal):
            raise ValueError('Replay omitted a junction decision')
        moves = [Action(action) for action in schedule[frame]] if frame in schedule else [actions[0] for actions in legal]
        obs, _, _, _, _ = env.step(pacman.selectAction(obs['pacman']), moves)
    return obs


def search(case, pacman, output, width, seconds, deepestFirst=False, seed=387, prefix=(), prefixFrames=0):
    env = PacmanEnvironment(EnvironmentConfig(mazeIndex=case['mazeIndex']))
    initial, _ = env.reset(case['environmentSeed'])
    pacman.reset()
    initial = applyPrefix(env, pacman, initial, prefix, prefixFrames)
    original = (env, pacman, initial, tuple(choice for choice in prefix if choice[0] < prefixFrames))
    rng = random.Random(seed)
    buckets = defaultdict(list)
    pending = []
    best = original
    outcomes = Counter()
    seen = set()
    frames = 0
    started = time.monotonic()
    order = -1 if deepestFirst else 1

    def add(node):
        _, pac, obs, _ = node
        state = obs['pacman'].state
        key = (state, pac.nextDecision, pac.lastLives, pac.decisionPosition, pac.heldAction)
        if key in seen:
            return
        seen.add(key)
        bucket = state.stepCount
        if not buckets[bucket]:
            heappush(pending, order * bucket)
        p, *ghosts = state.agents
        nearby = sorted(dist(p.position, g.position) for g in ghosts)
        clearance = max(0.0, 40 - nearby[0])
        merit = (getExitDistance(obs['pacman']) - 240*(5-state.lives) - 2*clearance
                 - 0.2*abs(125-nearby[1]) + rng.uniform(-20, 20))
        candidates = buckets[bucket]
        candidates.append((merit, node))
        candidates.sort(key=lambda item: -item[0])
        del candidates[width:]

    def advance(node, initialMoves):
        nonlocal frames
        source, policy, obs, history = node
        branch = deepcopy(source)
        pac = deepcopy(policy, {id(policy.network): policy.network})
        moves = initialMoves
        first = obs['pacman'].state.stepCount
        history = (*history, (first, [int(action) for action in moves]))
        while True:
            if frames >= 80000 or time.monotonic() - started > seconds:
                raise TimeoutError('search_limit')
            action = pac.selectAction(obs['pacman'])
            obs, _, done, timeout, info = branch.step(action, moves)
            frames += 1
            node = (branch, pac, obs, history)
            if done or timeout or info.captures > 2:
                return node, 'budget' if info.captures > 2 else info.outcome
            legal = [g.legalActions for g in obs['pacman'].state.agents[1:]]
            if any(len(actions)>1 for actions in legal):
                return node, None
            moves = [actions[0] for actions in legal]

    add(original)
    reason = 'frontier_exhausted'
    try:
        while pending:
            frame = order * heappop(pending)
            nodes = buckets.pop(frame)
            while nodes:
                _, node = nodes.pop(0)
                legal = [g.legalActions for g in node[2]['pacman'].state.agents[1:]]
                for moves in product(*legal):
                    result, event = advance(node, moves)
                    if event:
                        outcomes[event] += 1
                        if event == 'timeout':
                            best = result
                            raise StopIteration
                        continue
                    if result[2]['pacman'].state.stepCount > best[2]['pacman'].state.stepCount:
                        best = result
                    add(result)
    except TimeoutError:
        reason = 'search_limit'
    except StopIteration:
        reason = 'verified_candidate'
    state = best[2]['pacman'].state
    obs, _ = env.reset(case['environmentSeed'])
    pacman.reset()
    obs = applyPrefix(env, pacman, obs, best[3], state.stepCount)
    if obs['pacman'].state != state:
        raise ValueError('Search path failed to reproduce')
    writeJson(output, {'case': case, 'frontierWidth': width, 'stop': reason, 'deepestFirst': deepestFirst, 'seed': seed,
                       'searchedFrames': frames, 'wallSeconds': time.monotonic()-started, 'prefixFrames': prefixFrames,
                       'terminalBranches': dict(outcomes), 'verifiedFrames': state.stepCount,
                       'verifiedCaptures': 5-state.lives, 'verifiedOutcome': state.outcome,
                       'junctionActions': best[3]})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', type=int, choices=range(5), default=0)
    parser.add_argument('--deepest-first', action='store_true')
    parser.add_argument('--seed', type=int, default=387)
    parser.add_argument('--prefix', type=Path)
    parser.add_argument('--rewind', type=int, default=240)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    plan = read(ROOT/'Pivot/Runs/G1PressureComparison/Plan.json')
    p0 = ROOT/plan['p0Checkpoint']
    checkHash(p0, plan['p0Sha256'])
    torch.set_num_threads(1)
    pac, _ = PacmanTimePolicy.loadCheckpoint(p0)
    prefix = read(args.prefix) if args.prefix else None
    case = plan['training'][args.case]
    if prefix and (prefix['case'] != case or args.rewind < 1):
        parser.error('Prefix must use the same case and a positive rewind')
    prefixFrames = max(0, prefix['verifiedFrames'] - args.rewind) if prefix else 0
    search(case, pac, args.output, width=12, seconds=100, deepestFirst=args.deepest_first,
           seed=args.seed, prefix=prefix['junctionActions'] if prefix else (), prefixFrames=prefixFrames)
    checkHash(p0, plan['p0Sha256'])


if __name__ == '__main__':
    main()
