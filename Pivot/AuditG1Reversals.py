"""Test direct exit routes from recorded reversals with responsive frozen ghosts."""

import argparse
from copy import deepcopy
from pathlib import Path
import math

import torch

from Pivot.AnalyzeG1Coverage import findInterception
from Pivot.RescoreG1Streaks import checkHash, read
from Pivot.RunG1Pilot import ROOT, writeJson
from Source.Environment.Action import Action
from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanEnvironment import PacmanEnvironment
from Source.Evaluation.PacmanTimeEvaluation import makeOpponent, runTimeEpisode
from Source.Environment.PacmanTimeFeatures import getPacmanEdges
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy
from Source.Policies.RouteGhostPolicy import getRouteDistances


SAMPLES_PER_SPELL = 9
MAX_ROUTE_FRAMES = 240


def directMove(obs, target, declineReverse):
    actor = obs.state.agents[0]
    if not actor.decisionReady:
        return actor.direction
    edges = getPacmanEdges(obs.connections)
    distances = getRouteDistances(obs.connections, 'pacman', target)
    moves = [a for a in actor.legalActions if a != Action.STAY and
             (not declineReverse or a != -actor.direction)]
    if not moves:
        return None
    def cost(action):
        destination = edges[actor.node, action]
        return math.dist(actor.position, destination) + distances.get(destination, math.inf)
    return min(moves, key=cost)


def verifyContact(prefix, actions, ghostIndex, found):
    endStep, alternative = found
    env = deepcopy(prefix)
    try:
        for (pac, ghosts), action in zip(actions, alternative):
            moves = list(ghosts)
            moves[ghostIndex] = action
            _, _, _, _, info = env.step(pac, moves)
            if info.lifeLost:
                if info.stepCount != endStep:
                    raise ValueError('Counterfactual contact frame mismatch')
                return
        raise ValueError('Counterfactual contact did not occur')
    finally:
        env.close()


def testRoute(prefix, team, targetIndex, expectedFirstGhosts):
    env, ghosts = deepcopy(prefix), deepcopy(team)
    observations = env.getObservations()
    snapshots = [observations['pacman']]
    target = snapshots[0].state.exits[targetIndex]
    actions = []
    trace = {}
    result = {'targetIndex': targetIndex, 'outcome': 'frame_cap'}
    try:
        for i in range(MAX_ROUTE_FRAMES):
            action = directMove(observations['pacman'], target, i == 0)
            if action is None:
                result['outcome'] = 'forced_to_reverse_or_wait'
                break
            moves = ghosts.selectActions(observations)
            if i == 0 and list(moves) != expectedFirstGhosts:
                raise ValueError('Ghost state or RNG did not reproduce at branch')
            actions.append((action, moves))
            observations, _, done, truncated, info = env.step(action, moves)
            obs = observations['pacman']
            snapshots.append(obs)
            trace[info.stepCount - 1] = {'ghostActions': moves}
            if info.lifeLost:
                result['outcome'] = 'capture'
                break
            if done or truncated:
                result['outcome'] = info.outcome
                if info.outcome == 'escaped':
                    result['actualExitIndex'] = min(range(2), key=lambda k:
                        math.dist(obs.state.agents[0].position, obs.state.exits[k]))
                break
        result['frames'] = len(actions)
        if result['outcome'] == 'escaped':
            result['legalInterception'] = None
            distance = env.config.stepSeconds * env.config.speedPixelsPerSecond
            for index in range(4):
                witness = findInterception(snapshots, trace, index, distance)
                if witness is not None:
                    verifyContact(prefix, actions, index, witness)
                    result['legalInterception'] = {'ghost': snapshots[0].state.agents[index+1].agentId,
                                                   'frame': witness[0], 'moves': list(witness[1])}
                    break
        result['moves'] = [(int(action), list(moves)) for action, moves in actions]
        return result
    finally:
        env.close()


def auditSpell(row, case, pacman, checkpoint):
    replay = runTimeEpisode(case, pacman, 'frozenLearned', recordTrace=True, opponentCheckpoint=checkpoint)
    if (replay['stepCount'], replay['captures'], replay['outcome']) != (row['frames'], row['captures'], row['outcome']):
        raise ValueError('Frozen game does not match saved evidence')
    spells = row['spells']
    longest = max(range(len(spells)), key=lambda i: spells[i]['frames'])
    start = sum(s['frames'] for s in spells[:longest])
    end = start + spells[longest]['frames']
    trace = replay['trace']
    reversals = []
    for step in range(start + 1, end):
        before, after = trace[step-1]['state'], trace[step]['state']
        prior = before['agents'][0]['direction']
        if before['lives'] == after['lives'] and prior != Action.STAY and after['agents'][0]['direction'] == -prior:
            reversals.append(step)
    if len(reversals) != spells[longest]['reversals'] or len(reversals) < SAMPLES_PER_SPELL:
        raise ValueError('Reversal count differs from rescore')
    chosen = {reversals[round(i * (len(reversals)-1) / (SAMPLES_PER_SPELL-1))] for i in range(SAMPLES_PER_SPELL)}
    env = PacmanEnvironment(EnvironmentConfig(mazeIndex=case['mazeIndex']))
    team = makeOpponent('frozenLearned', case['ghostSeed'], checkpoint=checkpoint)
    samples = []
    try:
        observations, _ = env.reset(case['environmentSeed'])
        for step in range(max(chosen) + 1):
            recorded = trace[step]
            expected = recorded['ghostActions']
            if step in chosen:
                routes = [testRoute(env, team, index, expected) for index in (0, 1)]
                samples.append({'frame': step, 'factualFramesToSpellEnd': end-step,
                                'declinedMove': recorded['pacmanAction'], 'routes': routes})
            moves = team.selectActions(observations)
            if moves != expected:
                raise ValueError('Factual prefix ghost moves differ')
            observations, _, _, _, _ = env.step(Action(recorded['pacmanAction']), moves)
            state = observations['pacman'].state
            if any(a.position != old['position'] for a,old in zip(state.agents, recorded['state']['agents'])):
                raise ValueError('Factual prefix positions differ')
    finally:
        env.close()
    return {**case, 'reversals': len(reversals), 'spellStart': start, 'spellEnd': end, 'samples': samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = read(args.pair / 'Plan.json')
    p0 = ROOT / plan['p0Checkpoint']
    checkHash(p0, plan['p0Sha256'])
    teams = ('Parent', 'Handwritten', 'Original', 'Position')
    games = [(name, row) for name in teams for row in read(args.pair / 'StreakAudit' / f'{name}.json')]
    top = sorted(games, key=lambda x: -x[1]['candidateScore'])[:3]
    torch.set_num_threads(1)
    pacman, _ = PacmanTimePolicy.loadCheckpoint(p0)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, row in top:
        if name == 'Parent':
            checkpoint = ROOT / 'Pivot/Runs/G1LongerTrainingSeed18002/Final.pt'
            checkHash(checkpoint, plan['parentFinal'])
        elif name in ('Original', 'Position'):
            checkpoint = args.pair / name / 'Endpoint.pt'
            checkHash(checkpoint, read(checkpoint.parent / 'Training.json')['checkpointSha256'])
        else:
            raise ValueError('This audit expects learned teams in the three recorded top games')
        case = next(c for c in plan['developmentCases'] if c['episodeId'] == row['episodeId'])
        result = auditSpell(row, case, pacman, checkpoint)
        writeJson(args.output / f'{name}{case["episodeId"]}.json', result)
    checkHash(p0, plan['p0Sha256'])


if __name__ == '__main__':
    main()
