"""Branch one legal ghost turn and measure frozen P0's same-life response."""
import argparse
from collections import Counter
from copy import deepcopy
from functools import lru_cache
import heapq
import math
from pathlib import Path
import random
from statistics import mean

import torch
from Game.constants import PORTAL, TILEWIDTH, TILEHEIGHT
from Game.mazedata import Maze1, Maze2

from Pivot.RescoreG1Streaks import checkHash, read
from Pivot.RunG1Pilot import ROOT, writeJson
from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanEnvironment import PacmanEnvironment
from Source.Evaluation.BaselineEvaluation import buildEpisodeSuite
from Source.Evaluation.BehaviorMetrics import BehaviorMetrics
from Source.Evaluation.PacmanTimeEvaluation import makeOpponent
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy
from Source.Policies.RouteGhostPolicy import getRouteDistances


RULES = ('nearer', 'farther')


@lru_cache(maxsize=512)
def projectedJunction(connections, start, exits):
    portals = {e.origin:e.destination for e in connections if e.direction == PORTAL}
    edges = {}
    for edge in connections:
        if edge.direction != PORTAL and 'pacman' in edge.allowedAgents:
            edges.setdefault(edge.origin, []).append((portals.get(edge.destination, edge.destination),
                                                      math.dist(edge.origin, edge.destination)))
    queue = [(0.0, start, ())]
    seen = set()
    while queue:
        cost, node, path = heapq.heappop(queue)
        if node in seen:
            continue
        seen.add(node)
        if node in exits:
            return next((n for n in path if len(edges.get(n, ())) >= 3), None)
        for end, length in edges.get(node, ()):
            if end not in seen:
                heapq.heappush(queue, (cost+length, end, (*path,end)))
    return None


def suggestedMoves(obs, sampled, junction=False, excludedHouse=None):
    state = obs.state
    pac = state.agents[0]
    choices = [(i, g) for i, g in enumerate(state.agents[1:]) if len(g.legalActions) > 1]
    if excludedHouse is not None:
        choices = [(i,g) for i,g in choices if len(g.legalActions)>=3 and g.position not in excludedHouse]
    if not choices:
        return {}
    if junction:
        directions = [('junction', projectedJunction(obs.connections, pac.target, state.exits))]
    else:
        def pacDistance(exitPoint):
            routes = getRouteDistances(obs.connections, 'pacman', exitPoint)
            return min(math.dist(pac.position, node) + routes.get(node, math.inf) for node in (pac.node, pac.target))
        directions = zip(RULES, sorted(state.exits, key=pacDistance))
    result = {}
    for rule, target in directions:
        if target is None:
            continue
        largest = 0
        for i, ghost in choices:
            routes = getRouteDistances(obs.connections, ghost.agentId, target)
            costs = {edge.direction: math.dist(ghost.position, edge.destination) + routes.get(edge.destination, math.inf)
                     for edge in obs.connections if edge.origin == ghost.node and edge.direction in ghost.legalActions
                     and ghost.agentId in edge.allowedAgents}
            action = min(ghost.legalActions, key=costs.__getitem__)
            gain = costs[sampled[i]] - costs[action]
            if math.isfinite(gain) and gain > largest:
                largest = gain
                result[rule] = (i, action)
    return result


def playBranch(env, pacman, team, pacAction, moves):
    """Starting policies have already sampled the simultaneous first actions."""
    branch, pac, ghosts = deepcopy(env), deepcopy(pacman), deepcopy(team)
    observations = branch.getObservations()
    start = observations['pacman'].state.stepCount
    metrics = BehaviorMetrics()
    nodes = set()
    try:
        while True:
            obs = observations['pacman']
            actor = obs.state.agents[0]
            if actor.decisionReady:
                nodes.add(actor.node)
            metrics.recordAction(obs, pacAction, branch.config.stepSeconds * branch.config.speedPixelsPerSecond)
            observations, _, ended, timedOut, info = branch.step(pacAction, moves)
            if ended or timedOut or info.lifeLost:
                return {'frames': info.stepCount - start, 'event': 'capture' if info.lifeLost else info.outcome,
                        'pixels': metrics.traveledPixels, 'nodes': sorted(nodes),
                        'reversals': metrics.reversals}
            pacAction = pac.selectAction(observations['pacman'])
            moves = ghosts.selectActions(observations)
    finally:
        branch.close()


def cleanGain(first, second):
    return (first['event'] == second['event'] == 'escaped' and second['frames'] >= first['frames'] + 30
            and second['pixels'] >= first['pixels'] + 64 and len(second['nodes']) > len(first['nodes']))


def nearbyAlternatives(obs, moves):
    pac = obs.state.agents[0]
    alternatives = []
    for i, ghost in enumerate(obs.state.agents[1:]):
        if len(ghost.legalActions) < 2:
            continue
        distance = min(getRouteDistances(obs.connections, ghost.agentId, endpoint).get(ghost.node, math.inf)
                       + math.dist(pac.position, endpoint) for endpoint in (pac.node, pac.target))
        if distance <= 128:
            alternatives.extend((i,a) for a in ghost.legalActions if a != moves[i])
    return alternatives


def auditGame(case, pacman, checkpoint, triggers, rules, life, expected=None, enumerateTurns=False, distinct=False):
    env = PacmanEnvironment(EnvironmentConfig(mazeIndex=case['mazeIndex']))
    team = makeOpponent('frozenLearned', case['ghostSeed'], checkpoint=checkpoint)
    pacman.reset()
    pending = {(t, rule) for t in triggers for rule in rules}
    rows, events = [], []
    nearMode = 'nearbyAlternatives' in rules
    nextNearStep = 0
    remainingNearFrames = 2
    excludedHouse = None
    if distinct:
        spec = (Maze1, Maze2)[case['mazeIndex']]()
        homeTiles = [spec.addOffset(x,y) for x,y in ((2,0),(0,2),(4,2),(0,3),(2,3),(4,3),(0,4),(4,4))]
        excludedHouse = {(x*TILEWIDTH,y*TILEHEIGHT) for x,y in homeTiles}
    try:
        observations, _ = env.reset(case['environmentSeed'])
        while True:
            obs = observations['pacman']
            state = obs.state
            step = state.stepCount
            action = pacman.selectAction(obs)
            moves = team.selectActions(observations)
            junction = 'junction' in rules
            active = sorted((t,r) for t,r in pending if t <= step < t+(120 if junction else 90) and state.lives == life)
            nearOptions = []
            if nearMode and state.lives == life and remainingNearFrames and step >= nextNearStep:
                nearOptions = nearbyAlternatives(obs,moves)
                if nearOptions:
                    active = [(step,'nearbyAlternatives')]
                    nextNearStep = step + 30
                    remainingNearFrames -= 1
            if active:
                if nearMode:
                    proposals = {'nearbyAlternatives':nearOptions}
                elif enumerateTurns:
                    options = [(i,a) for i,g in enumerate(state.agents[1:]) for a in g.legalActions if a != moves[i]]
                    proposals = {'all': options} if options else {}
                else:
                    proposals = {r:[m] for r,m in suggestedMoves(obs, moves, junction, excludedHouse).items()}
                baseline = None
                cache = {}
                for trigger, rule in active:
                    if rule not in proposals:
                        continue
                    if baseline is None:
                        baseline = playBranch(env, pacman, team, action, moves)
                    for i, alternate in proposals[rule]:
                        if (i, alternate) not in cache:
                            changed = list(moves)
                            changed[i] = alternate
                            cache[i, alternate] = playBranch(env, pacman, team, action, changed)
                        variant = cache[i, alternate]
                        rows.append({'trigger': trigger, 'rule': rule, 'step': step, 'ghost': state.agents[i+1].agentId,
                            'from': moves[i].name, 'to': alternate.name, 'position':state.agents[i+1].position,
                            'legalTurns':len(state.agents[i+1].legalActions), 'base': baseline, 'changed': variant,
                            'extraFrames': variant['frames']-baseline['frames'], 'detour': cleanGain(baseline,variant),
                            'shortening': cleanGain(variant,baseline)})
                        if junction:
                            alternatives = [a for a in state.agents[i+1].legalActions
                                            if a != moves[i] and (not distinct or a != alternate)]
                            arbitrary = random.Random(case['ghostSeed'] + 827).choice(alternatives)
                            arbitraryMoves = list(moves)
                            arbitraryMoves[i] = arbitrary
                            rows[-1]['arbitraryMove'] = arbitrary.name
                            rows[-1]['arbitrary'] = (variant if arbitrary == alternate else
                                playBranch(env, pacman, team, action, arbitraryMoves))
                    pending.discard((trigger,rule))
            observations, _, ended, timedOut, info = env.step(action, moves)
            if ended or timedOut or info.lifeLost:
                events.append((info.stepCount, 'capture' if info.lifeLost else info.outcome))
            if ended or timedOut:
                break
        if expected and (info.outcome, info.captures, info.stepCount) != (expected['outcome'],expected['captures'],expected['frames']):
            raise ValueError('Unmodified episode differs from the saved development game')
        for row in rows:
            base = row['base']
            if next(e for e in events if e[0] > row['step']) != (row['step']+base['frames'],base['event']):
                raise ValueError('Cloned reference branch failed factual reproduction')
        rows.extend({'trigger':t, 'rule':r, 'extraFrames':0, 'detour':False, 'shortening':False}
                    for t,r in sorted(pending))
        return {**case, 'rows':rows, 'outcome':info.outcome, 'captures':info.captures, 'frames':info.stepCount}
    finally:
        env.close()


def summary(games, rule):
    rows = [r for g in games for r in g['rows'] if r['rule']==rule]
    changed = [r for r in rows if 'step' in r]
    return {'slots':len(rows), 'changed':len(changed), 'detours':sum(r['detour'] for r in rows),
        'shortenings':sum(r['shortening'] for r in rows), 'meanExtraSeconds':mean(r['extraFrames']/30 for r in rows),
        'netCaptures':sum(int(r['changed']['event']=='capture')-int(r['base']['event']=='capture') for r in changed),
        'detourMazes':sorted({g['mazeIndex'] for g in games if any(r['rule']==rule and r['detour'] for r in g['rows'])})}


def balancedCases(seed, reserved):
    cases = []
    layouts = Counter()
    for case in buildEpisodeSuite(56, seed):
        layout = case['mazeIndex'], tuple(case['exitColumns'])
        if layouts[layout] < 4:
            cases.append(case)
            layouts[layout] += 1
    if len(cases) != 28 or {r['environmentSeed'] for r in cases} & reserved:
        raise ValueError('Development suite mismatch')
    return cases


def junctionCheck(output, cases, pacman, parent, distinct=False):
    writeJson(output/'Scenarios.json', cases)
    games = []
    for case in cases:
        games.append(auditGame(case,pacman,parent,[30],['junction'],5,distinct=distinct))
        writeJson(output/'Games.json',games)
    result = summary(games,'junction')
    changed = [r for game in games for r in game['rows'] if 'step' in r]
    result['differentFromArbitrary'] = sum(r['arbitraryMove'] != r['to'] for r in changed)
    result['meanSecondsVersusArbitrary'] = sum(r['changed']['frames']-r['arbitrary']['frames'] for r in changed)/(30*len(cases))
    result['gainsVersusArbitrary'] = sum(cleanGain(r['arbitrary'],r['changed']) for r in changed)
    result['lossesVersusArbitrary'] = sum(cleanGain(r['changed'],r['arbitrary']) for r in changed)
    result['passed'] = (result['detourMazes']==[0,1] and result['detours']>result['shortenings']
        and result['meanExtraSeconds']>0 and result['netCaptures']<=0 and result['meanSecondsVersusArbitrary']>0
        and result['gainsVersusArbitrary']>result['lossesVersusArbitrary'])
    writeJson(output/'Summary.json',result)
    return result['passed']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--junction-check',action='store_true')
    mode.add_argument('--distinct-check',action='store_true')
    mode.add_argument('--nearby-examples',action='store_true')
    args=parser.parse_args()
    plan=read(args.pair/'Plan.json')
    parent=ROOT/'Pivot/Runs/G1LongerTrainingSeed18002/Final.pt'
    other=args.pair/'Original/Endpoint.pt'
    p0=ROOT/plan['p0Checkpoint']
    checkHash(parent,plan['parentFinal'])
    checkHash(other,read(other.parent/'Training.json')['checkpointSha256'])
    checkHash(p0,plan['p0Sha256'])
    torch.set_num_threads(1)
    pacman,_=PacmanTimePolicy.loadCheckpoint(p0)
    args.output.mkdir(parents=True,exist_ok=False)
    reserved = {r['environmentSeed'] for r in plan['developmentCases']}
    if args.nearby_examples:
        groups = Counter()
        games = []
        for row in read(args.pair/'StreakAudit/Parent.json'):
            layout = row['mazeIndex'],tuple(row['exitColumns'])
            if row['outcome']!='escaped' or groups[layout]>=2:
                continue
            groups[layout]+=1
            case = next(c for c in plan['developmentCases'] if c['episodeId']==row['episodeId'])
            games.append(auditGame(case,pacman,parent,[],['nearbyAlternatives'],5-row['captures'],row))
            writeJson(args.output/'Games.json',games)
        checkHash(p0,plan['p0Sha256'])
        return
    if args.distinct_check:
        reserved.update(r['environmentSeed'] for r in balancedCases(381527000,reserved))
        junctionCheck(args.output,balancedCases(402527000,reserved),pacman,parent,distinct=True)
        checkHash(p0,plan['p0Sha256'])
        return
    if args.junction_check:
        cases = balancedCases(381527000, reserved)
        if junctionCheck(args.output,cases,pacman,parent):
            replication = args.output/'Replication'
            replication.mkdir()
            cases = balancedCases(391527000, reserved | {r['environmentSeed'] for r in cases})
            junctionCheck(replication,cases,pacman,parent)
        checkHash(p0,plan['p0Sha256'])
        return
    jobs=[]
    for arm,idx in (('Original',5),('Parent',1),('Parent',13)):
        row=next(x for x in read(args.pair/'StreakAudit'/f'{arm}.json') if x['episodeId']==idx)
        case=next(x for x in plan['developmentCases'] if x['episodeId']==idx)
        longest=max(range(len(row['spells'])),key=lambda i:row['spells'][i]['frames'])
        start=sum(s['frames'] for s in row['spells'][:longest])
        jobs.append((case,other if arm=='Original' else parent,[start+n for n in (30,90,150)],5-longest,row))
    games=[]
    for case,checkpoint,triggers,life,row in jobs:
        games.append(auditGame(case,pacman,checkpoint,triggers,RULES,life,row))
        writeJson(args.output/'Exploration.json',games)
    scores={r:summary(games,r) for r in RULES}
    eligible=[r for r in RULES if scores[r]['detours']]
    winner=max(eligible,key=lambda r:(scores[r]['detours']-scores[r]['shortenings'],scores[r]['meanExtraSeconds'])) if eligible else None
    writeJson(args.output/'Selection.json',{'rules':scores,'nominated':winner})
    if winner is None:
        alternatives=[]
        for case,checkpoint,triggers,life,row in jobs:
            alternatives.append(auditGame(case,pacman,checkpoint,triggers,['all'],life,row,True))
            writeJson(args.output/'AllAlternatives.json',alternatives)
        return
    cases=balancedCases(381527000,reserved)
    writeJson(args.output/'CheckScenarios.json',cases)
    results=[]
    for case in cases:
        results.append(auditGame(case,pacman,parent,[30],[winner],5))
        writeJson(args.output/'Check.json',results)
    writeJson(args.output/'CheckSummary.json',summary(results,winner))
    checkHash(p0,plan['p0Sha256'])


if __name__=='__main__':
    main()
