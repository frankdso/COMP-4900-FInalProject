"""Search bounded joint tactical sequences on a training case with frozen P0."""
import argparse
from copy import deepcopy
from itertools import product
from pathlib import Path
import time

import torch

from Pivot.RescoreG1Streaks import checkHash, read
from Pivot.RunG1Pilot import ROOT, writeJson
from Pivot.TacticalGhostTeam import TacticalGhostTeam
from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanEnvironment import PacmanEnvironment
from Source.Environment.PacmanTimeFeatures import getExitDistance
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy


BLOCK = 30
WIDTH = 4
MODES = tuple(product((0,1), repeat=2))


def modeValues(guards, support):
    return {(*key, guards if key[0] < 2 else support):1.0
            for key in product(range(4), (1,2), range(2), range(2), range(2))}


def advance(node, mode, values, deadline):
    sourceEnv, sourcePac, sourceTeam, modes = node
    env, pac, team = deepcopy(sourceEnv), deepcopy(sourcePac), deepcopy(sourceTeam)
    team.values = values[mode]
    observations = env.getObservations()
    for frame in range(BLOCK):
        if time.monotonic() > deadline:
            raise TimeoutError('Search wall cap')
        obs = observations['pacman']
        action = pac.selectAction(obs)
        moves = team.selectActions(observations)
        observations, _, done, truncated, info = env.step(action, moves)
        if done or truncated or info.captures > 2:
            break
    result = 'budget' if info.captures > 2 else info.outcome
    return (env,pac,team,(*modes,mode)), observations['pacman'], result, frame+1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    plan = read(args.training/'Plan.json')
    case = plan['schedules']['48101'][0]
    p0 = ROOT/plan['p0Checkpoint']
    checkHash(p0,plan['p0Sha256'])
    torch.set_num_threads(1)
    pac,_ = PacmanTimePolicy.loadCheckpoint(p0)
    env = PacmanEnvironment(EnvironmentConfig(mazeIndex=case['mazeIndex']))
    env.reset(case['environmentSeed'])
    initial = (env,pac,TacticalGhostTeam(0),())
    args.output.mkdir(parents=True,exist_ok=False)
    writeJson(args.output/'Plan.json',{'case':case,'p0':plan['p0Sha256'],'width':WIDTH,
        'blockFrames':BLOCK,'modes':MODES,'wallSeconds':120,'simFrameCap':57600,
        'selection':'first training case, rank by visible distance to exit minus 128 pixels per capture; one survivor per exact public state'})
    frontier = [initial]
    best = initial
    values = {m:modeValues(*m) for m in MODES}
    counts = {'escaped':0,'budget':0,'timeout':0}
    frames = 0
    layers = []
    start = time.monotonic()
    stop = 'frontier_exhausted'
    try:
        while frontier:
            candidates = {}
            for node in frontier:
                for mode in MODES:
                    if frames+BLOCK > 57600:
                        raise TimeoutError('Search frame cap')
                    new,obs,result,used = advance(node,mode,values,start+120)
                    frames += used
                    if result:
                        counts[result] += 1
                        if result=='timeout':
                            best = new
                            break
                        continue
                    key = (obs.state, new[1].nextDecision, new[1].decisionPosition, new[1].heldAction,
                           new[2].assignment)
                    merit = getExitDistance(obs)-128*(5-obs.state.lives)
                    candidates.setdefault(key,(merit,new))
                if counts['timeout']:
                    break
            if counts['timeout']:
                stop = 'witness'
                break
            ordered = sorted(candidates.values(),key=lambda v:-v[0])
            frontier = [n for _,n in ordered[:WIDTH]]
            if frontier:
                best = frontier[0]
            layers.append({'uniqueSurvivors':len(ordered),'retained':len(frontier),'simulationFrames':frames})
            writeJson(args.output/'Layers.json',layers)
    except TimeoutError as exc:
        stop = str(exc)
    state = best[0].getGlobalState()
    replay = initial
    event = None
    for mode in best[3]:
        replay,_,event,_ = advance(replay,mode,values,float('inf'))
    if replay[0].getGlobalState() != state or (stop=='witness' and event!='timeout'):
        raise ValueError('Search path failed closed-loop replay')
    writeJson(args.output/'Result.json',{'stop':stop,'counts':counts,'frames':frames,'seconds':time.monotonic()-start,
        'replayedFrames':state.stepCount,'replayedCaptures':5-state.lives,'modes':best[3]})
    checkHash(p0,plan['p0Sha256'])


if __name__=='__main__':
    main()
