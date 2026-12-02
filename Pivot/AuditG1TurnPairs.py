"""Test same-frame ghost turns against an unchanged, responsive Pac-Man."""
import argparse
from itertools import combinations, product
from pathlib import Path

import torch
from Game.constants import TILEHEIGHT, TILEWIDTH
from Game.mazedata import Maze1, Maze2
from Pivot.AuditG1JunctionTurns import balancedCases, cleanGain, playBranch
from Pivot.RescoreG1Streaks import checkHash, read
from Pivot.RunG1Pilot import ROOT, writeJson
from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanEnvironment import PacmanEnvironment
from Source.Evaluation.PacmanTimeEvaluation import makeOpponent
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy


def inspectCase(case, pacman, checkpoint):
    spec = (Maze1, Maze2)[case['mazeIndex']]()
    house = {(x*TILEWIDTH, y*TILEHEIGHT) for x,y in
             (spec.addOffset(i,j) for i,j in ((2,0),(0,2),(4,2),(0,3),(2,3),(4,3),(0,4),(4,4)))}
    env = PacmanEnvironment(EnvironmentConfig(mazeIndex=case['mazeIndex']))
    ghosts = makeOpponent('frozenLearned', case['ghostSeed'], checkpoint=checkpoint)
    pacman.reset()
    result = {**case, 'contrasts': []}
    try:
        observations, _ = env.reset(case['environmentSeed'])
        while True:
            state = observations['pacman'].state
            action = pacman.selectAction(observations['pacman'])
            moves = ghosts.selectActions(observations)
            eligible = [i for i, ghost in enumerate(state.agents[1:])
                        if ghost.position not in house and len(ghost.legalActions) >= 2]
            if 'frame' not in result and state.stepCount >= 30 and len(eligible) >= 2:
                result.update(frame=state.stepCount, lives=state.lives)
                branches = {}

                def follow(changes):
                    key = tuple(changes)
                    if key not in branches:
                        proposed = list(moves)
                        for i, alternate in changes:
                            proposed[i] = alternate
                        branches[key] = playBranch(env, pacman, ghosts, action, proposed)
                    return branches[key]

                baseline = follow(())
                result['baseline'] = baseline
                for i, j in combinations(eligible, 2):
                    left, right = state.agents[i+1], state.agents[j+1]
                    for a,b in product((m for m in left.legalActions if m != moves[i]),
                                       (m for m in right.legalActions if m != moves[j])):
                        singleA = follow(((i,a),))
                        singleB = follow(((j,b),))
                        both = follow(((i,a),(j,b)))
                        result['contrasts'].append({
                            'ghosts':[left.agentId,right.agentId], 'original':[moves[i].name,moves[j].name],
                            'alternate':[a.name,b.name], 'A':singleA,'B':singleB,'AB':both,
                            'beatsAllThree':all(cleanGain(x,both) for x in (baseline,singleA,singleB)),
                            'intactBeatsAllThree':all(cleanGain(x,baseline) for x in (singleA,singleB,both)),
                            'interactionFrames': (both['frames']-singleA['frames']-singleB['frames']+baseline['frames']
                                if all(x['event']=='escaped' for x in (baseline,singleA,singleB,both)) else None)})
            observations, _, done, timeout, info = env.step(action, moves)
            if (info.lifeLost or done or timeout) and 'baseline' in result and 'verified' not in result:
                expected = result['baseline']
                if (info.stepCount-result['frame'], 'capture' if info.lifeLost else info.outcome) != (
                        expected['frames'],expected['event']):
                    raise ValueError('Reference failed to reproduce the actual remaining life')
                result['verified'] = True
            if done or timeout:
                result['outcome'] = info.outcome
                return result
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    plan = read(ROOT/'Pivot/Runs/G1PositionPair18002/Plan.json')
    p0 = ROOT/plan['p0Checkpoint']
    checkpoint = ROOT/'Pivot/Runs/G1LongerTrainingSeed18002/Final.pt'
    checkHash(p0,plan['p0Sha256'])
    checkHash(checkpoint,plan['parentFinal'])
    pacman,_ = PacmanTimePolicy.loadCheckpoint(p0)
    torch.set_num_threads(1)
    cases = balancedCases(417527000,{r['environmentSeed'] for r in plan['developmentCases']})
    args.output.mkdir(parents=True,exist_ok=False)
    writeJson(args.output/'Plan.json',{'cases':cases,'p0':plan['p0Sha256'],'g1':plan['parentFinal'],
        'selection':'First frame after or at 30 with two ghosts outside the house having legal alternatives; all lives eligible. Enumerate every legal pair at that frame.',
        'criterion':'AB must produce a clean capture-free detour versus each of unchanged, A, and B. Record reverse contrast and additive interaction separately. Development example search only.'})
    games = []
    for case in cases:
        games.append(inspectCase(case,pacman,checkpoint))
        writeJson(args.output/'Games.json',games)
    checkHash(p0,plan['p0Sha256'])
    checkHash(checkpoint,plan['parentFinal'])


if __name__ == '__main__':
    main()
