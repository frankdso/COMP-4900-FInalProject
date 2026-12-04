

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from Pivot.CompareStreakPPO import evaluate
from Pivot.RunG1Pilot import ROOT, writeJson
from Pivot.RunG1PositionPair import PARENT, digest, read
from Source.Communication.GhostFeatures import getGhostActionFeatures
from Source.Environment.Action import ACTION_ORDER, Action
from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanEnvironment import GHOST_IDS, PacmanEnvironment
from Source.Policies.CommunicatingGhostTeam import CommunicatingGhostTeam
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy


def examples(path, pacman):
    result = read(path)
    case = result['case']
    env = PacmanEnvironment(EnvironmentConfig(mazeIndex=case['mazeIndex']))
    obs, _ = env.reset(case['environmentSeed'])
    pacman.reset()
    sequence = dict(result['junctionActions'])
    rows = []
    try:
        for frame in range(result['verifiedFrames']):
            legal = [obs[g].state.agents[i+1].legalActions for i, g in enumerate(GHOST_IDS)]
            actions = [Action(i) for i in sequence[frame]] if frame in sequence else [moves[0] for moves in legal]
            for name, moves, action in zip(GHOST_IDS, legal, actions, strict=True):
                if len(moves) > 1:
                    features, mask = getGhostActionFeatures(obs[name], (2, 2, 2, 2))
                    rows.append((features, mask, ACTION_ORDER.index(action)))
            obs, _, _, _, info = env.step(pacman.selectAction(obs['pacman']), actions)
        if info.captures != result['verifiedCaptures'] or info.outcome != result['verifiedOutcome']:
            raise ValueError('Search trajectory does not reproduce')
    finally:
        env.close()
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    plan = read(ROOT/'Pivot/Runs/G1PressureComparison/Plan.json')
    p0 = ROOT/plan['p0Checkpoint']
    if digest(p0) != plan['p0Sha256']:
        raise ValueError('P0 checksum differs')
    pacman, _ = PacmanTimePolicy.loadCheckpoint(p0)
    paths = [ROOT/f'Pivot/Runs/G1JunctionRestart{i}.json' for i in (3, 4)]
    rows = [row for path in paths for row in examples(path, pacman)]
    x, m, y = zip(*rows)
    x = torch.as_tensor(np.stack(x), dtype=torch.float32)
    m = torch.as_tensor(np.stack(m), dtype=torch.bool)
    y = torch.as_tensor(y)
    parent = PARENT/'Episode300.pt'
    team, _ = CommunicatingGhostTeam.loadCheckpoint(parent, seed=64001,
                                                   communicationMode='silent', deterministic=True)
    optim = torch.optim.Adam(team.actor.parameters(), lr=0.0005)
    cases = [read(path)['case'] for path in paths]
    writeJson(output/'Plan.json', {'examples': len(rows), 'p0Sha256': plan['p0Sha256'],
                                  'parentSha256': digest(parent), 'seed': 64001,
                                  'source': {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
                                  'demonstrations': cases, 'updates': 120, 'learningRate': 0.0005})
    history = []
    for _ in range(120):
        logits = team.actor(x).squeeze(-1).masked_fill(~m, -1e9)
        loss = functional.cross_entropy(logits, y)
        if not torch.isfinite(loss):
            raise ArithmeticError('Nonfinite imitation loss')
        optim.zero_grad()
        loss.backward()
        optim.step()
        history.append({'loss': loss.item(), 'agreement': (logits.argmax(-1) == y).float().mean().item()})
    checkpoint = output/'Imitation.pt'
    team.saveCheckpoint(checkpoint, {'searchAssisted': True, 'silent': True, 'p0Sha256': plan['p0Sha256']})
    writeJson(output/'Training.json', {'history': history, 'checkpointSha256': digest(checkpoint)})
    evaluate(plan['development'], p0, checkpoint, output)
    if digest(p0) != plan['p0Sha256']:
        raise ValueError('P0 checksum differs after evaluation')


if __name__ == '__main__':
    main()
