

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from Pivot.RepeatCorridorStandOff import RELEASES
from Pivot.RunG1CapturePilot import counts
from Pivot.RunG1Pilot import ROOT, PilotLimit, writeJson
from Pivot.RunG1PositionPair import digest, read
from Pivot.TrainTacticalGhosts import episode
from Source.Policies.CommunicatingGhostTeam import CommunicatingGhostTeam
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy


def searchWorker(output, plan, candidate):
    torch.set_num_threads(1)
    parent = ROOT/plan['parent']
    p0 = ROOT/plan['p0']
    if digest(parent)!=plan['parentSha256'] or digest(p0)!=plan['p0Sha256']:
        raise ValueError('Frozen input changed')
    team, _ = CommunicatingGhostTeam.loadCheckpoint(parent, communicationMode='silent')
    with torch.no_grad():
        team.actor[-1].weight.add_(torch.tensor(plan['candidates'][candidate]).view_as(team.actor[-1].weight))
    model = output/f'Candidate{candidate}.pt'
    team.saveCheckpoint(model, {'communicationEnabled': False, 'parentSha256': plan['parentSha256'],
                                'trainingMethod': 'terminal-outcome parameter search', 'candidate': candidate})
    pacman, _ = PacmanTimePolicy.loadCheckpoint(p0)
    started = time.monotonic()
    rows = []
    def check():
        if time.monotonic()-started > 90:
            raise PilotLimit('search_evaluation_limit')
    for case in plan['training']:
        team.actionRng = np.random.default_rng(case['ghostSeed'])
        rows.append(episode(case, pacman, team, check=check, ghostReleaseSeconds=RELEASES[case['release']]))
        writeJson(output/f'Candidate{candidate}Cases.json', rows)
    summary = {**counts(rows), 'captures': sum(r['captures'] for r in rows), 'candidate': candidate,
               'checkpoint': model.name, 'sha256': digest(model)}
    writeJson(output/f'Candidate{candidate}Summary.json', summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pursuit', type=Path, default=Path('Pivot/Runs/G1PursuitLearning'))
    parser.add_argument('--candidate', type=int)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.candidate is not None:
        searchWorker(output, read(output/'Plan.json'), args.candidate)
        return
    plan = read(args.pursuit/'Plan.json')
    rng = np.random.default_rng(19032)
    perturb = rng.normal(0, 0.22, (3, 64))
    candidates = np.concatenate((np.zeros((1, 64)), perturb, -perturb))
    output.mkdir(parents=True, exist_ok=False)
    plan['training'] = plan['training'][::2]
    plan['candidates'] = candidates.tolist()
    plan['selection'] = 'Wins, then captures, then lower candidate index on the fourteen training cases'
    writeJson(output/'Plan.json', plan)

    def launch(index):
        subprocess.run([sys.executable, '-m', 'Pivot.SearchG1Actor', '--output', str(output),
                        '--candidate', str(index)], cwd=ROOT, check=True, timeout=100)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(launch, range(len(candidates))))
    results = [read(output/f'Candidate{i}Summary.json') for i in range(len(candidates))]
    winner = max(results, key=lambda r: (r['wins'], r['captures'], -r['candidate']))
    writeJson(output/'Summary.json', {'tests': results, 'selected': winner})


if __name__ == '__main__':
    main()
