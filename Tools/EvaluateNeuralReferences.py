"""Matched simple references for the frozen communication experiment opponent."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import zipfile
from Source.Evaluation.NeuralEvaluation import runNeuralEpisode
from Source.Evaluation.ReplicationAnalysis import summarizeBehavior
from Source.Policies.PlanningDQNPacmanPolicy import loadEscapingPacman
from Source.Policies.RandomGhostPolicy import RandomGhostPolicy
from Source.Policies.PursuitGhostPolicy import PursuitGhostPolicy
from Tools.RunBaselineEvaluation import getSourceHashes
from Tools.RunGhostReplication import writeJson


def evaluateReference(name, pacmanCheckpoint, suite, maxSteps):
    rows = []
    for case in suite:
        pacman, _ = loadEscapingPacman(pacmanCheckpoint)
        ghosts = PursuitGhostPolicy() if name == 'pursuit' else RandomGhostPolicy(case['ghostSeed'])
        rows.append(runNeuralEpisode({**case, 'matchup': name}, pacman, ghosts, maxSteps=maxSteps))
    print(f'{name} reference complete', flush=True)
    return {'summary': summarizeBehavior(rows), 'episodes': rows}


def main():
    experiment = Path('Artifacts/CommunicatingGhosts')
    output = Path('Artifacts/NeuralReferences')
    plan = json.loads((experiment / 'Plan.json').read_text(encoding='utf-8'))
    sources = getSourceHashes()
    maxSteps = plan['configs'][0]['maxEpisodeSteps']
    writeJson(output / 'Plan.json', {'sourceHashes': sources, 'communicationPlan': (experiment / 'Plan.json').as_posix(),
              'pacmanCheckpoint': plan['pacmanCheckpoint'], 'pacmanHash': plan['pacmanHash'],
              'suite': plan['suite'], 'maxEpisodeSteps': maxSteps,
              'purpose': 'Additional matched simple references, no training, opponent or checkpoint selection'})
    with zipfile.ZipFile(output / 'ExperimentSource.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sources:
            archive.write(path, path)
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs = {name: pool.submit(evaluateReference, name, plan['pacmanCheckpoint'], plan['suite'], maxSteps)
                for name in ('solo', 'random', 'pursuit')}
        results = {name: job.result() for name, job in jobs.items()}
    if hashlib.sha256(Path(plan['pacmanCheckpoint']).read_bytes()).hexdigest() != plan['pacmanHash']:
        raise RuntimeError('Frozen opponent changed')
    for path, digest in sources.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'Reference source changed: {path}')
    writeJson(output / 'Report.json', {'sourceHashes': sources, 'pacmanHash': plan['pacmanHash'], 'results': results,
              'limitations': ['Solo is descriptive, not matched team-score comparison', 'Two layouts/seven exit pairs']})
    print({name: result['summary']['meanTeamScoreSeconds'] for name, result in results.items()}, flush=True)


if __name__ == '__main__':
    main()
