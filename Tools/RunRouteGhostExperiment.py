"""Matched-budget route-feature experiment against frozen Pac-Man."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import multiprocessing
from pathlib import Path
import numpy as np

from Source.Evaluation.BaselineEvaluation import buildEpisodeSuite, runEpisode
from Source.Evaluation.ReplicationAnalysis import comparePolicies, summarizeBehavior
from Source.Policies.LearnedGhostPolicy import LearnedGhostPolicy
from Source.Policies.RouteGhostPolicy import RouteGhostPolicy
from Source.Training.GhostTrainer import GhostTrainer, GhostTrainingConfig, getPacmanHash
from Tools.RunBaselineEvaluation import getSourceHashes
from Tools.RunGhostReplication import writeJson


def runSeed(seed, episodes, suite, directory):
    output = Path(directory) / f'Seed{seed}'
    config = GhostTrainingConfig(seed=seed, episodes=episodes)
    trained = {}
    for name, policyType in (('original', LearnedGhostPolicy), ('route', RouteGhostPolicy)):
        trainer = GhostTrainer(config, policyType(seed))
        trainer.saveCheckpoint(output / name / 'InitialGhostPolicy.json')
        def progress(rows):
            print(f'{seed} {name} training {len(rows)}/{episodes}', flush=True)
            trainer.saveCheckpoint(output / name / 'LatestGhostPolicy.json')
            writeJson(output / name / 'Progress.json', {'completed': len(rows), 'episodes': rows})
        rows = trainer.train(progress)
        trainer.saveCheckpoint(output / name / 'FinalGhostPolicy.json')
        writeJson(output / name / 'Training.json', {'config': asdict(config), 'episodes': rows})
        if {row['seed'] for row in rows}.intersection(case['environmentSeed'] for case in suite):
            raise RuntimeError('Training and evaluation reset seeds overlap')
        trained[name] = trainer.policy.weights.copy()
    directionWeights = np.zeros(len(LearnedGhostPolicy.FEATURE_NAMES))
    for name in ('up', 'down', 'left', 'right'):
        index = LearnedGhostPolicy.FEATURE_NAMES.index(name)
        directionWeights[index] = trained['route'][index]
    trained['directionOnly'] = directionWeights
    evaluations = {}
    for name, weights in trained.items():
        policyType = RouteGhostPolicy if name == 'route' else LearnedGhostPolicy
        rows = [runEpisode(case, 'learned', config.maxEpisodeSteps,
                           policyType(case['ghostSeed'], weights), recordBehavior=True) for case in suite]
        evaluations[name] = rows
        writeJson(output / f'Evaluation{name.title()}.json', {'episodes': rows, 'summary': summarizeBehavior(rows)})
        print(f'{seed} {name} evaluation complete', flush=True)
    return {'seed': seed, 'summaries': {name: summarizeBehavior(rows) for name, rows in evaluations.items()},
            'routeVsOriginal': comparePolicies(evaluations['original'], evaluations['route']),
            'routeVsDirectionOnly': comparePolicies(evaluations['directionOnly'], evaluations['route'])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=1000)
    parser.add_argument('--eval-episodes', type=int, default=200)
    parser.add_argument('--seeds', type=int, nargs='+', default=[8000, 8001])
    parser.add_argument('--eval-seed', type=int, default=80000)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--output', type=Path, default=Path('Artifacts/RouteGhostExperiment'))
    args = parser.parse_args()
    if args.episodes < 1 or args.eval_episodes < 2 or args.workers < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Use positive counts, at least two evaluation cases and distinct training seeds')
    suite = buildEpisodeSuite(args.eval_episodes, args.eval_seed)
    sources = getSourceHashes()
    pacmanHash = getPacmanHash()
    writeJson(args.output / 'Plan.json', {'episodes': args.episodes, 'trainingSeeds': args.seeds,
        'suite': suite, 'sourceHashes': sources, 'pacmanHash': pacmanHash,
        'protocol': 'Same training budgets, original reward unchanged, final checkpoints only',
        'ablation': 'Zero route model weights except up/down/left/right; no retraining',
        'limitations': ['Two training seeds', 'Existing two mazes', 'No proof of coordination']})
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs = [pool.submit(runSeed, seed, args.episodes, suite, str(args.output)) for seed in args.seeds]
        results = [job.result() for job in jobs]
    if sources != getSourceHashes() or pacmanHash != getPacmanHash():
        raise RuntimeError('Experiment source changed during run')
    writeJson(args.output / 'Report.json', {'results': results, 'sourceHashes': sources, 'pacmanHash': pacmanHash})
    print(json.dumps([{key: row[key] for key in ('seed', 'routeVsOriginal', 'routeVsDirectionOnly')} for row in results], indent=2))


if __name__ == '__main__':
    main()
