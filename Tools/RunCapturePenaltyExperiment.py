"""Matched terminal capture-cost comparison, preserving zero-cost Baseline v1."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
import multiprocessing
from pathlib import Path

from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanEnvironment import PacmanEnvironment, GHOST_IDS
from Source.Evaluation.BaselineEvaluation import buildEpisodeSuite
from Source.Evaluation.BehaviorMetrics import BehaviorMetrics
from Source.Evaluation.ReplicationAnalysis import summarizeBehavior, comparePolicies
from Source.Policies.HeuristicPacmanPolicy import HeuristicPacmanPolicy
from Source.Policies.LearnedGhostPolicy import LearnedGhostPolicy
from Source.Training.GhostTrainer import GhostTrainer, GhostTrainingConfig
from Tools.RunGhostReplication import writeJson


def runPenalty(seed, penalty, episodes, suite, directory):
    output = Path(directory) / f'Seed{seed}' / f'Penalty{penalty:g}'
    config = GhostTrainingConfig(episodes=episodes, seed=seed, ghostCapturePenaltySeconds=penalty)
    trainer = GhostTrainer(config)
    trainer.saveCheckpoint(output / 'InitialGhostPolicy.json')
    def progress(rows):
        print(f'capture experiment seed{seed} penalty{penalty:g}: {len(rows)}/{episodes}', flush=True)
        trainer.saveCheckpoint(output / 'LatestGhostPolicy.json')
        writeJson(output / 'Progress.json', {'episodes': rows})
    training = trainer.train(progress)
    trainer.saveCheckpoint(output / 'FinalGhostPolicy.json')
    writeJson(output / 'Training.json', {'config': asdict(config), 'episodes': training})
    if {row['seed'] for row in training}.intersection(case['environmentSeed'] for case in suite):
        raise RuntimeError('Training/evaluation seed overlap')
    rows = []
    for case in suite:
        # Both trained policies evaluated using the same two-second capture cost.
        environmentConfig = EnvironmentConfig(mazeIndex=case['mazeIndex'], ghostCapturePenaltySeconds=2.0)
        environment = PacmanEnvironment(environmentConfig)
        policy = LearnedGhostPolicy(case['ghostSeed'], trainer.policy.weights)
        pacman = HeuristicPacmanPolicy()
        metrics = BehaviorMetrics()
        try:
            observations, _ = environment.reset(case['environmentSeed'])
            while True:
                action = pacman.selectAction(observations['pacman'])
                metrics.recordAction(observations['pacman'], action, environmentConfig.speedPixelsPerSecond * environmentConfig.stepSeconds)
                observations, rewards, terminated, truncated, info = environment.step(action,
                    [policy.selectAction(observations[name]) for name in GHOST_IDS])
                if info.captures == 0:
                    metrics.captureFreeSteps += 1
                if terminated or truncated:
                    break
            row = {**case, 'matchup': 'learned', 'config': asdict(environmentConfig), **asdict(info),
                   'returns': rewards, 'behavior': asdict(metrics), 'exits': environment.getGlobalState().exits}
            rows.append(row)
        finally:
            environment.close()
    result = {'seed': seed, 'trainingPenaltySeconds': penalty, 'summary': summarizeBehavior(rows), 'episodes': rows}
    writeJson(output / 'Evaluation.json', result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=1000)
    parser.add_argument('--eval-episodes', type=int, default=200)
    parser.add_argument('--seeds', nargs='+', type=int, default=[9000, 9001])
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--output', type=Path, default=Path('Artifacts/CapturePenaltyExperiment'))
    args = parser.parse_args()
    if args.episodes < 1 or args.eval_episodes < 2 or args.workers < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Invalid episode, worker or seed settings')
    suite = buildEpisodeSuite(args.eval_episodes, 90000)
    # Freeze files used by this experiment; unrelated later-stage modules may be added.
    paths = [path for directory in ('Game', 'Source/Environment', 'Source/Policies')
             for path in Path(directory).rglob('*') if path.suffix in ('.py', '.txt')]
    paths += [Path(name) for name in ('Source/Training/GhostTrainer.py',
              'Source/Evaluation/BaselineEvaluation.py', 'Source/Evaluation/BehaviorMetrics.py',
              'Source/Evaluation/ReplicationAnalysis.py', 'Tools/RunCapturePenaltyExperiment.py')]
    hashes = {path.as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    writeJson(args.output / 'Plan.json', {'seeds': args.seeds, 'episodes': args.episodes, 'suite': suite,
        'penalties': [0.0, 2.0], 'evaluationPenaltySeconds': 2.0, 'sourceHashes': hashes,
        'selection': 'Final checkpoints; no best seed; existing reward default remains zero'})
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs = [pool.submit(runPenalty, seed, penalty, args.episodes, suite, str(args.output))
                for seed in args.seeds for penalty in (0.0, 2.0)]
        results = [job.result() for job in jobs]
    for path, digest in hashes.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'Experiment source changed: {path}')
    comparisons = {}
    for seed in args.seeds:
        variants = {row['trainingPenaltySeconds']: row for row in results if row['seed'] == seed}
        comparisons[str(seed)] = comparePolicies(variants[0.0]['episodes'], variants[2.0]['episodes'])
    writeJson(args.output / 'Report.json', {'results': results, 'comparisons': comparisons, 'sourceHashes': hashes})
    print(json.dumps(comparisons, indent=2))


if __name__ == '__main__':
    main()
