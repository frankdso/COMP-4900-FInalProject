"""Train an exit-task DQN and report fixed, separate-seed qualification gates."""
import argparse
from dataclasses import asdict
import hashlib
from pathlib import Path
import statistics
from Source.Evaluation.BaselineEvaluation import buildEpisodeSuite
from Source.Evaluation.NeuralEvaluation import runNeuralEpisode, checkPacmanAcceptance
from Source.Evaluation.ReplicationAnalysis import summarizeBehavior
from Source.Policies.DQNPacmanPolicy import DQNPacmanPolicy
from Source.Policies.RandomGhostPolicy import RandomGhostPolicy
from Source.Policies.PursuitGhostPolicy import PursuitGhostPolicy
from Source.Training.PacmanDQNTrainer import PacmanDQNTrainer, PacmanDQNConfig
from Tools.RunBaselineEvaluation import getSourceHashes
from Tools.RunGhostReplication import writeJson


def evaluatePacman(checkpoint, episodes, suiteSeed):
    suite = buildEpisodeSuite(episodes, suiteSeed)
    summaries = {}
    rows = []
    for matchup in ('solo', 'random', 'pursuit'):
        selected = []
        for case in suite:
            policy, _ = DQNPacmanPolicy.loadCheckpoint(checkpoint)
            ghosts = PursuitGhostPolicy() if matchup == 'pursuit' else RandomGhostPolicy(case['ghostSeed'])
            result = runNeuralEpisode({**case, 'matchup': matchup}, policy, ghosts)
            selected.append(result)
            rows.append(result)
        summaries[matchup] = summarizeBehavior(selected)
        print(f'Pac-Man qualification {matchup}: {summaries[matchup]["escapes"]}/{episodes}', flush=True)
    gates = checkPacmanAcceptance(summaries)
    return {'summaries': summaries, 'gates': gates, 'accepted': all(gates.values()), 'suite': suite, 'episodes': rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=1500)
    parser.add_argument('--demonstrations', type=int, default=100)
    parser.add_argument('--demonstration-updates', type=int, default=1500)
    parser.add_argument('--eval-episodes', type=int, default=100)
    parser.add_argument('--seed', type=int, default=10000)
    parser.add_argument('--output', type=Path, default=Path('Artifacts/PacmanDQNJunction'))
    args = parser.parse_args()
    config = PacmanDQNConfig(seed=args.seed, episodes=args.episodes, demonstrationEpisodes=args.demonstrations,
                              demonstrationUpdates=args.demonstration_updates)
    sources = {path: digest for path, digest in getSourceHashes().items()
               if path.startswith(('Game/', 'Source/Environment/')) or path in (
                   'Source/Policies/DQNPacmanPolicy.py', 'Source/Policies/HeuristicPacmanPolicy.py',
                   'Source/Policies/RandomGhostPolicy.py', 'Source/Policies/PursuitGhostPolicy.py',
                   'Source/Policies/RouteGhostPolicy.py', 'Source/Policies/LearnedGhostPolicy.py',
                   'Source/Training/PacmanDQNTrainer.py', 'Source/Evaluation/NeuralEvaluation.py',
                   'Source/Evaluation/BehaviorMetrics.py', 'Source/Evaluation/ReplicationAnalysis.py',
                   'Source/Evaluation/BaselineEvaluation.py', 'Tools/TrainPacmanDQN.py',
                   'Tools/RunBaselineEvaluation.py', 'Tools/RunGhostReplication.py')}
    writeJson(args.output / 'Plan.json', {'config': asdict(config), 'sourceHashes': sources,
        'qualificationSeed': 110000, 'qualificationEpisodesPerMatchup': args.eval_episodes,
        'gates': ['solo100%/<=6s', 'random>=98%/<=0.5 captures', 'pursuit>=98%/<=0.5 captures'],
        'selection': 'Final prescribed checkpoint, demonstration-assisted; no best intermediate selection'})
    trainer = PacmanDQNTrainer(config)
    def progress(current):
        rows = current.history[-100:]
        print(f'Pac-Man {current.history[-1]["phase"]} {current.history[-1]["episode"]+1}: '
              f'escapes {sum(row["outcome"]=="escaped" for row in rows)}/{len(rows)}, '
              f'captures {statistics.mean(row["captures"] for row in rows):.2f}', flush=True)
        current.saveCheckpoint(args.output / 'LatestPacman.pt')
        if current.history[-1]['phase'] == 'demonstration':
            current.saveCheckpoint(args.output / 'DemonstrationPacman.pt')
        writeJson(args.output / 'Progress.json', {'config': asdict(config), 'episodes': current.history})
    training = trainer.train(progress)
    checkpoint = args.output / 'FinalPacman.pt'
    trainer.saveCheckpoint(checkpoint)
    evaluation = evaluatePacman(checkpoint, args.eval_episodes, 110000)
    if {row['seed'] for row in training}.intersection(case['environmentSeed'] for case in evaluation['suite']):
        raise RuntimeError('Training/evaluation reset overlap')
    # Existing sources are immutable; new later-stage files may be added concurrently.
    for path, digest in sources.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'Pac-Man experiment source changed: {path}')
    writeJson(args.output / 'Report.json', {'config': asdict(config), 'sourceHashes': sources,
        'checkpointHash': hashlib.sha256(checkpoint.read_bytes()).hexdigest(), 'training': training, 'evaluation': evaluation})
    print('Pac-Man accepted:', evaluation['accepted'], evaluation['gates'], flush=True)


if __name__ == '__main__':
    main()
