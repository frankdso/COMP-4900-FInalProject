"""Train/evaluate communication and matched no-message controls against frozen DQN."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
import multiprocessing
from pathlib import Path
import statistics
from Source.Evaluation.BaselineEvaluation import buildEpisodeSuite
from Source.Evaluation.NeuralEvaluation import runNeuralEpisode
from Source.Evaluation.ReplicationAnalysis import summarizeBehavior, comparePolicies
from Source.Policies.PlanningDQNPacmanPolicy import loadEscapingPacman
from Source.Policies.CommunicatingGhostTeam import CommunicatingGhostTeam
from Source.Policies.CoordinatedGhostTeam import CoordinatedGhostTeam
from Source.Policies.LearnedGhostPolicy import LearnedGhostPolicy
from Source.Training.CommunicationPPOTrainer import CommunicationPPOTrainer, CommunicationPPOConfig
from Tools.RunBaselineEvaluation import getSourceHashes
from Tools.RunGhostReplication import writeJson


def trainVariant(configData, pacmanCheckpoint, outputPath):
    config = CommunicationPPOConfig(**configData)
    trainer = CommunicationPPOTrainer(config, pacmanCheckpoint)
    output = Path(outputPath)
    def progress(current, phase):
        if phase == 'warmStart':
            current.saveCheckpoint(output / 'WarmStartGhosts.pt')
            print(f'ghost seed{config.seed} comm{config.communication}: warm start complete', flush=True)
        else:
            recent = current.history[-100:]
            print(f'ghost seed{config.seed} comm{config.communication}: {len(current.history)}/{config.episodes}, '
                  f'credit {statistics.mean(row["teamScoreSeconds"] for row in recent):.2f}s, '
                  f'captures {statistics.mean(row["captures"] for row in recent):.2f}', flush=True)
        current.saveCheckpoint(output / 'LatestGhosts.pt')
        writeJson(output / 'Progress.json', {'phase': phase, 'episodes': current.history})
    trainer.train(progress)
    trainer.saveCheckpoint(output / 'FinalGhosts.pt')
    writeJson(output / 'Training.json', {'config': configData, 'pacmanHash': trainer.pacmanHash,
                                        'demonstrations': trainer.demonstrationHistory, 'episodes': trainer.history})
    return str(output / 'FinalGhosts.pt')


def evaluateVariant(name, checkpoint, pacmanCheckpoint, suite, maxSteps, outputPath):
    rows = []
    pacmanHash = hashlib.sha256(Path(pacmanCheckpoint).read_bytes()).hexdigest()
    for case in suite:
        pacman, _ = loadEscapingPacman(pacmanCheckpoint)
        if name == 'teacher':
            ghosts = CoordinatedGhostTeam()
        elif name == 'legacy':
            ghosts, _ = LearnedGhostPolicy.loadCheckpoint(Path('Artifacts/GhostLearningSpike/FinalGhostPolicy.json'), case['ghostSeed'])
        else:
            mode = 'silent' if name in ('muted', 'noCommunication') else ('shuffled' if name == 'shuffled' else 'normal')
            ghosts, metadata = CommunicatingGhostTeam.loadCheckpoint(checkpoint, case['ghostSeed'], mode)
            if metadata['pacmanCheckpointHash'] != pacmanHash:
                raise RuntimeError('Ghost opponent checkpoint mismatch')
        rows.append(runNeuralEpisode(case, pacman, ghosts, maxSteps=maxSteps))
    result = {'name': name, 'summary': summarizeBehavior(rows), 'episodes': rows,
              'meanBothExitsNearbyGhostSeconds': statistics.mean(row['bothExitsNearbyGhostSeconds'] for row in rows)}
    writeJson(Path(outputPath), result)
    print(f'communication evaluation {name} complete', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pacman', type=Path, default=Path('Artifacts/PlanningPacman/FinalPacman.pt'))
    parser.add_argument('--episodes', type=int, default=1000)
    parser.add_argument('--eval-episodes', type=int, default=200)
    parser.add_argument('--seeds', type=int, nargs='+', default=[12000, 12001])
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--max-steps', type=int, default=1800)
    parser.add_argument('--demo-episodes', type=int, default=20)
    parser.add_argument('--demo-updates', type=int, default=500)
    parser.add_argument('--allow-unqualified', action='store_true', help='Debug only: record that opponent gates have not passed')
    parser.add_argument('--output', type=Path, default=Path('Artifacts/CommunicatingGhosts'))
    args = parser.parse_args()
    if args.eval_episodes < 2 or args.workers < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Invalid evaluation, worker or seed settings')
    sourceHashes = getSourceHashes()
    pacmanHash = hashlib.sha256(args.pacman.read_bytes()).hexdigest()
    reportPath = args.pacman.parent / 'Report.json'
    opponentAccepted = False
    if reportPath.exists():
        qualification = json.loads(reportPath.read_text(encoding='utf-8'))
        opponentAccepted = qualification.get('evaluation', {}).get('accepted', False) and qualification.get('checkpointHash') == pacmanHash
    if not opponentAccepted and not args.allow_unqualified:
        parser.error('Pac-Man must pass the recorded qualification gates; use --allow-unqualified only for a labeled debug run')
    suite = buildEpisodeSuite(args.eval_episodes, 120000)
    configs = {(seed, communication): CommunicationPPOConfig(seed=seed, episodes=args.episodes, communication=communication,
               maxEpisodeSteps=args.max_steps, demonstrationEpisodes=args.demo_episodes, demonstrationUpdates=args.demo_updates)
               for seed in args.seeds for communication in (True, False)}
    writeJson(args.output / 'Plan.json', {'configs': [asdict(config) for config in configs.values()],
        'pacmanCheckpoint': args.pacman.as_posix(), 'pacmanHash': pacmanHash, 'opponentAccepted': opponentAccepted,
        'sourceHashes': sourceHashes, 'suite': suite,
        'evaluationModes': ['normal', 'muted', 'shuffled', 'noCommunication', 'teacher', 'legacy'],
        'communication': 'Three supervised-meaning intent symbols, simultaneous broadcasts every15 steps',
        'claims': 'Demonstration-assisted PPO; not emergent language, RIAL or DIAL; no guaranteed coordination'})
    checkpoints = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs = {key: pool.submit(trainVariant, asdict(config), str(args.pacman),
                  str(args.output / f'Seed{key[0]}' / ('Communication' if key[1] else 'NoCommunication')))
                for key, config in configs.items()}
        for key, job in jobs.items():
            checkpoints[key] = job.result()
            history = json.loads((Path(checkpoints[key]).parent / 'Training.json').read_text(encoding='utf-8'))
            trainingSeeds = {row['seed'] for row in history['episodes'] + history['demonstrations']}
            if trainingSeeds.intersection(case['environmentSeed'] for case in suite):
                raise RuntimeError('Ghost training/evaluation reset seeds overlap')
        evalJobs = {}
        for seed in args.seeds:
            for name in ('normal', 'muted', 'shuffled', 'noCommunication'):
                checkpoint = checkpoints[(seed, name != 'noCommunication')]
                evalJobs[(seed, name)] = pool.submit(evaluateVariant, name, checkpoint, str(args.pacman), suite,
                    args.max_steps, str(args.output / f'Seed{seed}' / f'Evaluation{name.title()}.json'))
        for name in ('teacher', 'legacy'):
            evalJobs[(0, name)] = pool.submit(evaluateVariant, name, None, str(args.pacman), suite,
                args.max_steps, str(args.output / f'Evaluation{name.title()}.json'))
        results = {key: job.result() for key, job in evalJobs.items()}
    for path, digest in sourceHashes.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'Ghost experiment source changed: {path}')
    if hashlib.sha256(args.pacman.read_bytes()).hexdigest() != pacmanHash:
        raise RuntimeError('Opponent changed during experiment')
    comparisons = {}
    for seed in args.seeds:
        normal = results[(seed, 'normal')]['episodes']
        comparisons[str(seed)] = {name: comparePolicies(results[(seed, name)]['episodes'], normal)
                                 for name in ('muted', 'shuffled', 'noCommunication')}
    writeJson(args.output / 'Report.json', {'pacmanHash': pacmanHash, 'sourceHashes': sourceHashes,
        'results': {f'{key[0]}-{key[1]}': value for key, value in results.items()}, 'comparisons': comparisons,
        'limitations': ['Two mazes', 'Two training seeds', 'Semantic messages and planner demonstrations provided',
                       'Full-state actors; no private perception', 'Nearby exit coverage is not proof of blocking']})
    print(comparisons, flush=True)


if __name__ == '__main__':
    main()
