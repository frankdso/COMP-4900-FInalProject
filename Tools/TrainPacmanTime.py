"""Local training with preserved baselines, versioned artifacts and development evaluation."""
import argparse
from dataclasses import asdict
import hashlib
import json
import logging
from pathlib import Path
import platform
import subprocess
import time
import zipfile
import torch

from Source.Evaluation.BaselineEvaluation import buildEpisodeSuite
from Source.Evaluation.PacmanTimeEvaluation import OPPONENTS, runTimeEpisode, summarizeTimeEpisodes
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy
from Source.Training.PacmanTimeTrainer import PacmanTimeConfig, PacmanTimeTrainer
from Tools.RunBaselineEvaluation import getSourceHashes

LOGGER = logging.getLogger(__name__)


def writeJson(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2))


def verifyPreserved(paths: dict) -> None:
    for name, digest in paths.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'Preserved baseline/ghost changed: {name}')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=500)
    parser.add_argument('--demonstrations', type=int, default=24)
    parser.add_argument('--warm-start-updates', type=int, default=500)
    parser.add_argument('--seed', type=int, default=21000)
    parser.add_argument('--eval-episodes', type=int, default=14)
    parser.add_argument('--eval-seed', type=int, default=80000000)
    parser.add_argument('--max-steps', type=int, default=3600)
    parser.add_argument('--checkpoint-every', type=int, default=50)
    parser.add_argument('--opponents', nargs='+', choices=OPPONENTS, default=list(OPPONENTS))
    parser.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='cpu')
    parser.add_argument('--learning-rate', type=float, default=0.00005)
    parser.add_argument('--navigation-demonstrations', type=int, default=0,
                        help='Balanced solo teacher episodes before mixed demonstrations')
    parser.add_argument('--navigation-warm-start-updates', type=int, default=0)
    parser.add_argument('--navigation-episodes', type=int, default=0,
                        help='Initial solo RL episodes within the total training budget')
    parser.add_argument('--navigation-imitation-weight', type=float, default=0.0,
                        help='Persistent rehearsal weight for successful solo demonstrations')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', type=Path, help='Trusted local .Training.pt; same prescribed config/budget')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output directory exists; choose a new run directory')
    if 1000000 <= args.eval_seed < 4000000:
        parser.error('Evaluation seeds must be outside training seed ranges')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is not available')
    if args.device == 'mps' and not torch.backends.mps.is_available():
        parser.error('MPS is not available')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    config = PacmanTimeConfig(seed=args.seed, episodes=args.episodes, demonstrationEpisodes=args.demonstrations,
                              warmStartUpdates=args.warm_start_updates, maxEpisodeSteps=args.max_steps,
                              checkpointEveryEpisodes=args.checkpoint_every, device=args.device,
                              learningRate=args.learning_rate, opponents=tuple(args.opponents),
                              navigationDemonstrationEpisodes=args.navigation_demonstrations,
                              navigationWarmStartUpdates=args.navigation_warm_start_updates,
                              navigationTrainingEpisodes=args.navigation_episodes,
                              navigationImitationWeight=args.navigation_imitation_weight)
    trainer = PacmanTimeTrainer.loadTrainingState(args.resume) if args.resume else PacmanTimeTrainer(config)
    config = trainer.config
    args.output.mkdir(parents=True)
    preservedPath = Path('Artifacts/PacmanTimeBaseline/PreservedHashes.json')
    preserved = json.loads(preservedPath.read_text())
    verifyPreserved(preserved)
    sources = getSourceHashes()
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], text=True, capture_output=True, check=True).stdout.strip()
    plan = {'config': asdict(config), 'gitCommit': commit, 'workingTreeSources': sources,
            'runtime': {'python': platform.python_version(), 'platform': platform.platform(), 'torch': str(torch.__version__)},
            'evaluationSeed': args.eval_seed, 'evaluationCasesPerOpponent': args.eval_episodes,
            'selection': 'Prescribed final checkpoint; interim evaluations are development only',
            'resume': str(args.resume) if args.resume else None, 'preservedHashes': preserved,
            'objective': 'Success -elapsed seconds; failure -2*horizon; no capture penalty; gamma1',
            'control': 'All movement decisions learned; no fixed safety override; 3-step interval with node/capture interruption',
            'curriculum': {'navigationEpisodes': config.navigationTrainingEpisodes,
                           'mixedEpisodes': config.episodes - config.navigationTrainingEpisodes,
                           'hardCaseFraction': config.curriculumFraction,
                           'hardCaseCapacity': 64,
                           'navigationImitationWeight': config.navigationImitationWeight,
                           'navigationDemonstrations': config.navigationDemonstrationEpisodes}}
    writeJson(args.output / 'Plan.json', plan)
    with zipfile.ZipFile(args.output / 'ExperimentSource.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for name in sources:
            archive.write(name, name)
        archive.write('requirements.txt')
    suite = buildEpisodeSuite(args.eval_episodes, args.eval_seed)
    evaluations = []
    started = time.monotonic()

    def progress(current: PacmanTimeTrainer) -> None:
        verifyPreserved(preserved)
        checkpoint = args.output / f'PacmanEpisode{current.completedEpisodes:06d}.pt'
        current.saveCheckpoint(checkpoint)
        current.saveTrainingState(checkpoint.with_suffix('.Training.pt'))
        writeJson(args.output / 'Progress.json', {'history': current.history, 'steps': current.steps,
                  'updates': current.updates, 'elapsedWallSeconds': time.monotonic() - started})
        torchState = torch.get_rng_state()
        results = []
        summaries = {}
        for opponent in config.opponents:
            policy = PacmanTimePolicy.loadCheckpoint(checkpoint)[0]
            selected = [{'policy': 'learned', **runTimeEpisode(case, policy, opponent, config.maxEpisodeSteps)} for case in suite]
            results.extend(selected)
            summaries[opponent] = summarizeTimeEpisodes(selected)
            summary = summaries[opponent]
            LOGGER.info('DEVELOPMENT episode=%d opponent=%s escapes=%d/%d meanEscapeSeconds=%s objective=%.3f',
                        current.completedEpisodes, opponent, summary['escapes'], summary['episodes'],
                        summary['meanSuccessfulEscapeSeconds'], summary['meanObjectiveSeconds'])
        torch.set_rng_state(torchState)
        evaluation = {'trainingEpisodes': current.completedEpisodes, 'checkpoint': checkpoint.as_posix(),
                      'checkpointHash': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                      'purpose': 'development', 'summaries': summaries, 'episodes': results}
        evaluations.append(evaluation)
        writeJson(args.output / f'Development{current.completedEpisodes:06d}.json', evaluation)
        writeJson(args.output / 'Status.json', {'status': 'running', 'completedEpisodes': current.completedEpisodes,
                  'steps': current.steps, 'updates': current.updates, 'elapsedWallSeconds': time.monotonic() - started,
                  'simulationStepsPerWallSecond': current.steps / max(1, time.monotonic() - started),
                  'checkpoint': checkpoint.as_posix(), 'lastDevelopmentEvaluation': summaries})

    writeJson(args.output / 'Status.json', {'status': 'running', 'completedEpisodes': trainer.completedEpisodes})
    try:
        trainer.train(progress)
    except BaseException:
        trainer.saveCheckpoint(args.output / 'InterruptedPacman.pt')
        trainer.saveTrainingState(args.output / 'InterruptedPacman.Training.pt')
        writeJson(args.output / 'Status.json', {'status': 'interrupted', 'completedEpisodes': trainer.completedEpisodes,
                                              'steps': trainer.steps, 'updates': trainer.updates})
        raise
    verifyPreserved(preserved)
    trainer.saveCheckpoint(args.output / 'FinalPacman.pt')
    writeJson(args.output / 'Report.json', {'plan': plan, 'history': trainer.history, 'evaluations': evaluations,
              'wallSeconds': time.monotonic() - started, 'steps': trainer.steps, 'updates': trainer.updates,
              'qualification': 'Not final qualification: development pilot; multiple training seeds and untouched test suite still required'})
    writeJson(args.output / 'Status.json', {'status': 'complete', 'completedEpisodes': trainer.completedEpisodes,
                                          'steps': trainer.steps, 'updates': trainer.updates,
                                          'wallSeconds': time.monotonic() - started})


if __name__ == '__main__':
    main()
