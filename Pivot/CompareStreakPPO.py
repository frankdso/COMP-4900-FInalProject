

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import time

import torch

from Pivot.ComparePressureGhosts import summarize
from Pivot.RunG1Pilot import ROOT, PilotLimit, evaluateCase, restoreEpisodeBoundary, writeJson
from Pivot.RunG1PositionPair import PARENT, digest, read
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy
from Source.Training.CommunicationPPOTrainer import CommunicationPPOConfig, CommunicationPPOTrainer


ARMS = ('Elapsed', 'Streak', 'Curriculum')
FRAME_LIMIT = 10000


class StreakReward:
    def __init__(self, curriculum=False):
        self.curriculum = curriculum
        self.episodes = 0

    def __call__(self, info, config):
        if info.stepCount == 1:
            self.lastCapture = 0
            self.longest = 0
            self.score = 0.0
            self.episodes += 1
        streak = info.stepCount - self.lastCapture - int(info.lifeLost)
        self.longest = max(streak, self.longest)
        if info.lifeLost:
            self.lastCapture = info.stepCount
        seconds = self.longest * config.stepSeconds
        milestone = (8, 12, 20)[min(2, (self.episodes - 1)//4)]
        bonus = 10.0 if self.curriculum and seconds >= milestone else 0.0
        score = -60.0 if info.captures > 2 else seconds + bonus - 2 * info.captures
        reward = score - self.score
        self.score = score
        return reward


def evaluate(cases, trainPacman, checkpoint, path):
    rows = []
    p0, _ = PacmanTimePolicy.loadCheckpoint(trainPacman)
    started = time.monotonic()
    for case in cases:
        def check():
            if time.monotonic()-started > 150:
                raise PilotLimit('evaluation_wall_limit')
        trial = evaluateCase(case, p0, 'frozenLearned', checkpoint, 3600, 2, check)
        rows.append(trial)
        writeJson(path/'EvaluationCases.json', rows)
    rows = [{**r, 'violation': r['captures'] > 2,
             'seconds': r['elapsedSeconds'], 'historicalScore': r['score']} for r in rows]
    writeJson(path/'Summary.json', summarize(rows))


def runArm(output, arm):
    torch.set_num_threads(1)
    plan = read(output/'Plan.json')
    original = read(PARENT/'Plan.json')['profile']
    config = replace(CommunicationPPOConfig(**original['config']), episodes=400)
    p0 = ROOT/plan['p0Checkpoint']
    if digest(p0) != plan['p0Sha256']:
        raise ValueError('P0 bytes differ')
    trainer = CommunicationPPOTrainer(config, p0)
    parent = read(PARENT/'Report.json')
    batch = restoreEpisodeBoundary(trainer, PARENT, parent, continueCompleted=True)
    if batch or len(trainer.history) != 300:
        raise ValueError('Expected the completed training state from episode 300')
    if plan.get('gaeLambda') is not None:
        config = replace(config, gaeLambda=plan['gaeLambda'])
        trainer.config = config
    parentFrames = trainer.metrics['simulationFrames']
    parentUpdates = trainer.metrics['gradientUpdates']
    path = output/arm
    path.mkdir()
    started = time.monotonic()
    def check():
        partial = trainer.partialEpisode
        waiting = len(partial['rows']) if partial else 0
        if time.monotonic() - started > 145:
            raise PilotLimit('training_wall_limit')
        if trainer.metrics['simulationFrames'] - parentFrames + waiting >= FRAME_LIMIT:
            raise PilotLimit('training_frame_limit')

    def save(current, stage):
        completed = len(current.history)
        if completed % config.batchEpisodes == 0:
            current.saveCheckpoint(path/f'Episode{completed}.pt')
            writeJson(path/'History.json', current.history[300:])
            writeJson(path/'Updates.json', current.updateHistory[parentUpdates:])

    reason = 'episode_limit'
    try:
        trainer.train(save, progressEvery=1, stopCheck=check, resumeBatch=batch,
                      episodeSeeds={300+i: seed for i, seed in enumerate(plan['trainingSeeds'])},
                      stepReward=None if arm == 'Elapsed' else StreakReward(curriculum=arm == 'Curriculum'))
    except PilotLimit as exc:
        reason = str(exc)
    saved = sorted(path.glob('Episode*.pt'))
    if not saved:
        raise RuntimeError('Training ended before saving an updated checkpoint')
    endpoint = saved[-1]
    writeJson(path/'Training.json', {'reason': reason, 'endpoint': endpoint.name, 'sha256': digest(endpoint),
                                   'frames': trainer.metrics['simulationFrames']-parentFrames,
                                   'updates': trainer.metrics['gradientUpdates']-parentUpdates,
                                   'seconds': time.monotonic()-started,
                                   'reward': arm})
    evaluate(plan['development'], p0, endpoint, path)
    if digest(p0) != plan['p0Sha256']:
        raise ValueError('P0 bytes changed')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--curriculum-only', action='store_true')
    parser.add_argument('--long-credit', action='store_true')
    args = parser.parse_args()
    if args.long_credit and not args.curriculum_only:
        parser.error('--long-credit requires --curriculum-only')
    output = args.output.resolve()
    if args.arm:
        runArm(output, args.arm)
        return
    original = read(ROOT/'Pivot/Runs/G1PressureComparison/Plan.json')
    output.mkdir(parents=True, exist_ok=False)
    arms = ('Curriculum',) if args.curriculum_only else ARMS[:2]
    writeJson(output/'Plan.json', {k: original[k] for k in ('p0Checkpoint', 'p0Sha256', 'development')} |
              {'trainingSeeds': list(range(592901000, 592901100)), 'frameCap': FRAME_LIMIT,
               'parentFinalSha256': digest(PARENT/'Final.pt'), 'parentOptimizerSha256': digest(PARENT/'Recovery.Training.pt'),
               'objectives': arms, 'communication': False, 'teacher': False,
               'gaeLambda': 0.998 if args.long_credit else None})
    def launch(name):
        subprocess.run([sys.executable, '-m', 'Pivot.CompareStreakPPO', '--output', str(output),
                        '--arm', name], cwd=ROOT, timeout=310, check=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(launch, arms))


if __name__ == '__main__':
    main()
