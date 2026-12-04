

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import math
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

import torch

from Pivot.AuditG1JunctionTurns import balancedCases
from Pivot.ComparePressureGhosts import VARIANTS
from Pivot.PressureGhostTeam import PressureGhostTeam
from Pivot.RepeatCorridorStandOff import RELEASES, layoutKey
from Pivot.RunG1Pilot import ROOT, PilotLimit, restoreEpisodeBoundary, writeJson
from Pivot.RunG1PositionPair import PARENT, digest, read
from Pivot.TrainTacticalGhosts import episode
from Source.Evaluation.PacmanTimeEvaluation import makeOpponent
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy
from Source.Training.CommunicationPPOTrainer import CommunicationPPOConfig, CommunicationPPOTrainer


START_EPISODE = 300
FRAME_CAP = 18000
TRAIN_SECONDS = 120
ARMS = ('starting', 'trained', 'script')


class CaptureReward:
    def __init__(self, feedback):
        self.feedback = feedback
        self.previous = 0.0

    def __call__(self, info, environment):
        if info.stepCount == 1:
            self.previous = 0.0
        terminalReward = 10.0 if info.outcome == 'lives_exhausted' else -10.0 if info.outcome else 0.0
        potential = 0.0 if info.outcome else 10.0 * self.feedback * info.captures
        reward = terminalReward + potential - self.previous
        self.previous = potential
        return reward


def withReleases(cases):
    counts = Counter()
    results = []
    for case in cases:
        key = layoutKey(case)
        release = tuple(RELEASES)[counts[key]]
        counts[key] += 1
        results.append({**case, 'release': release})
    return results


def configure(output, captureFeedback=False, rolloutSeed=None):
    previous = read(ROOT/'Pivot/Runs/G1CorridorStandOffRecheck/Plan.json')
    parent = read(PARENT/'Plan.json')['profile']
    caseSeeds = {case['environmentSeed'] for case in previous['standardCases']}
    training = withReleases(balancedCases(619000000, caseSeeds))
    caseSeeds.update(case['environmentSeed'] for case in training)
    evaluation = withReleases(balancedCases(620000000, caseSeeds))
    start = PARENT/'Final.pt'
    p0 = ROOT/parent['p0Checkpoint']
    if digest(p0) != parent['p0Sha256'] or parent['config']['communication'] or parent['config']['demonstrationEpisodes']:
        raise ValueError('Unexpected base policy or training settings')
    output.mkdir(parents=True, exist_ok=False)
    writeJson(output/'Plan.json', {'p0': parent['p0Checkpoint'], 'p0Sha256': parent['p0Sha256'],
                                  'startingSha256': digest(start), 'sourceHashes': {
                                      str(path.relative_to(ROOT)): digest(path) for path in (
                                          Path(__file__).resolve(), ROOT/'Pivot/PressureGhostTeam.py',
                                          ROOT/'Source/Training/CommunicationPPOTrainer.py')},
                                  'training': training, 'evaluation': evaluation, 'releases': RELEASES,
                                  'episodeFrameLimit': 3600, 'frameCap': FRAME_CAP,
                                  'trainingSeconds': TRAIN_SECONDS, 'evaluationSecondsPerArm': 150,
                                  'reward': '+1 for elimination, -1 for escape or timeout',
                                  'captureFeedback': 0.2 if captureFeedback else 0.0,
                                  'rolloutSeed': rolloutSeed,
                                  'gate': 'Gain at least two wins over starting G1 and script on Maze 0 or nonstandard timing, '
                                          'with no fall in standard Maze 1 wins relative to starting G1.'})


def train(output, plan, p0):
    profile = read(PARENT/'Plan.json')['profile']

    byMaze = [[case for case in plan['training'] if case['mazeIndex'] == i] for i in (0, 1)]
    schedule = [byMaze[i % 2][(i//2) % len(byMaze[i % 2])] for i in range(32)]
    config = replace(CommunicationPPOConfig(**profile['config']), episodes=START_EPISODE + len(schedule))
    trainer = CommunicationPPOTrainer(config, p0)
    batch = restoreEpisodeBoundary(trainer, PARENT, read(PARENT/'Report.json'), continueCompleted=True)
    seed = plan.get('rolloutSeed')
    if seed is not None:
        trainer.rng = np.random.default_rng(seed + 10)
        trainer.team.actionRng = np.random.default_rng(seed)
        trainer.team.messageRng = np.random.default_rng(seed + 1)
        torch.manual_seed(seed)
    initialFrames = trainer.metrics['simulationFrames']
    initialUpdates = trainer.metrics['gradientUpdates']
    sender = {name: value.clone() for name, value in trainer.team.sender.state_dict().items()}
    before = {name: value.clone() for name, value in trainer.pacman.network.state_dict().items()}
    started = time.monotonic()
    path = output/'Training'
    path.mkdir()
    writeJson(path/'Schedule.json', schedule)

    def limit():
        if time.monotonic()-started > TRAIN_SECONDS:
            raise PilotLimit('wall_limit')
        inFlight = 0 if trainer.partialEpisode is None else len(trainer.partialEpisode['rows'])
        if trainer.metrics['simulationFrames'] - initialFrames + inFlight >= FRAME_CAP:
            raise PilotLimit('frame_limit')

    def save(current, stage):
        completed = len(current.history)
        if completed % config.batchEpisodes == 0:
            checkpoint = path/f'Episode{completed}.pt'
            current.saveCheckpoint(checkpoint)
            writeJson(path/'Progress.json', {'endpoint': checkpoint.name, 'sha256': digest(checkpoint),
                                             'episodes': completed - START_EPISODE,
                                             'frames': current.metrics['simulationFrames'] - initialFrames,
                                             'updates': current.metrics['gradientUpdates'] - initialUpdates})
        writeJson(path/'History.json', current.history[START_EPISODE:])
        writeJson(path/'Updates.json', current.updateHistory[initialUpdates:])

    reason = 'episode_limit'
    try:
        trainer.train(save, progressEvery=1, stopCheck=limit, resumeBatch=batch,
                      stepReward=CaptureReward(plan.get('captureFeedback', 0.0)),
                      episodeSeeds={START_EPISODE+i: case['environmentSeed'] for i, case in enumerate(schedule)},
                      episodeReleases={START_EPISODE+i: RELEASES[case['release']] for i, case in enumerate(schedule)})
    except PilotLimit as stop:
        reason = str(stop)
    if any(not torch.equal(v, trainer.pacman.network.state_dict()[k]) for k, v in before.items()) or any(
            not torch.equal(v, trainer.team.sender.state_dict()[k]) for k, v in sender.items()):
        raise ValueError('Frozen parameters changed')
    progress = read(path/'Progress.json')
    for row in trainer.history[START_EPISODE:]:
        expected = 10.0 if row['outcome'] == 'lives_exhausted' else -10.0
        if not math.isclose(row['trainingReturnSeconds'], expected, abs_tol=1e-8):
            raise ValueError('Terminal win/loss reward mismatch')
    inFlight = 0 if trainer.partialEpisode is None else len(trainer.partialEpisode['rows'])
    writeJson(path/'Summary.json', {**progress, 'reason': reason, 'wallSeconds': time.monotonic()-started,
                                   'totalFramesIncludingPartial': trainer.metrics['simulationFrames']-initialFrames+inFlight})


def counts(rows):
    outcomes = Counter(row['outcome'] for row in rows)
    return {'games': len(rows), 'escapes': outcomes['escaped'], 'wins': outcomes['lives_exhausted'],
            'timeouts': outcomes['timeout']}


def evaluate(output, plan, arm, p0):
    checkpoint = PARENT/'Final.pt'
    if arm == 'trained':
        progress = read(output/'Training/Summary.json')
        checkpoint = output/'Training'/progress['endpoint']
        if digest(checkpoint) != progress['sha256']:
            raise ValueError('Trained checkpoint mismatch')
    if arm == 'starting' and digest(checkpoint) != plan['startingSha256']:
        raise ValueError('Starting checkpoint mismatch')
    pacman, _ = PacmanTimePolicy.loadCheckpoint(p0)
    path = output/arm
    path.mkdir()
    started = time.monotonic()
    rows = []
    def limit():
        if time.monotonic()-started > plan['evaluationSecondsPerArm']:
            raise PilotLimit('evaluation_wall_limit')
    for case in plan['evaluation']:
        team = (PressureGhostTeam(VARIANTS['StandOff'], momentum=True, corridor=True) if arm == 'script' else
                makeOpponent('frozenLearned', case['ghostSeed'], checkpoint=checkpoint))
        rows.append(episode(case, pacman, team, check=limit, ghostReleaseSeconds=RELEASES[case['release']]))
        writeJson(path/'Cases.json', rows)
    writeJson(path/'Summary.json', {'overall': counts(rows), 'maze0': counts([r for r in rows if r['mazeIndex'] == 0]),
                                   'standardMaze1': counts([r for r in rows if r['mazeIndex'] == 1 and r['release'] == 'standard']),
                                   'varied': counts([r for r in rows if r['release'] != 'standard']),
                                   'mazeAndRelease': {f'{maze}/{release}': counts(
                                       [r for r in rows if r['mazeIndex'] == maze and r['release'] == release])
                                       for maze in (0, 1) for release in RELEASES}})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker', choices=('train', *ARMS))
    parser.add_argument('--capture-feedback', action='store_true')
    parser.add_argument('--rollout-seed', type=int,
                        help='Reseed action sampling and PPO minibatch order after restoring the parent')
    args = parser.parse_args()
    if args.rollout_seed is not None and args.rollout_seed < 0:
        parser.error('--rollout-seed must be nonnegative')
    output = args.output.resolve()
    if args.worker:
        torch.set_num_threads(1)
        plan = read(output/'Plan.json')
        p0 = ROOT/plan['p0']
        if digest(p0) != plan['p0Sha256']:
            raise ValueError('P0 checksum mismatch')
        if args.worker == 'train':
            train(output, plan, p0)
        else:
            evaluate(output, plan, args.worker, p0)
        if digest(p0) != plan['p0Sha256']:
            raise ValueError('P0 checkpoint changed')
        return
    configure(output, args.capture_feedback, args.rollout_seed)
    def launch(arm):
        subprocess.run([sys.executable, '-m', 'Pivot.RunG1CapturePilot', '--output', str(output), '--worker', arm],
                       cwd=ROOT, timeout=160, check=True)
    if args.capture_feedback or args.rollout_seed is not None:
        launch('train')
        launch('trained')
        writeJson(output/'Summary.json', {'trained': read(output/'trained/Summary.json')})
    else:
        with ThreadPoolExecutor(max_workers=3) as pool:
            training = pool.submit(launch, 'train')
            baseline = [pool.submit(launch, arm) for arm in ('starting', 'script')]
            training.result()
            launch('trained')
            for work in baseline:
                work.result()
        writeJson(output/'Summary.json', {arm: read(output/arm/'Summary.json') for arm in ARMS})


if __name__ == '__main__':
    main()
