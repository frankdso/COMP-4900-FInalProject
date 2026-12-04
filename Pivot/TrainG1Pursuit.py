import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional

from Pivot.AuditG1JunctionTurns import balancedCases
from Pivot.ComparePressureGhosts import VARIANTS
from Pivot.PressureGhostTeam import PressureGhostTeam
from Pivot.RepeatCorridorStandOff import RELEASES
from Pivot.RunG1CapturePilot import CaptureReward, counts, withReleases
from Pivot.RunG1Pilot import ROOT, PilotLimit, writeJson
from Pivot.RunG1PositionPair import PARENT, digest, read
from Pivot.TrainTacticalGhosts import episode
from Source.Communication.GhostFeatures import getGhostActionFeatures
from Source.Environment.Action import ACTION_ORDER
from Source.Environment.PacmanEnvironment import GHOST_IDS
from Source.Evaluation.PacmanTimeEvaluation import makeOpponent
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy
from Source.Training.CommunicationPPOTrainer import CommunicationPPOConfig, CommunicationPPOTrainer


IMITATION_PASSES = (1.0, 0.35, 0.0)
EXAMPLE_SECONDS = 260
PPO_FRAME_CAP = 15000
PPO_ROUNDS = 20
PPO_SECONDS = 145
SEED = 19031


def makeTeacher():
    return PressureGhostTeam(VARIANTS['DirectPursuit'], momentum=True, corridor=True, allOut=True)


class CollectingTeam:
    def __init__(self, learner, examples, probability, rng):
        self.learner = learner
        self.examples = examples
        self.probability = probability
        self.rng = rng
        self.teacher = makeTeacher()

    def reset(self):
        self.learner.reset()
        self.teacher.reset()

    def selectActions(self, observations):
        labels = self.teacher.selectActions(observations)
        for name, action in zip(GHOST_IDS, labels, strict=True):
            observation = observations[name]
            if sum(observation.actionMask) > 1:
                features, mask = getGhostActionFeatures(observation, (2, 2, 2, 2))
                index = ACTION_ORDER.index(action)
                if not mask[index]:
                    raise ValueError('Teacher chose an illegal action')
                self.examples.append((features, mask, index))
        if self.rng.random() < self.probability:
            return labels
        return self.learner.selectActions(observations)


def configure(output):
    source = read(ROOT/'Pivot/Runs/G1CaptureWinLossPilot/Plan.json')
    reserved = {r['environmentSeed'] for r in source['training'] + source['evaluation']}
    cases = withReleases(balancedCases(641000000, reserved))
    reserved.update(r['environmentSeed'] for r in cases)
    test = withReleases(balancedCases(642000000, reserved))
    base = ROOT/'Pivot/Runs/G1CaptureFeedbackPilot/Training/Episode332.pt'
    saved = read(base.parent/'Summary.json')
    if digest(base) != saved['sha256'] or digest(ROOT/source['p0']) != source['p0Sha256']:
        raise ValueError('Frozen inputs changed')
    output.mkdir(parents=True, exist_ok=False)
    writeJson(output / 'Plan.json', {
        'p0': source['p0'],
        'p0Sha256': source['p0Sha256'],
        'parent': base.relative_to(ROOT).as_posix(),
        'parentSha256': saved['sha256'],
        'training': cases,
        'development': source['evaluation'],
        'qualification': test,
        'releases': RELEASES,
        'seed': SEED,
        'imitationPasses': IMITATION_PASSES,
        'exampleSecondsCap': EXAMPLE_SECONDS,
        'imitationUpdatesPerPass': 650,
        'ppoRoundsCap': PPO_ROUNDS,
        'ppoFramesCap': PPO_FRAME_CAP,
        'ppoSecondsCap': PPO_SECONDS,
        'qualificationGate': '14 wins of 28, with at least one win on each maze',
        'sourceSha256': digest(Path(__file__)),
    })


def initialize(plan, p0, learningRate, episodes):
    parent = ROOT/plan['parent']
    if digest(parent) != plan['parentSha256']:
        raise ValueError('Parent checkpoint changed')
    config = CommunicationPPOConfig(
        seed=SEED,
        episodes=episodes,
        demonstrationEpisodes=0,
        demonstrationUpdates=0,
        communication=False,
        maxEpisodeSteps=3600,
        learningRate=learningRate,
    )
    trainer = CommunicationPPOTrainer(config, p0)
    weights = torch.load(parent, map_location='cpu', weights_only=True)
    for name in ('actor', 'critic', 'sender'):
        getattr(trainer.team, name).load_state_dict(weights[name])
    return trainer


def imitate(output, plan, p0):
    trainer = initialize(plan, p0, 0.001, 1)
    trainer.team.deterministic = True
    trainer.team.collectDecision = False
    path = output/'Imitation'
    path.mkdir()
    rng = np.random.default_rng(SEED)
    examples = []
    stages = []
    started = time.monotonic()

    def limit():
        if time.monotonic()-started >= EXAMPLE_SECONDS:
            raise PilotLimit('imitation_wall_limit')

    for stage, probability in enumerate(IMITATION_PASSES):

        cases = plan['training'][stage % 2::2]
        rollouts = []
        for case in cases:
            collecting = CollectingTeam(trainer.team, examples, probability, rng)
            row = episode(
                case, trainer.pacman, collecting,
                check=limit,
                ghostReleaseSeconds=RELEASES[case['release']],
            )
            rollouts.append(row)
            writeJson(path/f'Pass{stage+1}Cases.json', rollouts)
        x, mask, y = zip(*examples)
        x = torch.as_tensor(np.stack(x))
        mask = torch.as_tensor(np.stack(mask))
        y = torch.as_tensor(y)
        for update in range(650):
            limit()
            choose = torch.as_tensor(rng.integers(0, len(y), size=128))
            logits = trainer.team.actor(x[choose]).squeeze(-1).masked_fill(~mask[choose], -1e9)
            loss = functional.cross_entropy(logits, y[choose])
            if not torch.isfinite(loss):
                raise ArithmeticError('Nonfinite imitation loss')
            trainer.optimizer.zero_grad()
            loss.backward()
            trainer.optimizer.step()
        with torch.no_grad():
            logits = trainer.team.actor(x).squeeze(-1).masked_fill(~mask, -1e9)
            agreement = (logits.argmax(-1) == y).float().mean().item()
        model = path/f'Pass{stage+1}.pt'
        trainer.team.saveCheckpoint(model, {
            'communicationEnabled': False,
            'demonstrationAssisted': True,
            'trainingMethod': 'dataset aggregation',
            'examples': len(y),
            'teacherProbability': probability,
            'p0Sha256': plan['p0Sha256'],
        })
        stages.append({
            'checkpoint': model.name,
            'sha256': digest(model),
            'examples': len(y),
            'agreement': agreement,
            'teacherProbability': probability,
            **counts(rollouts),
        })
        writeJson(path/'Progress.json', stages)
        np.savez_compressed(path/f'Pass{stage+1}Examples.npz', features=x.numpy(), masks=mask.numpy(), labels=y.numpy())
    writeJson(path/'Summary.json', {'wallSeconds': time.monotonic()-started, 'stages': stages})


def ppo(output, plan, p0, imitationPath):
    trainer = initialize(plan, p0, 0.000025, PPO_ROUNDS)
    checkpoint = torch.load(imitationPath, map_location='cpu', weights_only=True)
    trainer.team.actor.load_state_dict(checkpoint['actor'])
    path = output/'PPO'
    path.mkdir()
    started = time.monotonic()
    byMaze = [[r for r in plan['training'] if r['mazeIndex'] == i] for i in (0, 1)]
    cases = [byMaze[i % 2][(i//2) % len(byMaze[i % 2])] for i in range(PPO_ROUNDS)]
    writeJson(path/'Schedule.json', cases)

    def limit():
        inFlight = len(trainer.partialEpisode['rows']) if trainer.partialEpisode else 0
        if trainer.metrics['simulationFrames'] + inFlight >= PPO_FRAME_CAP:
            raise PilotLimit('frame_limit')
        if time.monotonic()-started > PPO_SECONDS:
            raise PilotLimit('wall_limit')

    def save(current, stage):
        completed = len(current.history)
        writeJson(path/'History.json', current.history)
        if completed % current.config.batchEpisodes:
            return
        model = path/f'Episode{completed:02d}.pt'
        current.team.saveCheckpoint(model, {
            'communicationEnabled': False,
            'demonstrationAssisted': True,
            'trainingMethod': 'imitation then capture PPO',
            'episodes': completed,
            'imitationSha256': digest(imitationPath),
            'p0Sha256': plan['p0Sha256'],
        })
        writeJson(path / 'Progress.json', {
            'checkpoint': model.name,
            'sha256': digest(model),
            'episodes': completed,
            'metrics': dict(current.metrics),
        })

    reason = 'episode_limit'
    try:
        trainer.train(
            save,
            progressEvery=1,
            stopCheck=limit,
            stepReward=CaptureReward(0.2),
            episodeSeeds=[r['environmentSeed'] for r in cases],
            episodeReleases=[RELEASES[r['release']] for r in cases],
        )
    except PilotLimit as stop:
        reason = str(stop)
    progress = read(path/'Progress.json')
    writeJson(path/'Summary.json', {**progress, 'reason': reason, 'wallSeconds': time.monotonic()-started})
    return path/progress['checkpoint']


def evaluate(output, name, cases, p0, checkpoint=None, teacher=False, deterministic=False):
    path = output/name
    path.mkdir()
    pacman, _ = PacmanTimePolicy.loadCheckpoint(p0)
    rows = []
    started = time.monotonic()

    def limit():
        if time.monotonic()-started > 150:
            raise PilotLimit('evaluation_wall_limit')

    for case in cases:
        if teacher:
            team = makeTeacher()
        else:
            team = makeOpponent('frozenLearned', case['ghostSeed'], checkpoint=checkpoint)
            team.deterministic = deterministic
        rows.append(episode(case, pacman, team, check=limit, ghostReleaseSeconds=RELEASES[case['release']]))
        writeJson(path/'Cases.json', rows)
    stats = {
        **counts(rows),
        'byMaze': {str(i): counts([r for r in rows if r['mazeIndex'] == i]) for i in (0, 1)},
    }
    writeJson(path / 'Summary.json', {
        **stats,
        'checkpointSha256': digest(checkpoint) if checkpoint else None,
        'deterministic': deterministic,
        'wallSeconds': time.monotonic() - started,
    })
    return stats


def qualifies(result):
    return result['wins'] >= 14 and all(r['wins'] for r in result['byMaze'].values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=('imitate', 'ppo', 'evaluate'))
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--label')
    parser.add_argument('--suite', choices=('development', 'qualification', 'p1Standard'), default='development')
    parser.add_argument('--teacher', action='store_true')
    parser.add_argument('--deterministic', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = args.output.resolve()
    if args.stage is None:
        configure(output)
        args.stage = 'imitate'
    plan = read(output/'Plan.json')
    p0 = ROOT/plan['p0']
    if digest(p0) != plan['p0Sha256']:
        raise ValueError('Frozen P0 checksum mismatch')
    if args.stage == 'imitate':
        imitate(output, plan, p0)
    elif args.stage == 'ppo':
        ppo(output, plan, p0, args.checkpoint)
    else:
        if not args.label or not (args.teacher or args.checkpoint):
            parser.error('Evaluation needs --label and a teacher or checkpoint')
        cases = ([{**case, 'release': 'standard'} for case in plan['qualification']]
                 if args.suite == 'p1Standard' else plan[args.suite])
        result = evaluate(output, args.label, cases, p0, args.checkpoint,
                          teacher=args.teacher, deterministic=args.deterministic)
        print(result, flush=True)
    if digest(p0) != plan['p0Sha256']:
        raise ValueError('Frozen P0 changed')


if __name__ == '__main__':
    main()
