"""Demonstration-assisted Double DQN with learned corridor decisions.

Rollouts use only public environment APIs. Variable-duration transitions sum
frame rewards at gamma=1. Old Pac-Man and ghost implementations remain frozen.
"""
from collections import deque
import copy
from dataclasses import dataclass, asdict
import hashlib
import logging
import math
from pathlib import Path
import random
from typing import Callable
import numpy as np
import torch
from torch.nn import functional as functional

from Source.Environment.Action import ACTION_ORDER
from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanEnvironment import PacmanEnvironment
from Source.Environment.PacmanTimeFeatures import getPacmanTimeFeatures, getTimePotential
from Source.Environment.PacmanTimeRewards import getTimeReward
from Source.Evaluation.BaselineEvaluation import buildEpisodeSuite
from Source.Evaluation.PacmanTimeEvaluation import OPPONENTS, FROZEN_OPPONENT, makeOpponent, getGhostActions
from Source.Policies.HeuristicPacmanPolicy import HeuristicPacmanPolicy
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy
from Source.Training.PacmanTimeReturns import combineTimeTransitions

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class PacmanTimeConfig:
    seed: int = 21000
    episodes: int = 500
    demonstrationEpisodes: int = 24
    warmStartUpdates: int = 500
    maxEpisodeSteps: int = 3600
    decisionSteps: int = 3
    returnDecisions: int = 32
    learningRate: float = 0.00005
    batchSize: int = 64
    replayCapacity: int = 50000
    trainEveryDecisions: int = 4
    targetEveryUpdates: int = 200
    epsilonStart: float = 0.08
    epsilonEnd: float = 0.02
    rewardScale: float = 10.0
    potentialWeight: float = 1.0
    imitationWeight: float = 0.1
    demonstrationReplayFraction: float = 0.25
    curriculumFraction: float = 0.25
    checkpointEveryEpisodes: int = 50
    device: str = 'cpu'
    opponents: tuple[str, ...] = OPPONENTS
    navigationDemonstrationEpisodes: int = 0
    navigationWarmStartUpdates: int = 0
    navigationTrainingEpisodes: int = 0
    navigationImitationWeight: float = 0.0
    frozenGhostCheckpoint: str | None = None

    def __post_init__(self) -> None:
        counts = (self.episodes, self.maxEpisodeSteps, self.decisionSteps, self.returnDecisions, self.batchSize,
                  self.replayCapacity, self.trainEveryDecisions, self.targetEveryUpdates, self.checkpointEveryEpisodes)
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in counts):
            raise ValueError('Episode, replay and update counts must be positive integers')
        if self.demonstrationEpisodes < 0 or self.warmStartUpdates < 0:
            raise ValueError('Demonstration counts cannot be negative')
        if self.warmStartUpdates and not self.demonstrationEpisodes:
            raise ValueError('Warm start needs demonstration episodes')
        if self.replayCapacity < self.batchSize:
            raise ValueError('Replay capacity must cover a batch')
        if not 0 <= self.epsilonEnd <= self.epsilonStart <= 1 or not 0 <= self.curriculumFraction <= 1:
            raise ValueError('Invalid exploration/curriculum probabilities')
        if not 0 <= self.demonstrationReplayFraction <= 1:
            raise ValueError('Invalid demonstration replay fraction')
        if any(not math.isfinite(value) or value < 0 for value in
               (self.learningRate, self.rewardScale, self.potentialWeight, self.imitationWeight)):
            raise ValueError('Invalid learning/reward settings')
        if self.learningRate == 0 or self.rewardScale == 0:
            raise ValueError('Learning rate and reward scale must be positive')
        if not self.opponents or any(name not in (*OPPONENTS, FROZEN_OPPONENT) for name in self.opponents):
            raise ValueError('Unknown or empty opponent mixture')
        if (FROZEN_OPPONENT in self.opponents) != (self.frozenGhostCheckpoint is not None):
            raise ValueError('Frozen learned opponent and its checkpoint must be specified together')
        navigationCounts = (self.navigationDemonstrationEpisodes, self.navigationWarmStartUpdates,
                            self.navigationTrainingEpisodes)
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in navigationCounts):
            raise ValueError('Navigation counts must be nonnegative integers')
        if self.navigationDemonstrationEpisodes == 1:
            raise ValueError('Navigation demonstrations need at least two episodes to cover both mazes')
        if self.navigationTrainingEpisodes > self.episodes:
            raise ValueError('Navigation training cannot exceed the total episode budget')
        if not math.isfinite(self.navigationImitationWeight) or self.navigationImitationWeight < 0:
            raise ValueError('Navigation imitation weight must be finite and nonnegative')
        if (self.navigationWarmStartUpdates or self.navigationImitationWeight) and not self.navigationDemonstrationEpisodes:
            raise ValueError('Navigation pretraining and rehearsal need navigation demonstrations')


@dataclass
class TimeTransition:
    features: np.ndarray
    actionIndex: int
    reward: float
    nextFeatures: np.ndarray
    nextMask: np.ndarray
    terminal: bool


@dataclass(frozen=True)
class PacmanFrameSchedule:
    frames: int
    firstUpdateFrame: int
    updateEveryFrames: int

    def validate(self, config: PacmanTimeConfig) -> None:


        replayWarmup = config.decisionSteps * (config.batchSize + config.returnDecisions - 1)
        if any(type(value) is not int for value in (self.frames, self.firstUpdateFrame, self.updateEveryFrames)):
            raise ValueError('Frame schedule values must be integers')
        if not replayWarmup <= self.firstUpdateFrame <= self.frames or self.updateEveryFrames < 1:
            raise ValueError('Frame schedule must reserve a full replay warm-up and at least one update')
        if (len(config.opponents) != 1 or config.curriculumFraction or config.demonstrationEpisodes
                or config.warmStartUpdates or config.navigationDemonstrationEpisodes or config.navigationTrainingEpisodes
                or config.imitationWeight or config.navigationImitationWeight or config.demonstrationReplayFraction):
            raise ValueError('Frame-matched adaptation uses one fixed opponent and fresh RL replay only')

    def isUpdateFrame(self, frame: int) -> bool:
        return frame >= self.firstUpdateFrame and (frame - self.firstUpdateFrame) % self.updateEveryFrames == 0

    def epsilon(self, frame: int, config: PacmanTimeConfig) -> float:
        fraction = min(1.0, frame / max(1, self.frames - 1))
        return config.epsilonStart + (config.epsilonEnd - config.epsilonStart) * fraction


def getDoubleDQNTargets(onlineValues: torch.Tensor, targetValues: torch.Tensor,
                        masks: torch.Tensor, rewards: torch.Tensor, terminal: torch.Tensor) -> torch.Tensor:
    """Online selects a legal action; frozen target evaluates; terminal never bootstraps."""
    indexes = onlineValues.masked_fill(~masks, -torch.inf).argmax(dim=1)
    nextValues = targetValues.gather(1, indexes[:, None]).squeeze(1)
    return rewards + torch.where(terminal, torch.zeros_like(nextValues), nextValues)


class PacmanTimeTrainer:
    STATE_FORMAT = 3

    def __init__(self, config: PacmanTimeConfig) -> None:
        self.config = config
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.set_num_threads(1)
        self.policy = PacmanTimePolicy(config.seed, config.decisionSteps, config.device)
        self.target = copy.deepcopy(self.policy.network).eval()
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.policy.network.parameters(), lr=config.learningRate)
        self.startingPolicyCheckpoint = None
        self.frozenOpponentIdentity = None
        if config.frozenGhostCheckpoint is not None:
            path = Path(config.frozenGhostCheckpoint)
            opponent = makeOpponent(FROZEN_OPPONENT, config.seed, checkpoint=path)
            self.frozenOpponentIdentity = {'path': path.as_posix(),
                                          'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                          'policyVersion': opponent.VERSION, 'communicationMode': 'silent'}
        self.rng = np.random.default_rng(config.seed + 1)
        self.replay: deque[TimeTransition] = deque(maxlen=config.replayCapacity)
        self.demonstrations: list[tuple[np.ndarray, np.ndarray, int, float]] = []
        self.navigationDemonstrations: list[tuple[np.ndarray, np.ndarray, int, float]] = []
        self.demonstrationReplay: deque[TimeTransition] = deque(maxlen=config.replayCapacity)
        self.hardCases: list[dict] = []
        self.history: list[dict] = []
        self.updates = 0
        self.scheduledUpdateFrames: list[int] = []
        self.decisions = 0
        self.steps = 0
        self.completedEpisodes = 0
        self.demonstrationsComplete = False
        self.navigationComplete = not config.navigationDemonstrationEpisodes
        self.navigationCases = (buildEpisodeSuite(config.navigationDemonstrationEpisodes,
                                1000000 + config.seed % 500000)
                                if config.navigationDemonstrationEpisodes else [])

    def initializeFromPolicyCheckpoint(self, path: Path) -> None:
        """Weight-only warm-start with fresh optimizer/replay, never exact continuation."""
        if self.steps or self.updates or self.history or self.completedEpisodes:
            raise RuntimeError('Initialization must precede all data collection and updates')
        if (self.config.demonstrationEpisodes or self.config.warmStartUpdates
                or self.config.navigationDemonstrationEpisodes or self.config.navigationTrainingEpisodes):
            raise ValueError('Matched adaptation warm-start requires demonstration/navigation stages disabled')
        torchState = torch.get_rng_state()
        try:
            loaded, _ = PacmanTimePolicy.loadCheckpoint(path)
        finally:
            torch.set_rng_state(torchState)
        if loaded.decisionSteps != self.config.decisionSteps:
            raise ValueError('Starting policy decision interval differs from configuration')
        self.policy.network.load_state_dict(loaded.network.state_dict())
        self.target.load_state_dict(loaded.network.state_dict())
        self.startingPolicyCheckpoint = {'path': Path(path).as_posix(),
                                        'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                                        'policyVersion': loaded.VERSION,
                                        'initialization': 'weights-only; target copied; fresh optimizer/replay/RNG/counters, not exact resume'}
    def tensor(self, values, dtype: torch.dtype = torch.float32) -> torch.Tensor:

        return torch.tensor(np.asarray(values).tolist(), dtype=dtype, device=self.policy.device)

    def sampleReplay(self) -> list[TimeTransition]:
        memory = list(self.replay)
        count = min(len(memory), self.config.batchSize)
        demoCount = min(len(self.demonstrationReplay), int(count * self.config.demonstrationReplayFraction))
        sample = [memory[int(index)] for index in self.rng.choice(len(memory), count - demoCount, replace=False)]
        demos = list(self.demonstrationReplay)
        sample.extend(demos[int(index)] for index in self.rng.choice(len(demos), demoCount, replace=False))
        return sample

    def getImitationLoss(self, weight: float = 1.0, *, navigation: bool = False) -> torch.Tensor:
        demonstrations = self.navigationDemonstrations if navigation else self.demonstrations
        if not demonstrations:
            raise ValueError('Imitation needs successful demonstration examples')
        indexes = self.rng.choice(len(demonstrations), min(len(demonstrations), self.config.batchSize), replace=False)
        examples = [demonstrations[int(index)] for index in indexes]
        features, masks, actions, returns = zip(*examples)
        values = self.policy.network(self.tensor(np.stack(features))).squeeze(-1)
        masked = values.masked_fill(~self.tensor(np.stack(masks), torch.bool), -1e9)
        labels = self.tensor(actions, torch.long)
        selected = values.gather(1, labels[:, None]).squeeze(1)

        return weight * (functional.cross_entropy(masked, labels)
                         + functional.smooth_l1_loss(selected, self.tensor(returns)))

    def update(self) -> float:
        batch = self.sampleReplay()
        features = self.tensor(np.stack([row.features for row in batch]))
        nextFeatures = self.tensor(np.stack([row.nextFeatures for row in batch]))
        masks = self.tensor(np.stack([row.nextMask for row in batch]), torch.bool)
        with torch.no_grad():
            targets = getDoubleDQNTargets(
                self.policy.network(nextFeatures).squeeze(-1), self.target(nextFeatures).squeeze(-1), masks,
                self.tensor([row.reward for row in batch]), self.tensor([row.terminal for row in batch], torch.bool))
        values = self.policy.network(features).squeeze(-1)
        actions = self.tensor([row.actionIndex for row in batch], torch.long)
        predictions = values.gather(1, actions[:, None]).squeeze(1)
        loss = functional.smooth_l1_loss(predictions, targets)
        imitation = self.config.imitationWeight * max(0.0, 1 - 2 * self.completedEpisodes / self.config.episodes)
        if imitation and self.demonstrations:
            loss = loss + self.getImitationLoss(imitation)
        if self.config.navigationImitationWeight:
            loss = loss + self.getImitationLoss(self.config.navigationImitationWeight, navigation=True)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.network.parameters(), 10.0, error_if_nonfinite=True)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.config.targetEveryUpdates == 0:
            self.target.load_state_dict(self.policy.network.state_dict())
        return float(loss.detach().cpu())

    def chooseCase(self, episode: int, demonstration: bool) -> tuple[dict, bool]:
        navigation = not demonstration and episode < self.config.navigationTrainingEpisodes
        if not demonstration and not navigation and self.hardCases and self.rng.random() < self.config.curriculumFraction:
            case = self.hardCases[int(self.rng.integers(len(self.hardCases)))].copy()
            return case, True

        mixedEpisode = episode if demonstration else episode - self.config.navigationTrainingEpisodes
        case = {'mazeIndex': episode % 2, 'environmentSeed': int(self.rng.integers(1000000, 2000000)),
                'ghostSeed': int(self.rng.integers(3000000, 4000000)),
                'opponent': 'solo' if navigation else self.config.opponents[(mixedEpisode // 2) % len(self.config.opponents)]}
        return case, False

    def runEpisode(self, episode: int, demonstration: bool = False, *, navigation: bool = False,
                   frameSchedule: PacmanFrameSchedule | None = None,
                   checkBudget: Callable[[], None] | None = None) -> dict:
        if frameSchedule is not None:
            frameSchedule.validate(self.config)
            if demonstration or navigation or self.steps >= frameSchedule.frames:
                raise ValueError('Frame schedule requires a learned rollout within the interaction budget')
        if navigation and not demonstration:
            raise ValueError('Dedicated navigation episodes collect teacher demonstrations')
        if navigation:
            case = {**self.navigationCases[episode], 'opponent': 'solo',
                    'ghostSeed': 3000000 + self.config.seed % 500000 + episode}
            curriculum = False
        elif frameSchedule is not None:

            caseRng = np.random.default_rng([self.config.seed, episode])
            case = {'mazeIndex': episode % 2, 'environmentSeed': int(caseRng.integers(1000000, 2000000)),
                    'ghostSeed': int(caseRng.integers(3000000, 4000000)), 'opponent': self.config.opponents[0]}
            curriculum = False
        else:
            case, curriculum = self.chooseCase(episode, demonstration)
        config = EnvironmentConfig(mazeIndex=case['mazeIndex'], maxEpisodeSteps=self.config.maxEpisodeSteps,
                                   ghostsEnabled=case['opponent'] != 'solo')
        environment = PacmanEnvironment(config)
        checkpoint = Path(self.config.frozenGhostCheckpoint) if self.config.frozenGhostCheckpoint else None
        opponent = makeOpponent(case['opponent'], case['ghostSeed'], checkpoint=checkpoint)
        teacher = HeuristicPacmanPolicy()
        self.policy.reset()
        epsilon = self.config.epsilonStart + (self.config.epsilonEnd - self.config.epsilonStart) * min(1.0, episode / max(1, self.config.episodes - 1))
        episodeTransitions = []
        combinedTransitions = []
        pending: deque[TimeTransition] = deque()
        episodeMasks = []
        objectiveReturn = 0.0
        losses = []
        budgetCutoff = False
        episodeStartFrame = self.steps

        def updateAtScheduledFrame() -> None:
            if frameSchedule is not None and frameSchedule.isUpdateFrame(self.steps):
                if len(self.replay) < self.config.batchSize:
                    raise RuntimeError(f'Replay warm-up was insufficient at frame {self.steps}')
                losses.append(self.update())
                self.scheduledUpdateFrames.append(self.steps)

        try:
            observations, _ = environment.reset(case['environmentSeed'])
            if hasattr(opponent, 'reset'):
                opponent.reset()
            while True:
                if frameSchedule is not None:
                    epsilon = frameSchedule.epsilon(self.steps, self.config)
                observation = observations['pacman']
                features, mask = getPacmanTimeFeatures(observation)
                action = teacher.selectAction(observation) if demonstration else self.policy.selectFromFeatures(features, mask, epsilon)
                if not mask[ACTION_ORDER.index(action)]:
                    raise RuntimeError('Teacher/learner proposed a masked action')
                self.policy.holdAction(observation, action)
                potential = getTimePotential(observation, config.speedPixelsPerSecond, self.config.rewardScale)
                reward = 0.0
                while True:
                    if checkBudget is not None:
                        checkBudget()
                    observations, _, terminated, truncated, info = environment.step(action, getGhostActions(opponent, observations))
                    self.steps += 1
                    frameReward = getTimeReward(info, config, self.config.rewardScale)
                    reward += frameReward
                    objectiveReturn += frameReward
                    budgetCutoff = (frameSchedule is not None and self.steps == frameSchedule.frames
                                    and not (terminated or truncated))
                    if (terminated or truncated or budgetCutoff or info.lifeLost
                            or self.policy.shouldDecide(observations['pacman'])):
                        break
                    updateAtScheduledFrame()
                    action = self.policy.selectAction(observations['pacman'])
                nextFeatures, nextMask = getPacmanTimeFeatures(observations['pacman'])
                reward += self.config.potentialWeight * (getTimePotential(observations['pacman'], config.speedPixelsPerSecond, self.config.rewardScale) - potential)
                row = TimeTransition(features, ACTION_ORDER.index(self.policy.heldAction), reward, nextFeatures, nextMask, terminated or truncated)
                episodeTransitions.append(row)
                episodeMasks.append(mask)
                pending.append(row)
                if row.terminal or budgetCutoff:


                    while pending:
                        combined = combineTimeTransitions(list(pending))
                        self.replay.append(combined)
                        combinedTransitions.append(combined)
                        pending.popleft()
                elif len(pending) >= self.config.returnDecisions:
                    combined = combineTimeTransitions(list(pending))
                    self.replay.append(combined)
                    combinedTransitions.append(combined)
                    pending.popleft()
                self.decisions += 1
                if frameSchedule is not None:
                    updateAtScheduledFrame()
                elif not demonstration and len(self.replay) >= self.config.batchSize and self.decisions % self.config.trainEveryDecisions == 0:
                    losses.append(self.update())
                if terminated or truncated or budgetCutoff:
                    break


            if demonstration and info.outcome == 'escaped':
                self.demonstrationReplay.extend(combinedTransitions)
                demonstrations = self.navigationDemonstrations if navigation else self.demonstrations
                accumulated = 0.0
                for row, mask in reversed(list(zip(episodeTransitions, episodeMasks))):
                    accumulated += row.reward
                    demonstrations.append((row.features, mask, row.actionIndex, accumulated))
            phase = 'navigation_demonstration' if navigation else 'demonstration' if demonstration else 'rl'
            record = {**case, 'episode': episode, 'phase': phase,
                      'curriculum': curriculum, **asdict(info), 'objectiveSeconds': objectiveReturn * self.config.rewardScale,
                      'shapedReturn': sum(item.reward for item in episodeTransitions),
                      'epsilon': epsilon if not demonstration else 0.0,
                      'meanLoss': float(np.mean(losses)) if losses else None, 'updates': self.updates}
            if frameSchedule is not None:
                record.update(budgetCutoff=budgetCutoff, startFrame=episodeStartFrame,
                              endFrame=self.steps, epsilonAtStart=frameSchedule.epsilon(episodeStartFrame, self.config))
            self.history.append(record)
            if self.frozenOpponentIdentity is not None:
                if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != self.frozenOpponentIdentity['sha256']:
                    raise RuntimeError('Frozen ghost checkpoint changed during Pac-Man training')
            if frameSchedule is None and not demonstration and not curriculum and case['opponent'] != 'solo':
                self.hardCases.append({**case, 'difficulty': -record['objectiveSeconds']})
                self.hardCases.sort(key=lambda item: item['difficulty'], reverse=True)
                self.hardCases = self.hardCases[:64]
            return record
        finally:
            environment.close()

    def warmStart(self, updates: int, *, navigation: bool = False) -> None:
        """Fit successful demonstrations before collecting learned rollouts."""
        for _ in range(updates):
            loss = self.getImitationLoss(navigation=navigation)
            if not navigation and self.config.navigationImitationWeight:
                loss = loss + self.getImitationLoss(self.config.navigationImitationWeight, navigation=True)
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.network.parameters(), 10.0, error_if_nonfinite=True)
            self.optimizer.step()
        self.target.load_state_dict(self.policy.network.state_dict())

    def train(self, progress: Callable[['PacmanTimeTrainer'], None] | None = None) -> None:
        if not self.navigationComplete:
            for episode in range(self.config.navigationDemonstrationEpisodes):
                row = self.runEpisode(episode, True, navigation=True)
                LOGGER.info('navigation demonstration=%d outcome=%s seconds=%.3f',
                            episode + 1, row['outcome'], row['elapsedSeconds'])
            self.warmStart(self.config.navigationWarmStartUpdates, navigation=True)
            self.navigationComplete = True
        if not self.demonstrationsComplete:
            for episode in range(self.config.demonstrationEpisodes):
                row = self.runEpisode(episode, True)
                LOGGER.info('demonstration episode=%d opponent=%s outcome=%s seconds=%.3f', episode + 1, row['opponent'], row['outcome'], row['elapsedSeconds'])
            self.warmStart(self.config.warmStartUpdates)
            self.demonstrationsComplete = True
            if progress:
                progress(self)
        for episode in range(self.completedEpisodes, self.config.episodes):
            self.runEpisode(episode)
            self.completedEpisodes = episode + 1
            if self.completedEpisodes % 10 == 0:
                recent = self.history[-10:]
                LOGGER.info('rl episodes=%d/%d escapes=%d/10 seconds=%.3f captures=%.2f updates=%d',
                            self.completedEpisodes, self.config.episodes,
                            sum(row['outcome'] == 'escaped' for row in recent),
                            np.mean([row['elapsedSeconds'] for row in recent]), np.mean([row['captures'] for row in recent]), self.updates)
            if progress and (self.completedEpisodes % self.config.checkpointEveryEpisodes == 0 or self.completedEpisodes == self.config.episodes):
                progress(self)

    def saveCheckpoint(self, path: Path) -> None:
        self.policy.saveCheckpoint(path, {'config': asdict(self.config), 'episodes': self.completedEpisodes,
                                         'startingPolicyCheckpoint': self.startingPolicyCheckpoint,
                                         'frozenOpponent': self.frozenOpponentIdentity,
                                         'updates': self.updates, 'steps': self.steps, 'discount': 1.0,
                                         'control': 'Learned nodes and corridor decisions; no safety override',
                                         'reward': 'negative escape seconds; failure fixed negative twice horizon; potential shaping'})

    def saveTrainingState(self, path: Path) -> None:
        """Local exact continuation state; contains optimizer, replay, and all RNGs."""
        if path.exists():
            raise FileExistsError(path)
        torch.save({'formatVersion': self.STATE_FORMAT, 'config': asdict(self.config),
                    'startingPolicyCheckpoint': self.startingPolicyCheckpoint,
                    'frozenOpponentIdentity': self.frozenOpponentIdentity, 'network': self.policy.network.state_dict(),
                    'target': self.target.state_dict(), 'optimizer': self.optimizer.state_dict(),
                    'rng': self.rng.bit_generator.state, 'actionRng': self.policy.rng.bit_generator.state,
                    'torchRng': torch.get_rng_state(), 'pythonRng': random.getstate(), 'numpyRng': np.random.get_state(),
                    'replay': list(self.replay), 'demonstrationReplay': list(self.demonstrationReplay),
                    'demonstrations': self.demonstrations, 'navigationDemonstrations': self.navigationDemonstrations,
                    'navigationComplete': self.navigationComplete, 'hardCases': self.hardCases,
                    'history': self.history, 'updates': self.updates, 'decisions': self.decisions, 'steps': self.steps,
                    'completedEpisodes': self.completedEpisodes, 'demonstrationsComplete': self.demonstrationsComplete}, path)

    @classmethod
    def loadTrainingState(cls, path: Path) -> 'PacmanTimeTrainer':
        """Load only trusted locally produced trainer states (pickle includes replay)."""
        state = torch.load(path, map_location='cpu', weights_only=False)
        if state.get('formatVersion') not in (2, cls.STATE_FORMAT):
            raise ValueError('Trainer-state protocol differs; use the saved source archive to resume historical runs')
        trainer = cls(PacmanTimeConfig(**state['config']))
        trainer.startingPolicyCheckpoint = state.get('startingPolicyCheckpoint')
        savedOpponent = state.get('frozenOpponentIdentity')
        if savedOpponent is not None and savedOpponent != trainer.frozenOpponentIdentity:
            raise ValueError('Frozen opponent identity differs from saved training state')
        trainer.policy.network.load_state_dict(state['network'])
        trainer.target.load_state_dict(state['target'])
        trainer.optimizer.load_state_dict(state['optimizer'])
        trainer.rng.bit_generator.state = state['rng']
        trainer.policy.rng.bit_generator.state = state['actionRng']
        torch.set_rng_state(state['torchRng'])
        random.setstate(state['pythonRng'])
        np.random.set_state(state['numpyRng'])
        trainer.replay.extend(state['replay'])
        trainer.demonstrationReplay.extend(state.get('demonstrationReplay', []))
        trainer.navigationDemonstrations = state.get('navigationDemonstrations', [])
        trainer.navigationComplete = state.get('navigationComplete', trainer.navigationComplete)
        for name in ('demonstrations', 'hardCases', 'history', 'updates', 'decisions', 'steps', 'completedEpisodes', 'demonstrationsComplete'):
            setattr(trainer, name, state[name])
        return trainer
