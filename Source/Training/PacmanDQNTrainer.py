"""Demonstration warm start, replay, masked Double DQN and a frozen target."""
from collections import deque
import copy
from dataclasses import dataclass, asdict
import math
import numpy as np
import torch
from torch.nn import functional as functional

from Source.Environment.Action import ACTION_ORDER
from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanEnvironment import PacmanEnvironment, GHOST_IDS
from Source.Environment.PacmanFeatures import getPacmanFeatures, getExitPotential
from Source.Environment.PacmanLearningRewards import getPacmanLearningReward
from Source.Policies.DQNPacmanPolicy import DQNPacmanPolicy
from Source.Policies.HeuristicPacmanPolicy import HeuristicPacmanPolicy
from Source.Policies.RandomGhostPolicy import RandomGhostPolicy
from Source.Policies.PursuitGhostPolicy import PursuitGhostPolicy


@dataclass(frozen=True)
class PacmanDQNConfig:
    seed: int = 10000
    demonstrationEpisodes: int = 100
    episodes: int = 1500
    maxEpisodeSteps: int = 1800
    learningRate: float = 0.0003
    batchSize: int = 64
    replayCapacity: int = 50000
    trainEverySteps: int = 8
    targetEveryUpdates: int = 200
    demonstrationUpdates: int = 1500
    imitationWeight: float = 0.1

    def __post_init__(self):
        for name in ('demonstrationEpisodes', 'episodes', 'maxEpisodeSteps', 'batchSize', 'replayCapacity',
                     'trainEverySteps', 'targetEveryUpdates', 'demonstrationUpdates'):
            if getattr(self, name) < 1:
                raise ValueError(f'{name} must be positive')
        if not math.isfinite(self.learningRate) or self.learningRate <= 0 or self.imitationWeight < 0:
            raise ValueError('Invalid DQN optimization settings')


class PacmanDQNTrainer:
    def __init__(self, config):
        self.config = config
        self.policy = DQNPacmanPolicy(config.seed)
        self.target = copy.deepcopy(self.policy.network).eval()
        self.optimizer = torch.optim.Adam(self.policy.network.parameters(), lr=config.learningRate)
        self.replay = deque(maxlen=config.replayCapacity)
        self.demonstrations = deque(maxlen=config.replayCapacity)
        self.rng = np.random.default_rng(config.seed + 1)
        self.updates = 0
        self.steps = 0
        self.decisions = 0
        self.history = []

    def imitationLoss(self, examples):
        features, masks, actions = zip(*examples)
        tensor = torch.tensor(np.stack(features).tolist(), dtype=torch.float32)
        mask = torch.tensor(np.stack(masks).tolist(), dtype=torch.bool)
        labels = torch.tensor(actions, dtype=torch.long)
        values = self.policy.network(tensor).squeeze(-1).masked_fill(~mask, -1e9)
        # Margin-based demonstration loss leaves Q's absolute level unconstrained.
        chosen = values.gather(1, labels[:, None]).squeeze(1)
        margins = torch.full_like(values, 0.2)
        margins.scatter_(1, labels[:, None], 0)
        return (torch.max(values + margins, dim=1).values - chosen).mean()

    def sample(self, memory):
        indexes = self.rng.choice(len(memory), size=min(self.config.batchSize, len(memory)), replace=False)
        return [memory[int(index)] for index in indexes]

    def update(self):
        batch = self.sample(self.replay)
        features, actions, rewards, nextFeatures, nextMasks, done = zip(*batch)
        inputs = torch.tensor(np.stack(features).tolist(), dtype=torch.float32)
        nextInputs = torch.tensor(np.stack(nextFeatures).tolist(), dtype=torch.float32)
        mask = torch.tensor(np.stack(nextMasks).tolist(), dtype=torch.bool)
        indexes = torch.tensor(actions, dtype=torch.long)
        terminal = torch.tensor(done, dtype=torch.bool)
        with torch.no_grad():
            nextOnline = self.policy.network(nextInputs).squeeze(-1).masked_fill(~mask, -1e9)
            nextActions = nextOnline.argmax(dim=1)
            nextTarget = self.target(nextInputs).squeeze(-1).gather(1, nextActions[:, None]).squeeze(1)
            targets = torch.tensor(rewards, dtype=torch.float32) + torch.where(terminal, 0.0, nextTarget)
        predictions = self.policy.network(inputs).squeeze(-1).gather(1, indexes[:, None]).squeeze(1)
        loss = functional.smooth_l1_loss(predictions, targets)
        if self.demonstrations:
            loss = loss + self.config.imitationWeight * self.imitationLoss(self.sample(self.demonstrations))
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.network.parameters(), 5)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.config.targetEveryUpdates == 0:
            self.target.load_state_dict(self.policy.network.state_dict())

    def runEpisode(self, episode, demonstration=False):
        matchup = ('solo', 'random', 'pursuit')[episode % 3]
        config = EnvironmentConfig(mazeIndex=(episode // 3) % 2, ghostsEnabled=matchup != 'solo',
                                   maxEpisodeSteps=self.config.maxEpisodeSteps)
        seed = int(self.rng.integers(0, 2**31))
        environment = PacmanEnvironment(config)
        ghosts = PursuitGhostPolicy() if matchup == 'pursuit' else RandomGhostPolicy(seed + 1)
        teacher = HeuristicPacmanPolicy()
        epsilon = max(0.02, 0.2 * (1 - episode / self.config.episodes))
        shapedReturn = 0.0
        try:
            observations, _ = environment.reset(seed)
            while True:
                observation = observations['pacman']
                features, mask = getPacmanFeatures(observation)
                teacherAction = teacher.selectAction(observation)
                if not mask[ACTION_ORDER.index(teacherAction)]:
                    teacherAction = observation.state.agents[0].direction
                teacherIndex = ACTION_ORDER.index(teacherAction)
                self.demonstrations.append((features, mask, teacherIndex))
                action = (teacherAction if demonstration or not observation.state.agents[0].decisionReady
                          else self.policy.selectFromFeatures(features, mask, epsilon))
                firstAction = action
                potential = -float(features[0, 11])
                reward = 0.0
                while True:
                    observations, _, terminated, truncated, info = environment.step(action,
                        [ghosts.selectAction(observations[name]) for name in GHOST_IDS])
                    self.steps += 1
                    reward += getPacmanLearningReward(info, config, 0, 0)
                    if terminated or truncated or info.lifeLost or observations['pacman'].state.agents[0].decisionReady:
                        break
                    # Fixed reactive controller between nodes, exactly as evaluation.
                    action = teacher.selectAction(observations['pacman'])
                nextFeatures, nextMask = getPacmanFeatures(observations['pacman'])
                nextPotential = 0.0 if terminated or truncated else -float(nextFeatures[0, 11])
                reward += nextPotential - potential
                shapedReturn += reward
                self.replay.append((features, ACTION_ORDER.index(firstAction), reward, nextFeatures, nextMask, terminated or truncated))
                self.decisions += 1
                if not demonstration and self.decisions % self.config.trainEverySteps == 0 and len(self.replay) >= self.config.batchSize:
                    self.update()
                if terminated or truncated:
                    break
            row = {'phase': 'demonstration' if demonstration else 'dqn', 'episode': episode, 'matchup': matchup,
                   'mazeIndex': config.mazeIndex, **asdict(info), 'shapedReturn': shapedReturn, 'epsilon': epsilon}
            self.history.append(row)
            return row
        finally:
            environment.close()

    def train(self, progress=None):
        for episode in range(self.config.demonstrationEpisodes):
            self.runEpisode(episode, demonstration=True)
        for _ in range(self.config.demonstrationUpdates):
            self.optimizer.zero_grad()
            loss = self.imitationLoss(self.sample(self.demonstrations))
            loss.backward()
            self.optimizer.step()
        self.target.load_state_dict(self.policy.network.state_dict())
        if progress:
            progress(self)
        for episode in range(self.config.episodes):
            self.runEpisode(episode)
            if progress and (episode + 1) % 100 == 0:
                progress(self)
        return self.history

    def saveCheckpoint(self, path):
        self.policy.saveCheckpoint(path, {'trainingConfig': asdict(self.config), 'discount': 1.0,
            'updates': self.updates, 'steps': self.steps, 'decisions': self.decisions, 'demonstrationAssisted': True,
            'control': 'Learned junction decisions, fixed heuristic reactive control between nodes; gamma1 semi-Markov options',
            'reward': 'escape lives/time plus -10 failure and undiscounted maze-distance potential'})
