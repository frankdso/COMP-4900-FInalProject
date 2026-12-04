
from dataclasses import dataclass, asdict
import hashlib
import math
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as functional

from Source.Environment.Action import ACTION_ORDER
from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanEnvironment import PacmanEnvironment, GHOST_IDS
from Source.Environment.GhostLearningRewards import getGhostLearningReward
from Source.Communication.GhostFeatures import getSenderFeatures, getGhostActionFeatures
from Source.Policies.CoordinatedGhostTeam import CoordinatedGhostTeam
from Source.Policies.CommunicatingGhostTeam import CommunicatingGhostTeam
from Source.Policies.PlanningDQNPacmanPolicy import loadEscapingPacman
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy


@dataclass(frozen=True)
class CommunicationPPOConfig:
    seed: int = 12000
    episodes: int = 1000
    demonstrationEpisodes: int = 20
    demonstrationUpdates: int = 500
    maxEpisodeSteps: int = 1800
    batchEpisodes: int = 4
    epochs: int = 3
    minibatchSize: int = 128
    learningRate: float = 0.0003
    clipRatio: float = 0.2
    gaeLambda: float = 0.98
    entropyWeight: float = 0.005
    capturePenaltySeconds: float = 2.0
    communication: bool = True

    def __post_init__(self):
        for name in ('episodes', 'maxEpisodeSteps', 'batchEpisodes', 'epochs', 'minibatchSize'):
            if getattr(self, name) < 1:
                raise ValueError(f'{name} must be positive')
        if self.demonstrationEpisodes < 0 or self.demonstrationUpdates < 0:
            raise ValueError('Demonstration counts cannot be negative')
        if (self.demonstrationEpisodes == 0) != (self.demonstrationUpdates == 0):
            raise ValueError('Demonstration episodes and updates must both be zero or both positive')
        if not 0 < self.gaeLambda <= 1 or not 0 < self.clipRatio < 1 or self.learningRate <= 0 or self.capturePenaltySeconds < 0:
            raise ValueError('Invalid PPO settings')


def getAdvantages(rewards, values, gaeLambda):

    advantages = np.zeros(len(rewards), dtype=np.float32)
    running = 0.0
    for index in reversed(range(len(rewards))):
        nextValue = values[index + 1] if index + 1 < len(values) else 0.0
        running = rewards[index] + nextValue - values[index] + gaeLambda * running
        advantages[index] = running
    return advantages, advantages + np.array(values, dtype=np.float32)


class CommunicationPPOTrainer:
    def __init__(self, config, pacmanCheckpoint):
        self.config = config
        self.pacmanCheckpoint = Path(pacmanCheckpoint)
        self.pacmanHash = hashlib.sha256(self.pacmanCheckpoint.read_bytes()).hexdigest()
        opponentVersion = torch.load(self.pacmanCheckpoint, map_location='cpu', weights_only=True)['policyVersion']
        self.pacman, _ = (PacmanTimePolicy.loadCheckpoint(self.pacmanCheckpoint)
                          if opponentVersion == PacmanTimePolicy.VERSION
                          else loadEscapingPacman(self.pacmanCheckpoint))
        self.pacmanVersion = opponentVersion
        self.pacman.network.eval()
        self.pacman.network.requires_grad_(False)
        self.team = CommunicatingGhostTeam(config.seed, 'normal' if config.communication else 'silent')
        self.optimizer = torch.optim.Adam(list(self.team.actor.parameters()) + list(self.team.sender.parameters())
                                          + list(self.team.critic.parameters()), lr=config.learningRate)
        self.rng = np.random.default_rng(config.seed + 10)
        self.history = []
        self.updateHistory = []
        self.demonstrations = []
        self.demonstrationHistory = []
        self.metrics = {'simulationFrames': 0, 'movementChoiceFrames': 0,
                        'ghostMovementChoices': 0, 'messageDecisionFrames': 0,
                        'gradientUpdates': 0, 'actorGradientUpdates': 0,
                        'criticGradientUpdates': 0}

    def warmStart(self):
        teacher = CoordinatedGhostTeam()
        for episode in range(self.config.demonstrationEpisodes):
            config = EnvironmentConfig(mazeIndex=episode % 2, maxEpisodeSteps=self.config.maxEpisodeSteps,
                                       ghostCapturePenaltySeconds=self.config.capturePenaltySeconds)
            environment = PacmanEnvironment(config)
            teacher.reset()
            seed = int(self.rng.integers(0, 2**31))
            try:
                observations, _ = environment.reset(seed)
                if isinstance(self.pacman, PacmanTimePolicy):
                    self.pacman.reset()
                while True:
                    prior = teacher.messages
                    senderFeatures = np.stack([getSenderFeatures(observations[name], prior) for name in GHOST_IDS])
                    ready = observations['blinky'].state.stepCount >= teacher.nextMessageStep or teacher.lastLives != observations['blinky'].state.lives
                    actions = teacher.selectActions(observations)
                    messages = teacher.messages if self.config.communication else (2, 2, 2, 2)
                    actorData = [getGhostActionFeatures(observations[name], messages) for name in GHOST_IDS]
                    if ready or any(mask.sum() > 1 for _, mask in actorData):
                        self.demonstrations.append((np.stack([row[0] for row in actorData]), np.stack([row[1] for row in actorData]),
                            np.array([ACTION_ORDER.index(action) for action in actions]), senderFeatures, np.array(teacher.messages), ready))
                    observations, _, terminated, truncated, info = environment.step(self.pacman.selectAction(observations['pacman']), actions)
                    if terminated or truncated:
                        break
                self.demonstrationHistory.append({'episode': episode, 'mazeIndex': config.mazeIndex, **asdict(info)})
            finally:
                environment.close()
        for _ in range(self.config.demonstrationUpdates):
            indexes = self.rng.choice(len(self.demonstrations), size=min(32, len(self.demonstrations)), replace=False)
            examples = [self.demonstrations[int(index)] for index in indexes]
            features, masks, actions, senderFeatures, messages, ready = zip(*examples)
            features = torch.tensor(np.stack(features).tolist(), dtype=torch.float32)
            masks = torch.tensor(np.stack(masks).tolist(), dtype=torch.bool)
            actions = torch.tensor(np.stack(actions).tolist(), dtype=torch.long)
            logits = self.team.actor(features).squeeze(-1).masked_fill(~masks, -1e9)
            loss = functional.cross_entropy(logits.flatten(0, 1), actions.flatten())
            if self.config.communication:
                send = torch.tensor(np.stack(senderFeatures).tolist(), dtype=torch.float32)
                labels = torch.tensor(np.stack(messages).tolist(), dtype=torch.long)
                messageLogits = self.team.sender(send)
                readyMask = torch.tensor(ready, dtype=torch.bool)
                if readyMask.any():
                    loss = loss + functional.cross_entropy(messageLogits[readyMask].flatten(0, 1), labels[readyMask].flatten())
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

    def update(self, rows, stopCheck=None):
        if stopCheck:
            stopCheck()
        features = torch.tensor(np.stack([row['actorFeatures'] for row in rows]).tolist(), dtype=torch.float32)
        masks = torch.tensor(np.stack([row['masks'] for row in rows]).tolist(), dtype=torch.bool)
        actions = torch.tensor(np.stack([row['actions'] for row in rows]).tolist(), dtype=torch.long)
        send = torch.tensor(np.stack([row['senderFeatures'] for row in rows]).tolist(), dtype=torch.float32)
        messages = torch.tensor(np.stack([row['sampledMessages'] for row in rows]).tolist(), dtype=torch.long)
        ready = torch.tensor([row['messageReady'] for row in rows], dtype=torch.bool)
        active = torch.tensor([row['active'] for row in rows], dtype=torch.bool)
        critic = torch.tensor(np.stack([row['criticFeatures'] for row in rows]).tolist(), dtype=torch.float32)
        oldLog = torch.tensor([row['oldLogProbability'] for row in rows], dtype=torch.float32)
        advantages = torch.tensor([row['advantage'] for row in rows], dtype=torch.float32)
        targets = torch.tensor([row['target'] for row in rows], dtype=torch.float32)
        if active.any():
            advantages = (advantages - advantages[active].mean()) / (advantages[active].std(unbiased=False) + 1e-6)
        for _ in range(self.config.epochs):
            order = self.rng.permutation(len(rows))
            for start in range(0, len(rows), self.config.minibatchSize):
                if stopCheck:
                    stopCheck()
                indexes = torch.tensor(order[start:start + self.config.minibatchSize].tolist(), dtype=torch.long)
                actionLogits = self.team.actor(features[indexes]).squeeze(-1).masked_fill(~masks[indexes], -1e9)
                actionDistribution = torch.distributions.Categorical(logits=actionLogits)
                messageDistribution = torch.distributions.Categorical(logits=self.team.sender(send[indexes]))
                logProbability = actionDistribution.log_prob(actions[indexes]).sum(dim=1)
                logProbability += messageDistribution.log_prob(messages[indexes]).sum(dim=1) * ready[indexes]
                entropy = actionDistribution.entropy().sum(dim=1) + messageDistribution.entropy().sum(dim=1) * ready[indexes]
                ratio = torch.exp(logProbability - oldLog[indexes])
                clipped = ratio.clamp(1 - self.config.clipRatio, 1 + self.config.clipRatio)
                selected = active[indexes]
                actorLoss = torch.tensor(0.0)
                if selected.any():
                    actorLoss = -torch.minimum(ratio * advantages[indexes], clipped * advantages[indexes])[selected].mean()
                    actorLoss -= self.config.entropyWeight * entropy[selected].mean()
                values = self.team.critic(critic[indexes]).flatten()
                loss = actorLoss + 0.5 * functional.mse_loss(values, targets[indexes])
                self.optimizer.zero_grad()
                loss.backward()
                parameters = list(self.team.actor.parameters()) + list(self.team.sender.parameters()) + list(self.team.critic.parameters())
                gradientNorm = torch.nn.utils.clip_grad_norm_(parameters, 1)
                self.optimizer.step()
                self.updateHistory.append({'actorLoss': float(actorLoss.detach()),
                    'valueLoss': float(functional.mse_loss(values, targets[indexes]).detach()),
                    'meanEntropy': float(entropy.detach().mean()),
                    'unclippedGradientNorm': float(gradientNorm),
                    'clipFraction': float(((ratio.detach() - 1).abs() > self.config.clipRatio).float().mean()),
                    'activeSamples': int(selected.sum()), 'samples': len(indexes)})
                self.metrics['gradientUpdates'] += 1
                self.metrics['criticGradientUpdates'] += 1
                self.metrics['actorGradientUpdates'] += int(selected.any())

    def train(self, progress=None, *, stopCheck=None, progressEvery=100, reservedScenarios=(),
              resumeBatch=None, episodeSeeds=None, potentialSeconds=None, stepReward=None, episodeReleases=None):
        if resumeBatch is not None and (self.config.demonstrationEpisodes or self.config.communication):
            raise ValueError('Batch recovery is limited to teacher-free silent training')
        if self.config.demonstrationEpisodes:
            self.warmStart()
            if progress:
                progress(self, 'warmStart')
        if progressEvery < 1:
            raise ValueError("progressEvery must be positive")
        self.pendingBatch = batch = [] if resumeBatch is None else resumeBatch
        firstEpisode = 0 if resumeBatch is None else len(self.history)
        self.partialEpisode = None
        for episode in range(firstEpisode, self.config.episodes):
            if stopCheck:
                stopCheck()
            started = time.perf_counter()
            inkyRelease, clydeRelease = (0, 1) if episodeReleases is None else episodeReleases[episode]
            config = EnvironmentConfig(mazeIndex=episode % 2, maxEpisodeSteps=self.config.maxEpisodeSteps,
                                       ghostCapturePenaltySeconds=self.config.capturePenaltySeconds,
                                       inkyReleaseSeconds=inkyRelease, clydeReleaseSeconds=clydeRelease)
            environment = PacmanEnvironment(config)
            self.team.reset()
            rows = []
            rewards = []
            seed = int(self.rng.integers(0, 2**31))
            if episodeSeeds is None:
                while (config.mazeIndex, seed) in reservedScenarios:
                    seed = int(self.rng.integers(0, 2**31))
            else:
                seed = episodeSeeds[episode]
                if (config.mazeIndex, seed) in reservedScenarios:
                    raise ValueError('Scheduled training reset overlaps a reserved scenario')
            self.partialEpisode = {'episode': episode, 'mazeIndex': config.mazeIndex,
                                   'environmentSeed': seed, 'rows': rows, 'rewards': rewards}
            try:
                observations, _ = environment.reset(seed)
                if isinstance(self.pacman, PacmanTimePolicy):
                    self.pacman.reset()
                previousPotential = initialPotential = potentialSeconds(observations['pacman'], config) if potentialSeconds else 0.0
                totalBonus = 0.0
                respawnBonuses = []
                environmentScore = 0.0
                while True:
                    if stopCheck:
                        stopCheck()
                    actions = self.team.selectActions(observations)
                    rows.append(self.team.lastDecision)
                    observations, _, terminated, truncated, info = environment.step(self.pacman.selectAction(observations['pacman']), actions)
                    taskReward = getGhostLearningReward(info, config)
                    if stepReward is not None:
                        environmentScore += taskReward
                        taskReward = stepReward(info, config)
                    if potentialSeconds:
                        following = 0.0 if terminated or truncated else potentialSeconds(observations['pacman'], config)
                        bonus = following - previousPotential
                        totalBonus += bonus
                        previousPotential = following
                        taskReward += bonus
                        if info.lifeLost and not (terminated or truncated):
                            respawnBonuses.append(bonus)
                    rewards.append(taskReward / 10)
                    self.partialEpisode['state'] = observations['pacman'].state
                    if terminated or truncated:
                        break
                advantages, targets = getAdvantages(rewards, [row['value'] for row in rows], self.config.gaeLambda)
                for row, advantage, target in zip(rows, advantages, targets):
                    row['advantage'] = float(advantage)
                    row['target'] = float(target)
                batch.extend(rows)
                movementChoices = [int((row['masks'].sum(axis=1) > 1).sum()) for row in rows]
                episodeMetrics = {'simulationFrames': len(rows),
                                  'movementChoiceFrames': sum(count > 0 for count in movementChoices),
                                  'ghostMovementChoices': sum(movementChoices),
                                  'messageDecisionFrames': sum(bool(row['messageReady']) for row in rows)}
                for name, count in episodeMetrics.items():
                    self.metrics[name] += count
                self.history.append({'episode': episode, 'mazeIndex': config.mazeIndex, 'environmentSeed': seed, **asdict(info),
                                     'teamScoreSeconds': sum(rewards) * 10 - totalBonus,
                                     **episodeMetrics,
                                     'episodeWallSeconds': time.perf_counter() - started})
                if stepReward is not None:
                    self.history[-1].update(teamScoreSeconds=environmentScore,
                                            trainingReturnSeconds=sum(rewards) * 10)
                if episodeReleases is not None:
                    self.history[-1]['ghostReleaseSeconds'] = [inkyRelease, clydeRelease]
                if potentialSeconds:
                    if not math.isclose(totalBonus, -initialPotential, abs_tol=1e-8):
                        raise ArithmeticError('Position bonuses did not telescope over the episode')
                    self.history[-1].update(initialPotentialSeconds=initialPotential, shapingSeconds=totalBonus,
                                            respawnBonusesSeconds=respawnBonuses)
            finally:
                environment.close()
            self.partialEpisode = None
            if (episode + 1) % self.config.batchEpisodes == 0 or episode + 1 == self.config.episodes:
                self.update(batch, stopCheck=stopCheck)
                batch.clear()
            if progress and (episode + 1) % progressEvery == 0:
                progress(self, 'ppo')
        if hashlib.sha256(self.pacmanCheckpoint.read_bytes()).hexdigest() != self.pacmanHash:
            raise RuntimeError('Frozen Pac-Man checkpoint changed')
        return self.history

    def saveCheckpoint(self, path):
        self.team.saveCheckpoint(path, {'trainingConfig': asdict(self.config), 'pacmanCheckpoint': self.pacmanCheckpoint.as_posix(),
            'pacmanCheckpointHash': self.pacmanHash, 'pacmanPolicyVersion': self.pacmanVersion,
            'discount': 1.0, 'returnScaleSeconds': 10.0,
            'demonstrationAssisted': self.config.demonstrationEpisodes > 0,
            'communicationEnabled': self.config.communication,
            'trainingMetrics': dict(self.metrics),
            'messageSemantics': ['cover exit A', 'cover exit B', 'no reservation']})
