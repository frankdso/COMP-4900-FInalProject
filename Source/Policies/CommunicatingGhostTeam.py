"""Shared neural movement/message actors and a centralized team-value critic."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from Source.Environment.Action import ACTION_ORDER
from Source.Environment.PacmanEnvironment import GHOST_IDS
from Source.Communication.MessageBus import MessageBus
from Source.Communication.GhostFeatures import (getSenderFeatures, getGhostActionFeatures, getCriticFeatures,
    SENDER_FEATURE_COUNT, ACTOR_FEATURE_COUNT, CRITIC_FEATURE_COUNT)


def makeNetwork(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, outputs))


class CommunicatingGhostTeam:
    VERSION = 'shared-intent-ppo-central-critic-v2'

    def __init__(self, seed=0, communicationMode='normal', deterministic=False, collectDecision=True):
        if communicationMode not in ('normal', 'silent', 'shuffled'):
            raise ValueError('Unknown communication intervention')
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        self.actor = makeNetwork(ACTOR_FEATURE_COUNT, 1)
        self.sender = makeNetwork(SENDER_FEATURE_COUNT, 3)
        self.critic = makeNetwork(CRITIC_FEATURE_COUNT, 1)
        self.actionRng = np.random.default_rng(seed)
        self.messageRng = np.random.default_rng(seed + 1)
        self.shuffleRng = np.random.default_rng(seed + 2)
        self.communicationMode = communicationMode
        self.deterministic = deterministic
        self.collectDecision = collectDecision
        self.messageEverySteps = 15
        self.bus = MessageBus()
        self.reset()

    @property
    def messages(self):
        return self.bus.getIntents()

    def reset(self):
        self.bus.reset()
        self.nextMessageStep = 0
        self.lastLives = None
        self.lastDecision = None

    def choose(self, probabilities, rng):
        probabilities = np.asarray(probabilities, dtype=np.float64)
        probabilities /= probabilities.sum()
        return int(np.argmax(probabilities)) if self.deterministic else int(rng.choice(len(probabilities), p=probabilities))

    def selectActions(self, observations):
        state = observations['blinky'].state
        if self.lastLives != state.lives:
            self.reset()
            self.lastLives = state.lives
        priorMessages = self.messages
        criticFeatures = getCriticFeatures(observations['blinky'], priorMessages) if self.collectDecision else None
        messageReady = state.stepCount >= self.nextMessageStep
        senderFeatures = (np.stack([getSenderFeatures(observations[name], priorMessages) for name in GHOST_IDS])
                          if messageReady else np.zeros((4, SENDER_FEATURE_COUNT), dtype=np.float32))
        sampledMessages = np.array(priorMessages)
        oldLogProbability = 0.0
        if messageReady:
            with torch.no_grad():
                logits = self.sender(torch.tensor(senderFeatures.tolist(), dtype=torch.float32))
                probabilities = torch.softmax(logits, dim=-1).tolist()
            sampledMessages = np.array([self.choose(row, self.messageRng) for row in probabilities])
            if self.communicationMode != 'silent':
                oldLogProbability += sum(np.log(max(probabilities[index][intent], 1e-30)) for index, intent in enumerate(sampledMessages))
            delivered = sampledMessages.copy()
            if self.communicationMode == 'silent':
                delivered.fill(2)
            elif self.communicationMode == 'shuffled':
                delivered = delivered[self.shuffleRng.permutation(4)]
            self.bus.publish(delivered, state.stepCount)
            self.nextMessageStep = state.stepCount + self.messageEverySteps
        actorFeatures = []
        masks = []
        indexes = []
        active = messageReady and self.communicationMode != 'silent'
        for name in GHOST_IDS:
            observation = observations[name]
            mask = np.array(observation.actionMask, dtype=bool)
            if mask.sum() == 1:
                features = np.zeros((5, ACTOR_FEATURE_COUNT), dtype=np.float32)
                index = int(np.flatnonzero(mask)[0])
            else:
                features, mask = getGhostActionFeatures(observation, self.messages)
                with torch.no_grad():
                    logits = self.actor(torch.tensor(features.tolist(), dtype=torch.float32)).flatten()
                    probabilities = torch.softmax(logits.masked_fill(~torch.tensor(mask.tolist()), -1e9), dim=0).tolist()
                index = self.choose(probabilities, self.actionRng)
                oldLogProbability += np.log(max(probabilities[index], 1e-30))
                active = True
            actorFeatures.append(features)
            masks.append(mask)
            indexes.append(index)
        if self.collectDecision:
            with torch.no_grad():
                value = float(self.critic(torch.tensor(criticFeatures.tolist(), dtype=torch.float32)).item())
            self.lastDecision = {'actorFeatures': np.stack(actorFeatures), 'masks': np.stack(masks), 'actions': np.array(indexes),
                'senderFeatures': senderFeatures, 'sampledMessages': sampledMessages,
                'messageReady': messageReady and self.communicationMode != 'silent',
                'criticFeatures': criticFeatures, 'oldLogProbability': oldLogProbability, 'value': value, 'active': active}
        return [ACTION_ORDER[index] for index in indexes]

    def saveCheckpoint(self, path, metadata):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'policyVersion': self.VERSION, 'actor': self.actor.state_dict(), 'sender': self.sender.state_dict(),
                    'critic': self.critic.state_dict(), 'messageEverySteps': self.messageEverySteps,
                    'actorFeatureCount': ACTOR_FEATURE_COUNT, 'senderFeatureCount': SENDER_FEATURE_COUNT,
                    'criticFeatureCount': CRITIC_FEATURE_COUNT,
                    'metadata': metadata}, path)

    @classmethod
    def loadCheckpoint(cls, path, seed=0, communicationMode='normal', deterministic=False):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if (checkpoint['policyVersion'] != cls.VERSION or checkpoint['actorFeatureCount'] != ACTOR_FEATURE_COUNT
                or checkpoint['senderFeatureCount'] != SENDER_FEATURE_COUNT or checkpoint['criticFeatureCount'] != CRITIC_FEATURE_COUNT):
            raise ValueError('Incompatible communicating ghost checkpoint')
        team = cls(seed, communicationMode, deterministic, collectDecision=False)
        for name in ('actor', 'sender', 'critic'):
            getattr(team, name).load_state_dict(checkpoint[name])
            getattr(team, name).eval()
        team.messageEverySteps = checkpoint['messageEverySteps']
        return team, checkpoint['metadata']
