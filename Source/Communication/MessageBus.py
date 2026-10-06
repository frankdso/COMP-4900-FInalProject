"""Immutable, simultaneous intent broadcasts for the four ghost agents."""
from dataclasses import dataclass
from Source.Environment.PacmanEnvironment import GHOST_IDS


@dataclass(frozen=True)
class TeamMessage:
    sender: str
    intent: int  # 0: cover first exit; 1: cover second exit; 2: no reservation.
    step: int


class MessageBus:
    def __init__(self):
        self.reset()

    def reset(self):
        self.messages = tuple(TeamMessage(name, 2, -1) for name in GHOST_IDS)

    def publish(self, intents, step):
        if len(intents) != 4 or any(value not in (0, 1, 2) for value in intents):
            raise ValueError('Exactly four valid message intents are required')
        if step < 0 or step < max(message.step for message in self.messages):
            raise ValueError('Messages cannot travel backwards in time')
        # Replace all messages together; no agent sees a partial new broadcast.
        self.messages = tuple(TeamMessage(name, int(intent), step) for name, intent in zip(GHOST_IDS, intents))

    def getIntents(self):
        return tuple(message.intent for message in self.messages)
