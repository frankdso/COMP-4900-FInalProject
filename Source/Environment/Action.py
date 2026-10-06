"""Canonical actions retain the imported game's direction encoding."""
from enum import IntEnum


class Action(IntEnum):
    STAY = 0
    UP = 1
    DOWN = -1
    LEFT = 2
    RIGHT = -2


ACTION_ORDER = (Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT, Action.STAY)
