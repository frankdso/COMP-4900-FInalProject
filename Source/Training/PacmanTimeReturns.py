"""Undiscounted multi-decision targets, including captures without termination."""
from __future__ import annotations
from typing import TYPE_CHECKING, Sequence
from dataclasses import replace

if TYPE_CHECKING:
    from Source.Training.PacmanTimeTrainer import TimeTransition


def combineTimeTransitions(transitions: Sequence[TimeTransition]) -> TimeTransition:
    """Sum a valid prefix; only the final observation is used for bootstrapping.

    Captures are ordinary transitions when lives remain. A prefix never crosses
    an episode terminal into the next reset; callers flush pending prefixes.
    """
    if not transitions:
        raise ValueError('Cannot combine an empty transition prefix')
    if any(row.terminal for row in transitions[:-1]):
        raise ValueError('A return prefix cannot cross an episode boundary')
    first = transitions[0]
    last = transitions[-1]
    return replace(first, reward=sum(row.reward for row in transitions),
                   nextFeatures=last.nextFeatures, nextMask=last.nextMask, terminal=last.terminal)
