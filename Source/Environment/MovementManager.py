"""Authoritative execution of external actions under maze movement restrictions."""
from dataclasses import dataclass
import math

from Game.constants import PORTAL
from Game.nodes import Node
from .Action import Action, ACTION_ORDER


@dataclass
class Actor:
    agentId: str
    name: int
    node: Node
    target: Node
    position: tuple[float, float]
    direction: Action = Action.STAY
    pendingReverse: bool = False

    @property
    def decisionReady(self) -> bool:
        return self.node is self.target


class MovementManager:
    def legalActions(self, actor: Actor) -> tuple[Action, ...]:
        """Ghosts cannot voluntarily stop or reverse; Pac-Man can hold or reverse."""
        isPacman = actor.agentId == "pacman"
        if not actor.decisionReady:
            if isPacman:
                return (actor.direction, Action(-actor.direction), Action.STAY)
            return (actor.direction,)
        directions = tuple(action for action in ACTION_ORDER[:-1]
                           if actor.node.neighbors[action] is not None
                           and actor.name in actor.node.access[action])
        if isPacman:
            return directions + (Action.STAY,)
        reverse = Action(-actor.direction)
        if actor.pendingReverse and reverse in directions:
            return (reverse,)
        forward = tuple(action for action in directions if action != reverse)
        return forward or directions or (Action.STAY,)

    def move(self, actor: Actor, action: Action, distance: float) -> bool:
        """Advance one fixed step; return whether a portal teleported the actor."""
        if actor.decisionReady:
            if action == Action.STAY:
                return False
            actor.direction = action
            actor.target = actor.node.neighbors[action]
            actor.pendingReverse = False
        elif actor.agentId == "pacman" and action == -actor.direction:
            actor.node, actor.target = actor.target, actor.node
            actor.direction = action
        target = actor.target.position.asTuple()
        remaining = math.dist(actor.position, target)
        if remaining <= distance:
            actor.position = target
            actor.node = actor.target
            if actor.node.neighbors[PORTAL] is not None:
                actor.node = actor.node.neighbors[PORTAL]
                actor.position = actor.node.position.asTuple()
                actor.target = actor.node
                return True
            actor.target = actor.node
        else:
            ratio = distance / remaining
            actor.position = tuple(start + (end - start) * ratio
                                   for start, end in zip(actor.position, target))
        return False
