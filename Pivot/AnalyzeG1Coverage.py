"""Audit whether a legal ghost move could prevent a recorded P0 escape."""

import argparse
from collections import deque
from copy import copy
import json
import math
from pathlib import Path

import torch

from Game import constants
from Game.nodes import Node
from Pivot.RunG1Pilot import writeJson
from Source.Environment.Action import Action
from Source.Environment.CollisionManager import CollisionManager
from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.MovementManager import Actor, MovementManager
from Source.Environment.PacmanEnvironment import PacmanEnvironment
from Source.Evaluation.PacmanTimeEvaluation import runTimeEpisode
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy


GHOST_NAMES = (constants.BLINKY, constants.PINKY, constants.INKY, constants.CLYDE)
HORIZON_FRAMES = (15, 30, 60)
MOVEMENT = MovementManager()


def buildNodes(connections):
    nodes = {point: Node(*point) for edge in connections for point in (edge.origin, edge.destination)}
    for edge in connections:
        nodes[edge.origin].neighbors[edge.direction] = nodes[edge.destination]
    return nodes


def updateAccess(nodes, connections, agentId, name):
    for edge in connections:
        if edge.direction != constants.PORTAL:
            nodes[edge.origin].access[edge.direction] = [name] if agentId in edge.allowedAgents else []


def ghostKey(actor):
    return (actor.node.position.asTuple(), actor.target.position.asTuple(), actor.position,
            actor.direction, actor.pendingReverse)


def findInterception(observations, trace, ghostIndex, frameDistance):
    start = observations[0].state.agents[ghostIndex + 1]
    nodes = buildNodes(observations[0].connections)
    name = GHOST_NAMES[ghostIndex]
    initial = Actor(start.agentId, name, nodes[start.node], nodes[start.target], start.position,
                    start.direction, start.pendingReverse)
    factual = copy(initial)
    frontier = {ghostKey(initial): (initial, ())}
    earliest = None
    for before, after in zip(observations, observations[1:]):
        priorState, nextState = before.state, after.state
        updateAccess(nodes, before.connections, start.agentId, name)
        pacmanBefore, pacmanAfter = (state.agents[0].position for state in (priorState, nextState))
        pacmanPortal = math.dist(pacmanBefore, pacmanAfter) > frameDistance + 1e-6
        reversal = priorState.modeIndex != nextState.modeIndex

        logged = Action(trace[nextState.stepCount - 1]['ghostActions'][ghostIndex])
        assert logged in MOVEMENT.legalActions(factual)
        MOVEMENT.move(factual, logged, frameDistance)
        factual.pendingReverse |= reversal
        expected = nextState.agents[ghostIndex + 1]
        assert ghostKey(factual) == (expected.node, expected.target, expected.position, expected.direction,
                                    expected.pendingReverse)

        nextFrontier = {}
        for actor, actions in frontier.values():
            for action in MOVEMENT.legalActions(actor):
                candidate = copy(actor)
                ghostPortal = MOVEMENT.move(candidate, action, frameDistance)
                candidate.pendingReverse |= reversal
                pStart, gStart = ((pacmanAfter, candidate.position) if pacmanPortal or ghostPortal
                                  else (pacmanBefore, actor.position))
                route = (*actions, action)
                if CollisionManager.isContact(pStart, pacmanAfter, gStart, candidate.position):
                    earliest = (nextState.stepCount, route)
                    break
                nextFrontier.setdefault(ghostKey(candidate), (candidate, route))
            if earliest is not None:
                break
        if earliest is not None:
            return earliest
        frontier = nextFrontier
    return None


def verifyInterception(case, trace, config, startStep, ghostIndex, witness):
    endStep, actions = witness
    environment = PacmanEnvironment(config)
    try:
        environment.reset(case['environmentSeed'])
        for frame in trace[:endStep]:
            step = frame['step']
            ghosts = [Action(value) for value in frame['ghostActions']]
            if step > startStep:
                ghosts[ghostIndex] = actions[step - startStep - 1]
            observations, _, _, _, info = environment.step(Action(frame['pacmanAction']), ghosts)
            if step < endStep:
                assert observations['pacman'].state.lives == frame['state']['lives']
        assert info.lifeLost and info.stepCount == endStep
    finally:
        environment.close()


def auditCase(case, expected, pacman, checkpoint):
    snapshots = deque(maxlen=max(HORIZON_FRAMES) + 1)
    config = EnvironmentConfig(mazeIndex=case['mazeIndex'])

    def collect(_, observations):
        snapshots.append(observations['pacman'])

    replay = runTimeEpisode(case, pacman, 'frozenLearned', renderer=collect, recordTrace=True,
                            opponentCheckpoint=checkpoint)
    for key in ('outcome', 'stepCount', 'captures'):
        assert replay[key] == expected[key], (case['episodeId'], key)
    final = snapshots[-1].state
    lastLife = [obs for obs in snapshots if obs.state.lives == final.lives]
    frameDistance = config.stepSeconds * config.speedPixelsPerSecond
    windows = {}
    for width in HORIZON_FRAMES:
        approach = lastLife[-(width + 1):]
        startStep = approach[0].state.stepCount
        witnesses = {}
        for ghostIndex, ghost in enumerate(final.agents[1:]):
            witness = findInterception(approach, replay['trace'], ghostIndex, frameDistance)
            if witness is not None:
                verifyInterception(case, replay['trace'], config, startStep, ghostIndex, witness)
                witnesses[ghost.agentId] = witness[0]
        windows[width] = {'framesObserved': final.stepCount - startStep, 'interceptingGhosts': witnesses}
    exitIndex = min(range(len(final.exits)), key=lambda i: math.dist(final.agents[0].position, final.exits[i]))
    return {**case, 'escapeFrame': final.stepCount, 'captures': expected['captures'],
            'exitUsed': final.exits[exitIndex], 'windows': windows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    cases = json.loads((args.run / 'Cost2/DevelopmentCases.json').read_text(encoding='utf-8'))
    expected = json.loads((args.run / 'InterruptedDiagnostic/Cost2Cases.json').read_text(encoding='utf-8'))
    plan = json.loads((args.run / 'Cost2/Plan.json').read_text(encoding='utf-8'))
    torch.set_num_threads(1)
    pacman, _ = PacmanTimePolicy.loadCheckpoint(Path(plan['profile']['p0Checkpoint']))
    checkpoint = args.run / 'Cost2/Episode316.pt'
    audit = []
    for case, row in zip(cases, expected, strict=True):
        assert all(row[key] == value for key, value in case.items())
        if row['outcome'] == 'escaped':
            audit.append(auditCase(case, row, pacman, checkpoint))
            writeJson(args.output / 'Escapes.json', audit)
            print(f'Audited escape {len(audit)} (case {case["episodeId"]})', flush=True)
    print(f'Reproduced and audited {len(audit)} escapes.', flush=True)


if __name__ == '__main__':
    main()
