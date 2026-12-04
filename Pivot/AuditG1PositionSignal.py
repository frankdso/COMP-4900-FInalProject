"""Check an observation-only exit positioning score against recorded legal interceptions."""

import argparse
from collections import Counter, deque
import hashlib
import heapq
from itertools import permutations
import json
import math
from pathlib import Path

import torch

from Game import constants
from Pivot.AnalyzeG1Coverage import GHOST_NAMES, MOVEMENT, auditCase, buildNodes, updateAccess
from Pivot.RunG1Pilot import writeJson
from Source.Environment.Action import Action
from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.MovementManager import Actor
from Source.Environment.PacmanEnvironment import PacmanEnvironment
from Source.Evaluation.BaselineEvaluation import buildEpisodeSuite
from Source.Evaluation.PacmanTimeEvaluation import getGhostActions, makeOpponent, runTimeEpisode
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy


LOOKBACK = 60
G1_HASH = 'facdd05a25aa9dfc72230fa6fd2a4edd8380848227fac83ca7331b0fe0de9d5e'


def arrivalFrames(snapshot, name, nodes, approaches, exits, frameDistance):
    """Earliest node arrivals with today's access and the next mandatory reversal."""
    isPacman = snapshot.agentId == 'pacman'
    queue = []
    best = {}
    arrivals = {}

    def enqueue(frames, node, direction, reverse):
        key = (node.position.asTuple(), direction, reverse)
        if frames < best.get(key, math.inf):
            best[key] = frames
            heapq.heappush(queue, (frames, *key))

    def arrive(start, destination, direction, reverse, elapsed):
        frames = math.ceil(math.dist(start, destination.position.asTuple()) / frameDistance)
        end = destination.neighbors[constants.PORTAL] or destination
        enqueue(elapsed + frames, end, direction, reverse)

    if snapshot.decisionReady:
        enqueue(0, nodes[snapshot.node], snapshot.direction, snapshot.pendingReverse)
    else:
        arrive(snapshot.position, nodes[snapshot.target], snapshot.direction, snapshot.pendingReverse, 0)
        if isPacman:
            arrive(snapshot.position, nodes[snapshot.node], Action(-snapshot.direction), False, 0)

    while queue and len(arrivals) < len(approaches):
        elapsed, position, direction, reverse = heapq.heappop(queue)
        if elapsed != best[position, direction, reverse]:
            continue
        if position in approaches:
            arrivals.setdefault(position, elapsed)
        if isPacman and position in exits:
            continue
        node = nodes[position]
        actor = Actor(snapshot.agentId, name, node, node, position, direction, reverse)
        for action in MOVEMENT.legalActions(actor):
            if action != Action.STAY:
                arrive(position, node.neighbors[action], action, False, elapsed)
    return [arrivals.get(point) for point in approaches]


def positionScore(observation, config):
    """Score both exit mouths before the eventual outcome or route is known."""
    state = observation.state
    approaches = []
    for exitPoint in state.exits:
        origins = {edge.origin for edge in observation.connections
                   if edge.destination == exitPoint and 'pacman' in edge.allowedAgents}
        if len(origins) != 1:
            raise ValueError('Expected a unique approach per exit')
        approaches.append(origins.pop())
    nodes = buildNodes(observation.connections)
    times = []
    for actor, name in zip(state.agents, (constants.PACMAN, *GHOST_NAMES), strict=True):
        updateAccess(nodes, observation.connections, actor.agentId, name)
        times.append(arrivalFrames(actor, name, nodes, approaches, state.exits,
                                   config.speedPixelsPerSecond * config.stepSeconds))
    if None in times[0]:
        raise ValueError('Unreachable Pac-Man approach')
    margins = [[pac - ghost if ghost is not None else -math.inf
                for pac, ghost in zip(times[0], row)] for row in times[1:]]
    scores = [[max(-1.0, min(1.0, value * config.stepSeconds / 2)) for value in row]
              for row in margins]
    team = max((scores[left][0] + scores[right][1]) / 2 for left, right in permutations(range(4), 2))
    return {'step': state.stepCount, 'lives': state.lives, 'exits': state.exits,
            'arrivalFrames': times, 'teamScore': team,
            'possiblyCovered': [max(column) >= 0 for column in zip(*margins)]}


def choiceScores(case, pacman, checkpoint):
    """Replay a single decision with one legal action changed in each alternative."""
    config = EnvironmentConfig(mazeIndex=case['mazeIndex'])
    opponent = makeOpponent('frozenLearned', case['ghostSeed'], checkpoint=checkpoint)
    pacman.reset()
    history = []
    env = PacmanEnvironment(config)
    try:
        observations, _ = env.reset(case['environmentSeed'])
        while True:
            state = observations['pacman'].state
            action = pacman.selectAction(observations['pacman'])
            others = getGhostActions(opponent, observations)
            choices = [i for i, actor in enumerate(state.agents[1:]) if len(actor.legalActions) > 1]
            if state.stepCount >= LOOKBACK and choices:
                break
            observations, _, ended, timeout, _ = env.step(action, others)
            history.append((action, others))
            if ended or timeout:
                return {**case, 'decisions': []}
        decisions = []
        for i in choices:
            actor = state.agents[i + 1]
            scores = {}
            for alternate in actor.legalActions:
                env.reset(case['environmentSeed'])
                for pastAction, pastGhosts in history:
                    env.step(pastAction, pastGhosts)
                moves = list(others)
                moves[i] = alternate
                following, _, ended, timeout, info = env.step(action, moves)
                scores[alternate.name] = (None if ended or timeout or info.lifeLost else
                                          positionScore(following['pacman'], config)['teamScore'])
            decisions.append({'ghost': actor.agentId, 'scores': scores})
        return {**case, 'step': state.stepCount, 'decisions': decisions}
    finally:
        env.close()


def replicationCases():
    cases = []
    groups = Counter()
    for case in buildEpisodeSuite(28, 273641000):
        key = (case['mazeIndex'], tuple(case['exitColumns']))
        if groups[key] < 2:
            cases.append(case)
            groups[key] += 1
    if len(cases) != 14 or set(groups.values()) != {2}:
        raise ValueError('Expected two cases from each of seven layouts')
    return cases


def audit(run, output, choicesOnly=False, replicate=False):
    def read(relative):
        return json.loads((run / relative).read_text(encoding='utf-8'))

    profile = read('Cost2/Plan.json')['profile']
    p0 = Path(profile['p0Checkpoint'])
    ghosts = run / 'Cost2/Episode316.pt'
    for path, expectedHash in ((p0, profile['p0Sha256']), (ghosts, G1_HASH)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expectedHash:
            raise ValueError(f'Unexpected checkpoint at {path}')
    torch.set_num_threads(1)
    pacman, _ = PacmanTimePolicy.loadCheckpoint(p0)
    cases = read('Cost2/DevelopmentCases.json')
    prior = {row['episodeId']: row for row in read('ExitCoverage316/Escapes.json')}
    expected = {row['episodeId']: row for row in read('InterruptedDiagnostic/Cost2Cases.json')}
    output.mkdir(parents=True, exist_ok=False)
    if choicesOnly:
        choices = [choiceScores(case, pacman, ghosts) for case in cases]
        writeJson(output / 'Choices.json', choices)
        return
    counts = Counter()
    rows = []
    if replicate:
        cases = replicationCases()
        writeJson(output / 'Scenarios.json', cases)
    for case in cases:
        config = EnvironmentConfig(mazeIndex=case['mazeIndex'])
        recent = deque(maxlen=LOOKBACK + 1)
        early = None

        def collect(_, observations):
            nonlocal early
            obs = observations['pacman']
            recent.append(obs)
            if obs.state.stepCount == LOOKBACK:
                early = positionScore(obs, config)

        result = runTimeEpisode(case, pacman, 'frozenLearned', renderer=collect, opponentCheckpoint=ghosts)
        if not replicate:
            original = expected[case['episodeId']]
            if any(result[key] != original[key] for key in (*case, 'outcome', 'stepCount', 'captures')):
                raise ValueError(f'Replay mismatch on case {case}')
        row = {**case, 'outcome': result['outcome'], 'atTwoSeconds': early}
        if result['outcome'] == 'escaped':
            label = auditCase(case, result, pacman, ghosts) if replicate else prior[case['episodeId']]
            if replicate:
                writeJson(output / f'Witnesses{case["episodeId"]}.json', label)
            window = label['windows'][LOOKBACK if replicate else str(LOOKBACK)]
            start, end = recent[0].state, recent[-1].state
            if any(label[key] != case[key] for key in case) or end.stepCount != label['escapeFrame']:
                raise ValueError('Prior witness belongs to a different replay')
            if end.stepCount - start.stepCount == LOOKBACK and start.lives == end.lives:
                if window['framesObserved'] != LOOKBACK:
                    raise ValueError('Window mismatch with interception audit')
                prediction = positionScore(recent[0], config)
                exitIndex = start.exits.index(tuple(label['exitUsed']))
                covered = prediction['possiblyCovered'][exitIndex]
                possible = bool(window['interceptingGhosts'])
                category = ('true' if covered == possible else 'false') + ('Positive' if covered else 'Negative')
                counts[category] += 1
                row.update({'beforeEscape': prediction, 'exitIndex': exitIndex, 'legalOpportunity': possible,
                            'category': category})
            else:
                counts['excluded'] += 1
        rows.append(row)
        writeJson(output / 'Cases.json', rows)
    writeJson(output / 'Counts.json', dict(counts))
    print(dict(counts))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--choices-only', action='store_true')
    mode.add_argument('--replicate', action='store_true')
    arguments = parser.parse_args()
    audit(arguments.run, arguments.output, arguments.choices_only, arguments.replicate)
