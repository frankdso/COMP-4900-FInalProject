"""Select an explicitly illustrative clean trajectory and inspect message use."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import statistics
import numpy as np
import torch
from Game.mazedata import Maze1, Maze2
from Game.constants import TILEWIDTH, TILEHEIGHT
from Source.Communication.GhostFeatures import getGhostActionFeatures
from Source.Environment.Action import ACTION_ORDER, Action
from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanEnvironment import PacmanEnvironment, GHOST_IDS
from Source.Evaluation.BehaviorMetrics import BehaviorMetrics
from Source.Policies.CommunicatingGhostTeam import CommunicatingGhostTeam
from Source.Policies.PlanningDQNPacmanPolicy import loadEscapingPacman
from Source.Policies.HeuristicPacmanPolicy import HeuristicPacmanPolicy
from Source.Policies.RouteGhostPolicy import getRouteDistances
from Tools.RunGhostReplication import writeJson


def getMessageEffect(team, observation):
    actual, mask = getGhostActionFeatures(observation, team.messages)
    muted, _ = getGhostActionFeatures(observation, (2, 2, 2, 2))
    with torch.no_grad():
        probabilities = []
        for features in (actual, muted):
            values = team.actor(torch.tensor(features.tolist(), dtype=torch.float32)).flatten()
            probabilities.append(torch.softmax(values.masked_fill(~torch.tensor(mask.tolist()), -1e9), dim=0).tolist())
    first, second = map(np.array, probabilities)
    return {'agent': observation.agentId, 'totalVariation': float(np.abs(first - second).sum() / 2),
            'preferredActionChanged': int(np.argmax(first)) != int(np.argmax(second))}


def getAvoidanceEvent(observation, action):
    if not observation.state.ghostsEnabled:
        return None
    actor = observation.state.agents[0]
    nearest = min(math.dist(actor.position, ghost.position) for ghost in observation.state.agents[1:])
    if actor.direction != Action.STAY and action == -actor.direction and nearest <= 64:
        return {'kind': 'nearGhostReversal', 'step': observation.state.stepCount,
                'position': actor.position, 'nearestGhostPixels': nearest}
    if not actor.decisionReady:
        return None
    routes = [getRouteDistances(observation.connections, 'pacman', exit) for exit in observation.state.exits]
    choices = []
    for candidate, allowed in zip(ACTION_ORDER, observation.actionMask):
        if not allowed or candidate == Action.STAY:
            continue
        edge = next(edge for edge in observation.connections if edge.origin == actor.node
                    and edge.direction == int(candidate) and 'pacman' in edge.allowedAgents)
        remaining = math.dist(actor.position, edge.destination) + min(route.get(edge.destination, 1792) for route in routes)
        clearance = min(HeuristicPacmanPolicy.distanceToSegment(ghost.position, actor.position, edge.destination)
                        for ghost in observation.state.agents[1:])
        choices.append((remaining, candidate, clearance))
    shortest = min(choices)
    chosen = next((row for row in choices if row[1] == action), None)
    if shortest[2] < 48 and (action == Action.STAY or chosen and chosen[0] > shortest[0] + 16):
        return {'kind': 'detourNearOccupiedShorterCorridor', 'step': observation.state.stepCount,
                'position': actor.position, 'shorterCorridorClearancePixels': shortest[2],
                'extraGeometricRoutePixels': chosen[0] - shortest[0] if chosen else None}
    return None


def getTunnelAnalysis(trace, mazeIndex, avoidanceEvents):
    """Observed wraps only; skip capture/respawn frames to avoid false teleports."""
    specification = (Maze1, Maze2)[mazeIndex]()
    pairs = [tuple((x * TILEWIDTH, y * TILEHEIGHT) for x, y in pair)
             for pair in specification.portalPairs.values()]
    events = []
    for before, after in zip(trace, trace[1:]):
        if before['state']['lives'] != after['state']['lives']:
            continue
        for previous, current in zip(before['state']['agents'], after['state']['agents']):
            if math.dist(previous['position'], current['position']) <= 216:
                continue
            match = next(((origin, destination) for pair in pairs for origin, destination in (pair, pair[::-1])
                          if math.dist(previous['position'], origin) <= 4 and tuple(current['position']) == destination), None)
            if match is None:
                raise RuntimeError('Unexpected large jump outside configured tunnels')
            event = {'agent': current['agentId'], 'step': after['state']['stepCount'],
                     'fromEndpoint': match[0], 'toEndpoint': match[1]}
            if current['agentId'] == 'pacman':
                event['nearestGhostAtLandingPixels'] = min(math.dist(current['position'], ghost['position'])
                                                           for ghost in after['state']['agents'][1:])
                event['avoidanceEventsWithinTwoSeconds'] = sum(event['step'] <= other['step'] <= event['step'] + 60
                                                               for other in avoidanceEvents)
            events.append(event)
    return {'observedWraps': events,
            'countsByAgent': {name: sum(event['agent'] == name for event in events) for name in ('pacman', *GHOST_IDS)},
            'interpretation': 'Landing proximity and subsequent avoidance are associations, not proof of learned tunnel interception'}


def inspectCase(case, pacmanCheckpoint, ghostCheckpoint, mode, maxSteps, ghostsEnabled=True):
    pacman, _ = loadEscapingPacman(pacmanCheckpoint)
    ghosts, _ = CommunicatingGhostTeam.loadCheckpoint(ghostCheckpoint, case['ghostSeed'], mode)
    environment = PacmanEnvironment(EnvironmentConfig(mazeIndex=case['mazeIndex'], maxEpisodeSteps=maxSteps, ghostsEnabled=ghostsEnabled,
                                   ghostCapturePenaltySeconds=2.0))
    effects, events, trace = [], [], []
    behavior = BehaviorMetrics()
    transmissions, balanced = 0, 0
    try:
        observations, _ = environment.reset(case['environmentSeed'])
        while True:
            observation = observations['pacman']
            action = pacman.selectAction(observation)
            behavior.recordAction(observation, action, environment.config.speedPixelsPerSecond * environment.config.stepSeconds)
            ghostActions = ghosts.selectActions(observations)
            if mode == 'normal':
                for name in GHOST_IDS:
                    if sum(observations[name].actionMask) > 1:
                        effects.append(getMessageEffect(ghosts, observations[name]))
            if ghosts.bus.messages[0].step == observation.state.stepCount:
                transmissions += 1
                balanced += ghosts.messages.count(0) == ghosts.messages.count(1) == 2
            event = getAvoidanceEvent(observation, action)
            if event:
                events.append({**event, 'messages': ghosts.messages})
            observations, _, terminated, truncated, info = environment.step(action, ghostActions)
            if info.captures == 0:
                behavior.captureFreeSteps += 1
            trace.append({'state': asdict(environment.getGlobalState()), 'messages': ghosts.messages,
                          'pacmanAction': int(action), 'ghostActions': [int(value) for value in ghostActions]})
            if terminated or truncated:
                break
        return {'case': case, 'mode': mode, 'ghostsEnabled': ghostsEnabled, 'info': asdict(info),
                'behavior': asdict(behavior), 'avoidanceEvents': events,
                'transmissions': transmissions, 'balancedTwoPerExitTransmissions': balanced,
                'messageActionEffects': {'decisions': len(effects),
                    'meanTotalVariation': statistics.mean(row['totalVariation'] for row in effects) if effects else None,
                    'changedPreferredActionDecisions': sum(row['preferredActionChanged'] for row in effects)},
                'tunnelAnalysis': getTunnelAnalysis(trace, case['mazeIndex'], events),
                'trace': trace}
    finally:
        environment.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', type=Path, default=Path('Artifacts/CommunicatingGhosts'))
    parser.add_argument('--training-seed', type=int, default=12000, help='Prespecified first seed; do not pick best model')
    parser.add_argument('--output', type=Path, default=Path('Artifacts/VisualTests/LearnedCommunicationBlocking'))
    args = parser.parse_args()
    plan = json.loads((args.experiment / 'Plan.json').read_text(encoding='utf-8'))
    report = json.loads((args.experiment / 'Report.json').read_text(encoding='utf-8'))
    normal = report['results'][f'{args.training_seed}-normal']['episodes']
    control = {row['episodeId']: row for row in report['results'][f'{args.training_seed}-noCommunication']['episodes']}
    muted = {row['episodeId']: row for row in report['results'][f'{args.training_seed}-muted']['episodes']}
    clean = [row for row in normal if row['outcome'] == 'escaped' and row['captures'] == 0
             and all(other[row['episodeId']]['outcome'] == 'escaped' and other[row['episodeId']]['captures'] == 0
                     for other in (control, muted))]
    if not clean:
        raise RuntimeError('No matched capture-free escape illustration; do not present captures as clean blocking')
    selected = max(clean, key=lambda row: min(row['elapsedSeconds'] - other[row['episodeId']]['elapsedSeconds']
                                            for other in (control, muted)))
    case = {key: selected[key] for key in ('episodeId', 'mazeIndex', 'environmentSeed', 'ghostSeed', 'exitColumns')}
    pacman = Path(plan['pacmanCheckpoint'])
    communication = args.experiment / f'Seed{args.training_seed}' / 'Communication' / 'FinalGhosts.pt'
    silent = args.experiment / f'Seed{args.training_seed}' / 'NoCommunication' / 'FinalGhosts.pt'
    summaries = {}
    for name, checkpoint, mode in [('normal', communication, 'normal'), ('muted', communication, 'silent'),
                                   ('shuffled', communication, 'shuffled'), ('noCommunication', silent, 'silent'),
                                   ('solo', communication, 'silent')]:
        result = inspectCase(case, pacman, checkpoint, mode, selected['config']['maxEpisodeSteps'], name != 'solo')
        writeJson(args.output / f'{name}.json', result)
        summaries[name] = {key: value for key, value in result.items() if key != 'trace'}
    expected = selected
    actual = summaries['normal']['info']
    if any(actual[key] != expected[key] for key in ('outcome', 'captures', 'elapsedSeconds')):
        raise RuntimeError('Selected trajectory did not reproduce')
    writeJson(args.output / 'Summary.json', {'selection': 'Largest minimum capture-free time gain over both muted and separately trained silent controls in first prespecified training seed; selected illustration, not average performance',
              'summaries': summaries, 'limitations': ['Conditional clean subset', 'Occupied corridor events are association, not causal proof',
              'Muted inputs can be out of distribution', 'Semantic intents and planner demonstrations were supplied']})
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == '__main__':
    main()
