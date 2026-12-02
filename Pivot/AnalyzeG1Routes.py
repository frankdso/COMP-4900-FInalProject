"""Replay a completed G1 development suite and measure Pac-Man's first life."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

from Source.Environment.Action import Action
from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanTimeFeatures import getPacmanEdges
from Source.Evaluation.PacmanTimeEvaluation import runTimeEpisode
from Source.Policies.HeuristicPacmanPolicy import HeuristicPacmanPolicy
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy
from Source.Policies.RouteGhostPolicy import getRouteDistances


ROOT = Path(__file__).resolve().parents[1]
CASE_FIELDS = ('episodeId', 'mazeIndex', 'environmentSeed', 'ghostSeed', 'exitColumns')


def fileHash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def firstLife(row: dict, connections: tuple, stepSeconds: float) -> dict:
    trace = row['trace']
    capture = next((frame['step'] for frame in trace if frame['state']['lives'] < 5), None)
    end = capture if capture is not None else row['stepCount']
    edges = getPacmanEdges(connections)
    exitRoutes = [getRouteDistances(connections, 'pacman', target) for target in row['exits']]
    detours = []
    for before, after in zip(trace[:end - 1], trace[1:end]):
        state = before['state']
        pacman = state['agents'][0]
        if not pacman['decisionReady']:
            continue
        paths = {action: edges[(pacman['node'], int(action))] for action in pacman['legalActions']
                 if action != Action.STAY and (pacman['node'], int(action)) in edges}
        chosen = Action(after['pacmanAction'])
        if len(paths) < 3 or chosen not in paths:
            continue
        costs = {action: math.dist(pacman['node'], target)
                 + min(route.get(target, math.inf) for route in exitRoutes)
                 for action, target in paths.items()}
        shortest = min(costs, key=costs.get)
        extra = costs[chosen] - costs[shortest]
        if not math.isfinite(extra) or extra < 16 - 1e-6:
            continue
        target = paths[shortest]
        ghosts = state['agents'][1:]
        ghost = min(ghosts, key=lambda agent: HeuristicPacmanPolicy.distanceToSegment(
            agent['position'], pacman['node'], target))
        detours.append({
            'seconds': before['step'] * stepSeconds, 'position': pacman['position'],
            'chosen': chosen.name, 'shortest': shortest.name, 'extraRoutePixels': extra,
            'shortestNextNode': target, 'closestGhostToShorterSegment': ghost['agentId'],
            'ghostPosition': ghost['position'], 'ghostTarget': ghost['target'],
            'distanceToShorterSegmentPixels': HeuristicPacmanPolicy.distanceToSegment(
                ghost['position'], pacman['node'], target),
        })
    return {
        'firstCaptureSeconds': capture * stepSeconds if capture is not None else None,
        'firstLifeSeconds': end * stepSeconds,
        'afterFirstCaptureSeconds': (row['stepCount'] - end) * stepSeconds,
        'longerJunctionChoices': len(detours), 'junctionEvents': detours,
    }


def summarize(rows: list[dict]) -> dict:
    return {
        'cases': len(rows), 'escapes': sum(row['outcome'] == 'escaped' for row in rows),
        'captureCases': sum(row['captures'] > 0 for row in rows),
        **{key: statistics.mean(row[key] for row in rows) for key in
           ('firstLifeSeconds', 'afterFirstCaptureSeconds', 'elapsedSeconds', 'longerJunctionChoices')},
    }


def compare(baseline: dict, candidate: dict) -> dict:
    pairs = [(row, candidate[caseId]) for caseId, row in baseline.items()]
    result = {}
    for label, selected in [('allCases', pairs),
                            ('bothEscapeWithoutCapture', [pair for pair in pairs if all(
                                row['outcome'] == 'escaped' and row['captures'] == 0 for row in pair)]),
                            *[(f'maze{index}', [pair for pair in pairs if pair[0]['mazeIndex'] == index])
                              for index in (0, 1)]]:
        changes = [new['firstLifeSeconds'] - old['firstLifeSeconds'] for old, new in selected]
        result[label] = {
            'cases': len(changes), 'meanFirstLifeChangeSeconds': statistics.mean(changes) if changes else None,
            'longer': sum(delta > 1e-9 for delta in changes),
            'shorter': sum(delta < -1e-9 for delta in changes),
            'equal': sum(abs(delta) <= 1e-9 for delta in changes),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output file')

    names = ('Plan.json', 'Report.json', 'DevelopmentCases.json', 'Evaluations.json')
    inputs = {name: (args.run / name).read_bytes() for name in names}
    plan, report, cases, evaluations = (json.loads(inputs[name]) for name in names)
    profile = plan['profile']
    p0Path = ROOT / profile['p0Checkpoint']
    checkpoints = {'Episode0': args.run / 'Episode0.pt', 'Episode100': args.run / 'Episode100.pt',
                   'coordinated': None}
    p0Hash = fileHash(p0Path)
    if p0Hash != profile['p0Sha256']:
        raise ValueError('P0 hash differs from the pilot record')
    ghostHashes = {path.name: fileHash(path) for path in checkpoints.values() if path is not None}
    for name, digest in ghostHashes.items():
        if digest != report['checkpointHashes'][name]:
            raise ValueError(f'{name} hash differs from the pilot record')

    horizon = profile['config']['maxEpisodeSteps']
    stepSeconds = EnvironmentConfig().stepSeconds
    pacman, _ = PacmanTimePolicy.loadCheckpoint(p0Path)
    results = {}
    for label, path in checkpoints.items():
        logged = {row['episodeId']: row for row in evaluations[label]['episodes']}
        if len(logged) != len(cases) or len(logged) != len(evaluations[label]['episodes']):
            raise ValueError(f'Incomplete or duplicate cases for {label}')
        results[label] = {}
        for case in cases:
            caseId = case['episodeId']
            original = logged[caseId]
            if any(case[field] != original[field] for field in CASE_FIELDS):
                raise ValueError(f'Case identity differs for {label}, case {caseId}')
            connections = ()

            def collectConnections(environment, observations):
                nonlocal connections
                if not connections:
                    connections = observations['pacman'].connections

            opponent = 'coordinated' if path is None else 'frozenLearned'
            replay = runTimeEpisode(case, pacman, opponent, maxSteps=horizon,
                                    renderer=collectConnections, recordTrace=True, opponentCheckpoint=path)
            if any(original[key] != replay[key] for key in ('stepCount', 'captures', 'outcome')):
                raise ValueError(f'Replay differs from the pilot for {label}, case {caseId}')
            results[label][caseId] = {**case, **{key: replay[key] for key in
                ('elapsedSeconds', 'stepCount', 'captures', 'outcome', 'behavior')},
                **firstLife(replay, connections, stepSeconds)}
        print(f'{label}: verified {len(cases)} matched replays', flush=True)

    if fileHash(p0Path) != p0Hash or any(fileHash(path) != ghostHashes[path.name]
                                       for path in checkpoints.values() if path is not None):
        raise RuntimeError('A checkpoint changed during the replay')
    output = {
        'experimentId': profile['experimentId'], 'pilotRevision': plan['revision'],
        'p0Sha256': p0Hash, 'ghostSha256': ghostHashes, 'sourceSha256': fileHash(Path(__file__)),
        'pilotInputsSha256': {name: hashlib.sha256(data).hexdigest() for name, data in inputs.items()},
        'method': {
            'firstLifeSeconds': 'Time to the first capture, escape, or timeout, whichever occurs first.',
            'afterFirstCaptureSeconds': 'Time after first capture, zero in capture-free rounds.',
            'longerJunctionChoices': 'Before first life ends, count moving actions at nodes with at least three legal directions where the chosen corridor adds at least one tile of shortest graph distance to either exit versus the best legal corridor. Uses the preceding frame, so the reset frame is omitted.',
            'ghostProximity': 'Point-to-segment distance to the shorter corridor. Timing, wall geometry, and future routes can affect whether a ghost actually threatens a route.',
            'limitation': 'Exploratory replay of one training seed on development cases. The common capture-free subset is selected by observed outcomes.',
        },
        'summary': {label: summarize(list(rows.values())) for label, rows in results.items()},
        'pairedVersusInitial': {label: compare(results['Episode0'], results[label])
                                for label in ('Episode100', 'coordinated')},
        'cases': results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(output['summary'], indent=2))


if __name__ == '__main__':
    main()
