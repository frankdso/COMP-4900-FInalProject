"""Post-audit illustrative trace review; never used for checkpoint selection."""
import os
os.environ['SDL_VIDEODRIVER'] = 'dummy'
os.environ['SDL_AUDIODRIVER'] = 'dummy'
import json
import math
from pathlib import Path
import sys
import hashlib
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from Source.Evaluation.PacmanTimeEvaluation import runTimeEpisode
from Source.Presentation.GameRenderer import GameRenderer
from Tools.AuditPacmanBaseline import loadPolicy


def main():
    torch.set_num_threads(1)
    root = Path('Artifacts/BaselineAudit20261012')
    report = json.loads((root / 'Report.json').read_text())
    output = Path('Artifacts/VisualTests/BaselineAuditDiagnostics20261012')
    output.mkdir(exist_ok=False)
    selected = []
    for name in ('time21000', 'time21001', 'time21002'):
        rows = [r for r in report['episodes'] if r['policy'] == name]
        failures = [r for r in rows if r['outcome'] != 'escaped']
        successes = [r for r in rows if r['outcome'] == 'escaped']
        choices = [('firstFailure', failures[0])] if failures else []
        choices += [('slowestEscape', max(successes, key=lambda r: r['elapsedSeconds'])),
                    ('mostCapturesEscape', max(successes, key=lambda r: (r['captures'], r['elapsedSeconds'])))]
        for reason, row in choices:
            selected.append({'reason': reason, 'row': row})
    (output / 'Selection.json').write_text(json.dumps(selected, indent=2))
    summaries = []
    for index, choice in enumerate(selected):
        expected = choice['row']
        for name in (expected['policy'], 'planning'):
            directory = output / (str(index) + '_' + name)
            directory.mkdir()
            stateHistory = []
            captures = []
            wraps = []
            renderer = None
            previous = None
            def observe(environment, observations):
                nonlocal renderer, previous
                state = observations['pacman'].state
                if previous is not None:
                    if state.lives < previous.lives:
                        captures.append({'step': state.stepCount, 'seconds': state.elapsedSeconds,
                                         'livesRemaining': state.lives, 'previousPacman': previous.agents[0].position})
                    elif math.dist(state.agents[0].position, previous.agents[0].position) > 216:
                        wraps.append({'step': state.stepCount, 'seconds': state.elapsedSeconds,
                                      'from': previous.agents[0].position, 'to': state.agents[0].position,
                                      'nearestGhostAtLandingPixels': min(math.dist(state.agents[0].position, a.position) for a in state.agents[1:])})
                stateHistory.append({'step': state.stepCount, 'lives': state.lives,
                                     'positions': [a.position for a in state.agents],
                                     'directions': [int(a.direction) for a in state.agents],
                                     'outcome': state.outcome})
                if state.stepCount % 60 == 0 or state.outcome:
                    if renderer is None:
                        renderer = GameRenderer(expected['mazeIndex'], environment.getMazeData())
                    renderer.render(state)
                    renderer.saveFrame(directory / ('Frame' + str(state.stepCount) + '.png'))
                previous = state
            case = next(c for c in report['plan']['suite'] if c['episodeId'] == expected['episodeId'])
            try:
                result = runTimeEpisode(case, loadPolicy(name), expected['opponent'], renderer=observe)
            finally:
                if renderer is not None:
                    renderer.close()
            if name == expected['policy'] and any(result[k] != expected[k] for k in ('outcome', 'captures', 'stepCount')):
                raise RuntimeError('Diagnostic does not reproduce frozen audit')
            detail = {'reason': choice['reason'], 'policy': name, 'result': result,
                      'captures': captures, 'pacmanTunnelWraps': wraps,
                      'interpretation': 'Selected illustrative failures and extreme successes; no representative-frequency or intentional-sacrifice claim'}
            (directory / 'Trace.json').write_text(json.dumps(stateHistory))
            (directory / 'Episode.json').write_text(json.dumps(detail, indent=2))
            summaries.append(detail)
    (root / 'DiagnosticCases.json').write_text(json.dumps(summaries, indent=2))
    source = Path(__file__)
    (root / 'DiagnosticSource.py').write_bytes(source.read_bytes())
    (root / 'DiagnosticSourceHash.json').write_text(json.dumps({'sha256': hashlib.sha256(source.read_bytes()).hexdigest()}))
    print('Diagnostic cases complete:', len(summaries), flush=True)


if __name__ == '__main__':
    main()
