"""Frozen matched baseline audit; parallel execution never trains agents."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import html
import json
import multiprocessing
from pathlib import Path
import platform
import statistics
import time
import zipfile

import numpy as np
import torch

from Source.Evaluation.BaselineEvaluation import buildEpisodeSuite, summarizeEpisodes
from Source.Evaluation.PacmanTimeEvaluation import OPPONENTS, makePacman, runTimeEpisode
from Tools.RunBaselineEvaluation import getSourceHashes

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ('heuristic', 'junction', 'planning', 'time21000', 'time21001', 'time21002')


def getCheckpoint(name: str) -> Path | None:
    if name.startswith('time'):
        return ROOT / 'Artifacts/PacmanTimeRuns' / ('PilotV3Seed' + name[4:]) / 'FinalPacman.pt'
    if name in ('planning', 'junction'):
        folder = 'PlanningPacman' if name == 'planning' else 'PacmanDQNJunction'
        return ROOT / 'Artifacts' / folder / 'FinalPacman.pt'
    return None


def loadPolicy(name: str):
    return makePacman('learned' if name.startswith('time') else name, getCheckpoint(name))


def runChunk(job: tuple) -> list[dict]:
    name, opponent, cases, maxSteps = job
    torch.set_num_threads(1)
    policy = loadPolicy(name)
    return [{'policy': name, **runTimeEpisode(case, policy, opponent, maxSteps)} for case in cases]


def summarize(rows: list[dict]) -> dict:
    result = summarizeEpisodes(rows)
    escaped = [row for row in rows if row['outcome'] == 'escaped']
    times = [row['elapsedSeconds'] for row in escaped]
    result.update({
        'captureFreeEscapes': sum(row['captures'] == 0 for row in escaped),
        'captureFreeEscapeRateAllRounds': sum(row['captures'] == 0 for row in escaped) / len(rows),
        'captureDistribution': {str(count): sum(row['captures'] == count for row in rows) for count in range(6)},
        'meanLivesRemainingOnEscape': statistics.mean(5 - row['captures'] for row in escaped) if escaped else None,
        'p90EscapeSeconds': float(np.percentile(times, 90)) if times else None,
        'p95EscapeSeconds': float(np.percentile(times, 95)) if times else None,
        'meanAllCaseTimeObjectiveSeconds': statistics.mean(row['objectiveSeconds'] for row in rows),
        'meanReversalProposals': statistics.mean(row['behavior']['reversals'] for row in rows),
        'meanPhysicalTravelPixels': statistics.mean(row['behavior']['traveledPixels'] for row in rows),
        'meanNodeWaitingSeconds': statistics.mean(row['behavior']['stationarySteps'] / 30 for row in rows),
        'uniqueOutcomeCaptureStepTriples': len({(row['outcome'], row['captures'], row['stepCount']) for row in rows}),
    })
    return result


def bootstrap(values: list[float], seed: int) -> list[float] | None:
    if not values:
        return None
    data = np.asarray(values)
    rng = np.random.default_rng(seed)
    means = np.mean(data[rng.integers(0, len(data), size=(2000, len(data)))], axis=1)
    return np.percentile(means, [2.5, 97.5]).tolist()


def compare(old: list[dict], new: list[dict]) -> dict:
    previous = {row['episodeId']: row for row in old}
    current = {row['episodeId']: row for row in new}
    if set(previous) != set(current):
        raise ValueError('Paired cases differ')
    pairs = [(previous[key], current[key]) for key in sorted(previous)]
    clean = [(a, b) for a, b in pairs if a['outcome'] == b['outcome'] == 'escaped']
    sameLives = [(a, b) for a, b in clean if a['captures'] == b['captures']]
    times = [b['elapsedSeconds'] - a['elapsedSeconds'] for a, b in clean]
    captures = [b['captures'] - a['captures'] for a, b in pairs]
    return {
        'rounds': len(pairs),
        'lostEscapes': sum(a['outcome'] == 'escaped' and b['outcome'] != 'escaped' for a, b in pairs),
        'gainedEscapes': sum(a['outcome'] != 'escaped' and b['outcome'] == 'escaped' for a, b in pairs),
        'meanCaptureChangeAllRounds': statistics.mean(captures),
        'captureChangeEpisodeBootstrap95': bootstrap(captures, 54000),
        'bothEscaped': len(clean),
        'meanTimeChangeBothEscaped': statistics.mean(times) if times else None,
        'timeChangeEpisodeBootstrap95': bootstrap(times, 54001),
        'fewerCapturesBothEscaped': sum(b['captures'] < a['captures'] for a, b in clean),
        'moreCapturesBothEscaped': sum(b['captures'] > a['captures'] for a, b in clean),
        'sameCapturesBothEscaped': len(sameLives),
        'meanTimeChangeSameCaptures': statistics.mean(b['elapsedSeconds'] - a['elapsedSeconds'] for a, b in sameLives) if sameLives else None,
        'caveat': 'Conditional timing excludes failures; intervals resample rounds within a fixed model, not training seeds or independent layouts.',
    }


def writeReports(output: Path, rows: list[dict], plan: dict, elapsed: float) -> None:
    groups = {}
    for name in POLICIES:
        selected = [row for row in rows if row['policy'] == name]
        groups[name] = {'overall': summarize(selected), 'opponents': {}}
        for opponent in OPPONENTS:
            subset = [row for row in selected if row['opponent'] == opponent]
            groups[name]['opponents'][opponent] = {
                'overall': summarize(subset),
                'byMaze': {str(index): summarize([row for row in subset if row['mazeIndex'] == index]) for index in (0, 1)},
                'byExitPair': {str(pair): summarize([row for row in subset if (row['mazeIndex'], tuple(row['exitColumns'])) == pair])
                              for pair in sorted({(row['mazeIndex'], tuple(row['exitColumns'])) for row in subset})},
            }
    comparisons = {}
    for name in POLICIES[3:]:
        comparisons[name] = {}
        for baseline in POLICIES[:3]:
            comparisons[name][baseline] = {opponent: compare(
                [row for row in rows if row['policy'] == baseline and row['opponent'] == opponent],
                [row for row in rows if row['policy'] == name and row['opponent'] == opponent]) for opponent in OPPONENTS}
    limitations = [
        'Fresh seeds in two known mazes; no unseen-layout or unseen-opponent generalization test.',
        'Deterministic opponents repeat trajectories at identical exit placements. Larger episode counts alone do not create independent evidence.',
        'Six opponent categories have equal weight; solo contact-disabled rounds inflate pooled reliability. Inspect each opponent.',
        'Latest-model training has no nonfinal capture penalty; speed improvement is not evidence of preserve-lives-first competence.',
        'Frozen communicating ghosts were trained against the planning-assisted opponent, not a universal best response.',
        'Reversal counts measure action proposals, not necessarily completed reversals or irrational choices.',
        'Historical captureFreeSteps field is not populated by runTimeEpisode and is not analyzed.',
        'No checkpoint selected or retrained; no numerical absolute-readiness threshold invented after results.',
        'Windows evaluation; teammate reports macOS training. No cross-platform bitwise determinism claim.',
    ]
    report = {'plan': plan, 'wallSeconds': elapsed, 'summaries': groups, 'comparisons': comparisons,
              'limitations': limitations, 'episodes': rows}
    (output / 'Report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    with (output / 'Summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['policy', 'opponent', 'rounds', 'escapes', 'captureFreeEscapes', 'lastLifeFailures', 'timeouts',
                         'meanCaptures', 'meanEscapeSeconds', 'medianEscapeSeconds', 'p90EscapeSeconds', 'meanReversals'])
        for name in POLICIES:
            for opponent in OPPONENTS:
                summary = groups[name]['opponents'][opponent]['overall']
                writer.writerow([name, opponent, summary['episodes'], summary['escapes'], summary['captureFreeEscapes'],
                                 summary['gameOvers'], summary['timeouts'], summary['meanCapturesAllEpisodes'],
                                 summary['meanSuccessfulEscapeSeconds'], summary['medianSuccessfulEscapeSeconds'],
                                 summary['p90EscapeSeconds'], summary['meanReversalProposals']])
    lines = ['PAC-MAN BASELINE AUDIT: FROZEN MATCHED EVALUATION', '',
             'All three latest prescribed models and all three historical baselines were independently executed.',
             'No best-seed selection. No training or reward/environment changes.', '',
             'Training: latest models use demonstration-assisted 32-decision Double DQN; 500 RL rounds each,',
             '72 demonstration rounds, 2500 warm-start updates. All control learned; engineered route/motion features.',
             'Their time reward allows sacrificing spare lives, unlike our preserve-lives-first objective.', '',
             'Raw data: Report.json. Main tables: Summary.csv. Protocol/hashes: Plan.json.', '']
    lines.append('POLICY | ESCAPES/TOTAL | CAPTURE-FREE | MEAN CAPTURES | LAST-LIFE FAILURES | TIMEOUTS')
    for name in POLICIES:
        s = groups[name]['overall']
        lines.append(f"{name} | {s['escapes']}/{s['episodes']} | {s['captureFreeEscapes']} | {s['meanCapturesAllEpisodes']:.3f} | {s['gameOvers']} | {s['timeouts']}")
    for name in POLICIES:
        lines.extend(['', 'DETAILED POLICY: ' + name, json.dumps(groups[name], indent=2)])
    lines.extend(['', 'PAIRED COMPARISONS (NEW MINUS OLD)', json.dumps(comparisons, indent=2), '', 'LIMITATIONS', *limitations])
    lines.extend(['', 'BASELINE DECISION',
                  'Evaluate reliability per opponent first, then lives preserved, then time. Pooled success alone is insufficient.',
                  'A good reference needs fixed hashes, reproducible cases and documented weaknesses, not proven optimality.',
                  'This report measures existing models; it does not certify the latest model simply because it is newer.',
                  'Any future tuning needs a fresh reserved evaluation suite; this suite is now consumed.'])
    (output / 'DetailedReport.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    table = []
    for name in POLICIES:
        for opponent in OPPONENTS:
            s = groups[name]['opponents'][opponent]['overall']
            table.append('<tr>' + ''.join('<td>' + html.escape(str(value)) + '</td>' for value in
                         [name, opponent, f"{s['escapes']}/{s['episodes']}", s['captureFreeEscapes'],
                          round(s['meanCapturesAllEpisodes'], 3), round(s['meanSuccessfulEscapeSeconds'], 3)
                          if s['meanSuccessfulEscapeSeconds'] is not None else '-', s['gameOvers'], s['timeouts']]) + '</tr>')
    page = '<!doctype html><meta charset="utf-8"><title>Pac-Man baseline audit</title><style>body{font:16px system-ui;margin:30px;max-width:1200px}td,th{padding:8px;border:1px solid #ddd}table{border-collapse:collapse}pre{white-space:pre-wrap}</style><h1>Frozen Pac-Man baseline audit</h1><p>Six policies on matched rounds. Lives preservation must be assessed separately from speed.</p><table><tr><th>Policy</th><th>Opponent</th><th>Escapes</th><th>Capture-free</th><th>Captures/round</th><th>Successful time (s)</th><th>Last-life failures</th><th>Timeouts</th></tr>' + ''.join(table) + '</table><h2>Complete report</h2><pre>' + html.escape('\n'.join(lines)) + '</pre>'
    (output / 'Report.html').write_text(page, encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('Artifacts/BaselineAudit20261012'))
    parser.add_argument('--episodes', type=int, default=280)
    parser.add_argument('--suite-seed', type=int, default=92011000)
    parser.add_argument('--max-steps', type=int, default=3600)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output directory; audit artifacts are never overwritten')
    suite = buildEpisodeSuite(args.episodes, args.suite_seed)
    hashes = {}
    for name in POLICIES:
        path = getCheckpoint(name)
        if path is not None:
            hashes[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        if name.startswith('time'):
            metadata = torch.load(path, map_location='cpu', weights_only=True)['metadata']
            published = json.loads((path.parent / 'HeldOut.json').read_text())
            if hashes[path.relative_to(ROOT).as_posix()] != published['checkpointHash'] or metadata['episodes'] != 500:
                raise ValueError('Model does not match uploaded prescribed final weights')
    for seed in (12000, 12001):
        path = ROOT / f'Artifacts/CommunicatingGhosts/Seed{seed}/Communication/FinalGhosts.pt'
        hashes[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    sources = getSourceHashes()
    plan = {'purpose': 'Independent frozen known-layout baseline audit', 'policies': list(POLICIES),
            'opponents': list(OPPONENTS), 'suiteSeed': args.suite_seed, 'suite': suite,
            'casesPerOpponentPerPolicy': args.episodes, 'maxSteps': args.max_steps,
            'checkpointHashes': hashes, 'sourceHashes': sources, 'workers': args.workers,
            'runtime': {'python': platform.python_version(), 'platform': platform.platform(), 'torch': str(torch.__version__)},
            'selection': 'All three prescribed latest seeds; no checkpoint selection or training',
            'priorPlan': 'Artifacts/BaselineReadiness20261011/EvaluationPlan.json',
            'uncertainty': 'Descriptive round intervals within fixed known conditions; deterministic duplicates and training-seed variation must be considered separately'}
    args.output.mkdir(parents=True)
    (args.output / 'Plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    with zipfile.ZipFile(args.output / 'EvaluationSource.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for name in sources:
            archive.write(ROOT / name, name)
        archive.write(ROOT / 'requirements.txt', 'requirements.txt')
    jobs = [(name, opponent, suite[index:index + 28], args.max_steps)
            for name in POLICIES for opponent in OPPONENTS for index in range(0, len(suite), 28)]
    rows = []
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        pending = {pool.submit(runChunk, job): index for index, job in enumerate(jobs)}
        for future in as_completed(pending):
            chunk = future.result()
            index = pending[future]
            (args.output / f'Chunk{index:04d}.json').write_text(json.dumps(chunk), encoding='utf-8')
            rows.extend(chunk)
            if len(rows) % 280 == 0 or len(rows) == len(jobs) * 28:
                print(f'Audit: {len(rows)}/{args.episodes * len(POLICIES) * len(OPPONENTS)} rounds complete', flush=True)
    if getSourceHashes() != sources:
        raise RuntimeError('Sources changed during evaluation')
    for name, digest in hashes.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Weights changed during evaluation')
    rows.sort(key=lambda row: (row['policy'], row['opponent'], row['episodeId']))
    writeReports(args.output, rows, plan, time.monotonic() - started)
    print('Audit complete: ' + str(args.output / 'Report.html'), flush=True)


if __name__ == '__main__':
    main()
