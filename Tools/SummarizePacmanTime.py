"""Report all prescribed training seeds without selecting the best checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from Source.Evaluation.PacmanTimeQualification import qualifyTimeRows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--reports', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists')
    results = {}
    suite = None
    for path in args.reports:
        report = json.loads(path.read_text())
        if report['purpose'] != 'held-out' or report['suiteSeed'] != 90000000 or report['maxSteps'] != 3600:
            raise ValueError('This qualification protocol requires the reserved suite and 120-second horizon')
        if suite is not None and suite != report['suite']:
            raise ValueError('Training seeds must use the same held-out cases')
        suite = report['suite']
        checkpoint = Path(report['checkpoint'])
        if checkpoint.name != 'FinalPacman.pt' or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != report['checkpointHash']:
            raise ValueError('Use unchanged prescribed final weights')
        metadata = torch.load(checkpoint, map_location='cpu', weights_only=True)['metadata']
        if metadata['episodes'] != 500:
            raise ValueError('Prescribed V3 budget is 500 RL episodes')
        seed = metadata['config']['seed']
        if seed in results:
            raise ValueError('Duplicate training seed')
        results[seed] = {'report': path.as_posix(), 'checkpointHash': report['checkpointHash'],
                         'qualification': qualifyTimeRows(report['episodes']), 'comparison': report['comparison']}
    if set(results) != {21000, 21001, 21002}:
        raise ValueError('Report all three prescribed training seeds')
    summary = {'purpose': 'Frozen V3 known-layout evaluation', 'trainingSeeds': results,
               'allSeedsMeetEmpiricalCriterion': all(row['qualification']['empiricalImprovement'] for row in results.values()),
               'caseCountPerOpponent': len(suite), 'suiteSeed': 90000000,
               'limitations': ['Three training seeds do not establish broad robustness.',
                              'Two known mazes; unseen seed does not mean unseen layout.',
                              'No intentional-sacrifice claim without matched action counterfactual evidence.']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2))
    lines = ['# Frozen time-objective Pac-Man results', '',
             'All prescribed final checkpoints are included. No best-seed selection.', '',
             '| Training seed | Escape rate maintained on every opponent | Paired successful time change (s) | Empirical improvement |',
             '| --- | --- | --- | --- |']
    for seed, row in sorted(results.items()):
        gate = row['qualification']
        delta = gate['pairedMeanLearnedMinusBaselineSeconds']
        lines.append(f'| {seed} | {gate["allOpponentEscapeRatesMaintained"]} | {delta:.3f} | {gate["empiricalImprovement"]} |' if delta is not None
                     else f'| {seed} | {gate["allOpponentEscapeRatesMaintained"]} | unavailable | False |')
    lines.extend(['', 'Negative time change means faster on cases where both escaped. Failures remain in the escape-rate gate.',
                  'Primary comparator: preserved junction Double DQN; full comparisons include heuristic and planning-assisted baselines.',
                  'Known layouts and three training seeds limit generalization claims. Windows execution has not been verified.'])
    args.output.with_suffix('.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({seed: row['qualification'] for seed, row in results.items()}, indent=2))


if __name__ == '__main__':
    main()
