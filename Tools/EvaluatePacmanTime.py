"""Preserved baselines and new Pac-Man on matched development/held-out cases."""
import argparse
import hashlib
import json
import logging
from pathlib import Path
import torch
from Source.Evaluation.BaselineEvaluation import buildEpisodeSuite
from Source.Evaluation.PacmanTimeEvaluation import (
    OPPONENTS, BASELINES, makePacman, runTimeEpisode, compareTimePolicies)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=14, help='Cases per policy/opponent')
    parser.add_argument('--suite-seed', type=int, default=80000000)
    parser.add_argument('--max-steps', type=int, default=3600)
    parser.add_argument('--policies', nargs='+', choices=(*BASELINES, 'learned'), default=list(BASELINES))
    parser.add_argument('--opponents', nargs='+', choices=OPPONENTS, default=list(OPPONENTS))
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--baseline-report', type=Path, help='Reuse preserved results only for the identical suite/horizon')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--purpose', choices=('development', 'held-out'), default='development')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists; choose a new result path')
    if 'learned' in args.policies and args.checkpoint is None:
        parser.error('Learned policy requires --checkpoint')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    torch.set_num_threads(1)
    suite = buildEpisodeSuite(args.episodes, args.suite_seed)
    rows = []
    if args.baseline_report:
        cached = json.loads(args.baseline_report.read_text())
        if cached['suite'] != suite or cached['maxSteps'] != args.max_steps:
            parser.error('Cached baseline suite or horizon differs from this comparison')
        rows.extend(row for row in cached['episodes']
                    if row['policy'] in BASELINES and row['policy'] not in args.policies
                    and row['opponent'] in args.opponents)
    for name in args.policies:
        policy = makePacman(name, args.checkpoint)
        for opponent in args.opponents:
            selected = []
            for case in suite:
                row = {'policy': name, **runTimeEpisode(case, policy, opponent, args.max_steps)}
                rows.append(row)
                selected.append(row)
            from Source.Evaluation.PacmanTimeEvaluation import summarizeTimeEpisodes
            logging.info('%s against %s: %s', name, opponent, summarizeTimeEpisodes(selected))
    report = {'purpose': args.purpose, 'suiteSeed': args.suite_seed, 'maxSteps': args.max_steps,
              'checkpoint': str(args.checkpoint) if args.checkpoint else None,
              'checkpointHash': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() if args.checkpoint else None,
              'baselineReportHash': hashlib.sha256(args.baseline_report.read_bytes()).hexdigest() if args.baseline_report else None,
              'suite': suite, 'comparison': compareTimePolicies(rows), 'episodes': rows,
              'limitations': ['Two existing layouts; unseen seeds are not unseen layouts.',
                             'Successful means exclude failure; paired comparisons report lost escapes.',
                             'Development cases must not be reported as final qualification.']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
