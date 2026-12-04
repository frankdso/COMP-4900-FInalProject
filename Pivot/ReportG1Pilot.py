"""Summarize a stopped G1 pilot without training or selecting a best checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New report directory')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Report directory must be new')
    names = ('Plan.json', 'Report.json', 'Evaluations.json', 'TrainingHistory.json', 'PPOUpdates.json')
    data = {name: json.loads((args.run / name).read_text(encoding='utf-8')) for name in names}
    run = data['Report.json']
    evaluations = data['Evaluations.json']
    history = data['TrainingHistory.json']
    updates = data['PPOUpdates.json']
    source = data['Plan.json']
    profile = source['profile']
    config = profile['config']
    summaries = {label: {key: value for key, value in result.items() if key != 'episodes'}
                 for label, result in evaluations.items()}
    diagnostics = {}
    for name in ('actorLoss', 'valueLoss', 'meanEntropy', 'unclippedGradientNorm', 'clipFraction'):
        values = [row[name] for row in updates]
        diagnostics[name] = {'mean': statistics.mean(values), 'median': statistics.median(values),
                             'minimum': min(values), 'maximum': max(values)} if values else None
    initial = torch.load(args.run / 'Episode0.pt', weights_only=True, map_location='cpu')
    lastName = 'Final.pt' if (args.run / 'Final.pt').exists() else 'Stopped.pt'
    final = torch.load(args.run / lastName, weights_only=True, map_location='cpu')
    changed = {network: any(not torch.equal(value, final[network][key]) for key, value in initial[network].items())
               for network in ('actor', 'critic', 'sender')}
    decomposition = {}
    initialRows = {row['episodeId']: row for row in evaluations['Episode0']['episodes']}
    for label, result in evaluations.items():
        if not label.startswith('Episode') or label == 'Episode0':
            continue
        rows = result['episodes']
        common = [(initialRows[row['episodeId']], row) for row in rows
                  if row['outcome'] == 'escaped' and initialRows[row['episodeId']]['outcome'] == 'escaped']
        originalRows = list(initialRows.values())
        credited = lambda values: statistics.mean(row['elapsedSeconds'] if row['outcome'] != 'lives_exhausted' else 0 for row in values)
        captureCost = source['profile']['config']['capturePenaltySeconds']
        decomposition[label] = {
            'creditedTimeComponentChangeSeconds': credited(rows) - credited(originalRows),
            'capturePenaltyReductionSeconds': captureCost * (statistics.mean(row['captures'] for row in originalRows) - statistics.mean(row['captures'] for row in rows)),
            'commonSuccessfulCases': len(common),
            'commonSuccessfulEscapeTimeChangeSeconds': statistics.mean(new['elapsedSeconds'] - old['elapsedSeconds'] for old, new in common) if common else None}
    metrics = run['metrics']
    frames = metrics['simulationFrames']
    density = metrics['movementChoiceFrames'] / frames if frames else 0
    evalWall = sum(result['all']['wallSeconds'] for result in evaluations.values())
    rolloutWall = sum(row['episodeWallSeconds'] for row in history)
    findings = {
        'status': run['status'], 'sourceRevision': source['revision'], 'p0Sha256': source['profile']['p0Sha256'],
        'sourceArchiveSha256': hashlib.sha256((args.run / 'Source.zip').read_bytes()).hexdigest(),
        'inputHashes': {name: hashlib.sha256((args.run / name).read_bytes()).hexdigest() for name in names},
        'reportingSourceSha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'configuration': source['profile'], 'run': run, 'scoreGainDecomposition': decomposition, 'summaries': summaries, 'ppoDiagnostics': diagnostics,
        'networkChangedVersusInitial': changed,
        'movementChoiceFrameDensity': density,
        'individualChoicesPerGhostFrame': metrics['ghostMovementChoices'] / (4 * frames) if frames else 0,
        'completedEvaluationWallSeconds': evalWall, 'trainingRolloutWallSeconds': rolloutWall,
        'otherWallSeconds': run['wallSeconds'] - evalWall - rolloutWall,
        'trainingScenarios': [{'episode': row['episode'], 'mazeIndex': row['mazeIndex'],
            'environmentSeed': row['environmentSeed']} for row in history],
        'interpretation': f"Report all scheduled checkpoints. Episode{config['episodes']} is the predeclared terminal candidate. This is development evidence.",
        'notEstablished': ['Emergent exit-defense roles or cooperation', 'Generalization to unseen maze layouts',
                           'Pac-Man adaptation advantage', 'Teacher-assisted fallback necessity']}
    lines = ['G1 TEACHER-FREE PILOT -- DEVELOPMENT REPORT', '',
        f"Status: {run['status']}; completed episodes: {run['episodesCompleted']}",
        f"Frozen P0 SHA-256: {findings['p0Sha256']}",
        f"Git base: {source['revision']} plus archived working-tree source (Source.zip).",
        f"Training seed {config['seed']}. Shared actor and centralized critic PPO. "
        f"Demonstration episodes {config['demonstrationEpisodes']}, communication {config['communication']}, "
        f"capture cost {float(config['capturePenaltySeconds']):g}s.",
        f"{profile['developmentEvaluation']['cases']} development cases with identical seeds for every evaluated team.",
        'Training reset seeds excluded from development. Layouts are shared, not unseen environments.', '',
        'Label          Score(s) Escape  Success time(s) Captures Eliminate Timeout',
        'Score is mean penalized ghost delay; success time excludes failed cases.']
    for label, result in evaluations.items():
        row = result['all']
        timeValue = row['meanSuccessfulEscapeSeconds']
        timeText = f'{timeValue:.3f}' if timeValue is not None else 'n/a'
        lines.append(f"{label:<14} {row['meanPenalizedDelaySeconds']:>8.3f} {row['successfulEscapes']:>2}/{row['cases']:<2} "
            f"{timeText:>15} {row['meanCaptures']:>8.3f} {row['eliminationRate']:>9.1%} {row['timeoutRate']:>7.1%}")
    lines += ['', 'PAIRED CHECKPOINT CHANGES VERSUS EPISODE 0']
    for label, result in evaluations.items():
        if not label.startswith('Episode') or 'versusInitial' not in result:
            continue
        comparison = result['versusInitial']
        low, high = comparison['descriptivePairedBootstrap95']
        lines.append(f"{label}: gain {comparison['meanScoreGainSeconds']:.3f}s; descriptive paired bootstrap95 [{low:.3f}, {high:.3f}]; "
                     f"elimination-rate change {comparison['eliminationRateChange']:+.1%}.")
        for maze, values in result['byMaze'].items():
            old = evaluations['Episode0']['byMaze'][maze]
            lines.append(f"  Maze {maze}: score {values['meanPenalizedDelaySeconds']:.3f}s, "
                         f"change {values['meanPenalizedDelaySeconds'] - old['meanPenalizedDelaySeconds']:+.3f}s.")
    lines += ['', 'WHY THE SCORE CHANGED']
    for label, values in decomposition.items():
        lines.append(f"{label}: credited-time change {values['creditedTimeComponentChangeSeconds']:+.3f}s; capture-penalty reduction {values['capturePenaltyReductionSeconds']:+.3f}s.")
        if values['commonSuccessfulCases']:
            lines.append(f"  On {values['commonSuccessfulCases']} cases successful under BOTH policies, escape-time change is {values['commonSuccessfulEscapeTimeChangeSeconds']:+.3f}s (negative means Pac-Man escaped faster).")
    lines += ['', 'TRAINING AND NUMERICAL DIAGNOSTICS',
        f"Frames: {frames}; choice frames: {metrics['movementChoiceFrames']} ({density:.2%}); individual ghost choices: {metrics['ghostMovementChoices']}.",
        f"PPO minibatch optimizer steps: {metrics['gradientUpdates']}; actor steps: {metrics['actorGradientUpdates']}; critic steps: {metrics['criticGradientUpdates']}.",
        f"Worker wall time including evaluations: {run['wallSeconds']:.2f}s; completed evaluations {evalWall:.2f}s; training rollouts {rolloutWall:.2f}s.",
        'Remaining wall time includes optimization, setup, checkpointing and reporting; not measured separately.',
        f"Changed networks: {changed}. P0 unchanged: {run['p0Unchanged']}; finite parameters: {run['parametersFinite']}.",
        f"Training/development reset-seed overlaps: {run['trainingDevelopmentResetSeedOverlap']}.",
        'PPO diagnostic summaries: ' + json.dumps(diagnostics), '',
        'INTERPRETATION AND LIMITATIONS',
        'A score gain can arise from fewer penalized captures/eliminations rather than stronger blocking.',
        'Inspect successful escape times and both-maze results alongside the score. An interval spanning zero is inconclusive.',
        'Many simulation frames have forced movement. Frame-level GAE(0.98) has an approximately 1.67-second decay scale; this concern remains unresolved.',
        'Bootstrap intervals describe these repeated layouts, not robustness across independent training seeds.',
        'Results describe one G1 development run. Evidence of effective interception and cooperation requires route analysis.',
        'AI-assisted engineering; human code review and macOS execution remain outstanding.',
        '',
        'Full per-maze/exit-pair summaries, source/config identities and seed audit are in Summary.json.',
        'Raw checkpoints, episode journal and recovery evidence remain in the ignored run directory.']
    args.output.mkdir(parents=True)
    (args.output / 'Summary.json').write_text(json.dumps(findings, indent=2), encoding='utf-8')
    (args.output / 'Report.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
