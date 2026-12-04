"""Compare two completed G1 budget checks with their own 100-episode pilots."""

import argparse
import json
from pathlib import Path
import statistics

import torch

from Pivot.RunG1Pilot import pairedComparison


def readJson(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def sameWeights(prior: Path, current: Path) -> bool:
    left, right = (torch.load(directory / 'Episode100.pt', map_location='cpu', weights_only=True)
                   for directory in (prior, current))
    return all(left[name].keys() == right[name].keys()
               and all(torch.equal(value, right[name][key]) for key, value in left[name].items())
               for name in ('actor', 'critic', 'sender'))


def examineSeed(prior: Path, current: Path) -> dict:
    originalPlan = readJson(prior / 'Plan.json')
    plan = readJson(current / 'Plan.json')
    old, new = originalPlan['profile'], plan['profile']
    if {**old['config'], 'episodes': 300} != new['config'] or new['p0Sha256'] != old['p0Sha256']:
        raise ValueError('Training settings differ beyond the episode budget')
    if any(plan['sourceHashes'][name] != digest for name, digest in originalPlan['sourceHashes'].items()
           if name.startswith('Source/')):
        raise ValueError('Training or environment source changed')
    if readJson(prior / 'DevelopmentCases.json') != readJson(current / 'DevelopmentCases.json'):
        raise ValueError('The development case records differ')

    if not (current / 'Report.json').is_file():
        stop = readJson(current / 'SupervisorStop.json')
        return {'seed': new['config']['seed'], 'runStatus': stop['status'],
                'workerWallSeconds': stop['wallSeconds'], 'gateComplete': False}
    run = readJson(current / 'Report.json')
    evaluations = readJson(current / 'Evaluations.json') if (current / 'Evaluations.json').is_file() else {}
    original = readJson(prior / 'Evaluations.json')
    summaries = {label: item['all'] for label, item in evaluations.items()
                 if label in ('Episode0', 'Episode100', 'Episode300', 'coordinated')}
    integrity = all(run.get(key) for key in ('p0Unchanged', 'parametersFinite', 'senderUnchanged'))
    integrity = integrity and run.get('trainingDevelopmentResetSeedOverlap') == 0
    result = {'seed': new['config']['seed'], 'runStatus': run['status'], 'frames': run['metrics']['simulationFrames'],
              'optimizerUpdates': run['metrics']['gradientUpdates'], 'workerWallSeconds': run['wallSeconds'],
              'runtimeIntegrity': integrity, 'evaluations': summaries,
              'checkpointHashes': {label: run['checkpointHashes'][label + '.pt'] for label in summaries
                                   if label.startswith('Episode')}}
    if (current / 'ResumePlan.json').is_file():
        resume = readJson(current / 'ResumePlan.json')
        result['recovery'] = {key: resume[key] for key in
                              ('sourceRun', 'startingEpisode', 'priorWorkerSeconds', 'recoveryHashes')}
    if 'Episode100' in summaries:
        result['episode100MatchesOriginalWeights'] = sameWeights(prior, current)
        fields = ('environmentSeed', 'ghostSeed', 'outcome', 'stepCount', 'captures', 'score')
        result['episode100MatchesOriginalCases'] = [
            tuple(row[field] for field in fields) for row in original['Episode100']['episodes']] == [
            tuple(row[field] for field in fields) for row in evaluations['Episode100']['episodes']]
    if run['status'] != 'completed_episode_budget' or 'Episode300' not in summaries:
        result['gateComplete'] = False
        return result

    earlier = evaluations['Episode100']['episodes']
    later = evaluations['Episode300']['episodes']
    if [row['episodeId'] for row in earlier] != [row['episodeId'] for row in later]:
        raise ValueError('Checkpoint evaluations do not pair')
    matched = [(a, b) for a, b in zip(earlier, later)
               if all(row['outcome'] == 'escaped' and row['captures'] == 0 for row in (a, b))]
    firstLifeGain = summaries['Episode300']['meanFirstLifeSeconds'] - summaries['Episode100']['meanFirstLifeSeconds']
    versusInitial = evaluations['Episode300']['versusInitial']
    versus100 = pairedComparison(earlier, later)
    checks = {
        'pilotReproduced': result['episode100MatchesOriginalWeights'] and result['episode100MatchesOriginalCases'],
        'runtimeIntegrity': integrity,
        'meanScoreGainVsInitializationAtLeastHalfSecond': versusInitial['meanScoreGainSeconds'] >= 0.5,
        'higherMeanScoreThanEpisode100': versus100['meanScoreGainSeconds'] > 0,
        'noAdditionalEliminationsVsInitialization': versusInitial['eliminationRateChange'] <= 0,
        'longerTimeBeforeFirstCaptureOrEndThanEpisode100': firstLifeGain > 0,
    }
    result.update({'gateComplete': True, 'numericalGatePassed': all(checks.values()), 'gateChecks': checks,
                   'versusInitial': versusInitial, 'versusEpisode100': versus100,
                   'firstLifeGainVsEpisode100': firstLifeGain,
                   'commonCaptureFreeEscapesVsEpisode100': len(matched),
                   'commonCaptureFreeEscapeTimeGainVsEpisode100': (
                       statistics.mean(b['elapsedSeconds'] - a['elapsedSeconds'] for a, b in matched)
                       if matched else None)})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=Path('Pivot/Runs'))
    parser.add_argument('--seed18001-run', type=Path, help='Use a specific run directory for seed 18001')
    parser.add_argument('--seed18002-run', type=Path, help='Use a specific run directory for seed 18002')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    selected = {18001: args.seed18001_run, 18002: args.seed18002_run}
    reports = [examineSeed(args.runs / f'G1TeacherFreePilotSeed{seed}',
                          directory or args.runs / f'G1LongerTrainingSeed{seed}')
               for seed, directory in selected.items()]
    result = {
        'seeds': reports,
        'numericalGatePassedOnBothSeeds': all(item.get('numericalGatePassed', False) for item in reports),
        'limitations': ['Time to first capture, escape or timeout can change when the type of event changes.',
                        'The common capture-free subset depends on observed outcomes.',
                        'This checks a fixed development suite with seven layouts and two training seeds.',
                        'Choosing a P1 opponent also requires reviewing the route evidence and study scope.'],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    for report in reports:
        print(report['seed'], report['runStatus'], report.get('gateChecks'))


if __name__ == '__main__':
    main()
