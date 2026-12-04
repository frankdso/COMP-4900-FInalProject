"""Verify a completed P1 pair and report the planned development comparison."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import zipfile

from Pivot.RunP1Pair import ARMS, OPPONENTS, ROOT, fileHash
from Source.Environment.EnvironmentConfig import EnvironmentConfig


def verifyTraining(run: Path, plan: dict) -> tuple[dict, list[int]]:
    profile = plan['profile']
    if not plan['startingWeightsMatch'] or not plan['optimizerAndReplayStartFresh']:
        raise ValueError('Matched initialization was not recorded')
    schedule = profile['schedule']
    updateFrames = list(range(schedule['firstUpdateFrame'], schedule['frames'] + 1, schedule['updateEveryFrames']))
    trials = {arm: json.loads((run / f'{arm}Training.json').read_text(encoding='utf-8')) for arm in ARMS}
    configs = list(plan['armConfigs'].values())
    changed = {key for key in configs[0] if configs[0][key] != configs[1][key]}
    if changed != {'opponents', 'frozenGhostCheckpoint'}:
        raise ValueError('The arm configurations differ beyond the opponent')
    for arm, trial in trials.items():
        if (trial['frames'] != schedule['frames'] or trial['updates'] != len(updateFrames)
                or trial['updateFrames'] != updateFrames
                or fileHash(run / f'{arm}.pt') != trial['checkpointSha256']):
            raise ValueError(f'{arm}: paired budget or checkpoint hash differs')
    for role in ('p0', 'g1'):
        if fileHash(ROOT / profile[role]['checkpoint']) != plan['inputHashes'][role]:
            raise ValueError(f'{role}: pinned checkpoint changed')
    with zipfile.ZipFile(run / 'Source.zip') as archive:
        archived = {name: hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist()}
        if archived != plan['sourceHashes']:
            raise ValueError('Archived source differs from the recorded training manifest')
    return trials, updateFrames


def reportRun(run: Path) -> str:
    read = lambda name: json.loads((run / name).read_text(encoding='utf-8'))
    plan, status, evaluation = (read(name) for name in ('Plan.json', 'Status.json', 'Evaluation.json'))
    profile = plan['profile']
    if status['status'] != 'complete' or status['purpose'] != profile['purpose'] or not status['inputsUnchanged']:
        raise ValueError('Expected a completed run with intact inputs')
    _, updateFrames = verifyTraining(run, plan)
    schedule = profile['schedule']

    cases = plan['cases']
    opponents = OPPONENTS
    transferTest = False
    independentTest = False
    lockedTest = (run / 'LockedSuite.json').is_file()
    if lockedTest:
        suite = read('LockedSuite.json')
        identity = read('EvaluationPlan.json')['identity']
        if (fileHash(run / 'LockedSuite.json') != identity['lockedSuiteSha256']
                or suite['cases'] != identity['cases']):
            raise ValueError('Evaluation no longer matches its locked test manifest')
        cases = suite['cases']
        transferTest = suite['kind'] == 'locked_transfer_test'
        if transferTest:
            opponents = suite['opponents']
            transferGhost = suite['transferGhost']
            if (opponents != identity['opponents'] or transferGhost != identity['transferGhost']
                    or fileHash(ROOT / transferGhost['checkpoint']) != transferGhost['sha256']):
                raise ValueError('Transfer opponents do not match the locked manifest')
        independentTest = suite['kind'] == 'locked_independent_ghost_test'
        if independentTest:
            opponents = suite['opponents']
            ghosts = identity['transferGhost']
            expectedCheckpoint = (Path(suite['ghostRun']) / suite['ghostCheckpoint']).as_posix()
            if (opponents != identity['opponents'] or ghosts['checkpoint'] != expectedCheckpoint
                    or ghosts['trainingPacman'] != suite['trainingPacman']
                    or fileHash(ROOT / expectedCheckpoint) != ghosts['sha256']):
                raise ValueError('Independent test opponent does not match the frozen run')
    expectedCases = [(case['episodeId'], case['environmentSeed'], case['ghostSeed'], case['mazeIndex'])
                     for case in cases]
    horizon = profile['episodeSteps'] * EnvironmentConfig().stepSeconds
    timed = 'The evaluation took' if status.get('evaluationOnly') else 'The run took'
    title = 'locked transfer test' if transferTest else 'locked-seed test' if lockedTest else profile['purpose']
    if independentTest:
        title = 'locked independent-ghost test'
    lines = [f"# P1 paired {title} run", '',
             f"Training seed {profile['trainingSeed']}. Both arms started from P0 and used "
             f"**{schedule['frames']:,} frames and {len(updateFrames):,} optimizer updates each**. "
             f"{timed} {status['wallSeconds']:.1f} seconds.", '',
             f"Evaluation used {len(expectedCases)} matched cases per policy and opponent. The score is negative "
             f"escape time, with { -2 * horizon:g} points for a failed round. Higher scores are better.", '',
             '| Test opponent | Pac-Man | Mean score | Escapes | Mean time among escapes | Mean captures |',
             '|---|---|---:|---:|---:|---:|']
    for team in opponents:
        for policy in ('P0', *ARMS):
            rows = evaluation[team]['episodes'][policy]
            if [(row['episodeId'], row['environmentSeed'], row['ghostSeed'], row['mazeIndex'])
                    for row in rows] != expectedCases:
                raise ValueError(f'{team} vs {policy}: recorded cases differ')
            summary = evaluation[team]['summaries'][policy]
            escapeTime = summary['meanSuccessfulEscapeSeconds']
            timeText = f'{escapeTime:.2f} s' if escapeTime is not None else '—'
            lines.append(
                f"| {team} | {policy} | {summary['meanObjectiveSeconds']:.2f} | "
                f"{summary['escapes']}/{summary['episodes']} | {timeText} | {summary['meanCapturesAllEpisodes']:.2f} |")
    lines += ['', 'P1 minus P1-Control on the same cases', '']
    deltas = []
    for team in opponents:
        result = evaluation[team]['paired']['P1VsControl']
        delta = result['meanCandidateMinusReferenceObjectiveSeconds']
        deltas.append(delta)
        meanTime = result['meanCandidateMinusReferenceEscapeSeconds']
        timeText = (f"{meanTime:+.2f} s across {result['bothEscaped']} cases both escaped"
                    if meanTime is not None else 'zero cases both escaped')
        lines.append(f"- **{team}** · score {delta:+.2f}, {result['gainedEscapes']} gained and "
                     f"{result['lostEscapes']} lost escapes, escape time {timeText}.")
    if not independentTest:
        lines += ['', f'Equal-weight mean score difference across the two opponents: **{statistics.mean(deltas):+.2f}**.']
    lines += ['', 'P1 and P1-Control each have a separate comparison with P0 in the raw evaluation. '
              'Paired successful times describe cases that both policies escaped.', '']
    if independentTest:
        lines += ['This opponent was trained against the separate seed-21001 Pac-Man. The two Pac-Man '
                  'adaptation arms and P0 were frozen during evaluation. The 28 cases cover seven familiar layouts.', '']
    elif transferTest:
        lines += ['The learned team uses seed 18001 at episode 300. Pursuit is a deterministic rule team, '
                  'so its 28 case slots represent seven distinct layouts. Both opponents were excluded from '
                  'the two adaptation arms. The original P0 had prior pursuit exposure.', '']
    elif lockedTest:
        lines += ['The locked suite has four slots per familiar maze and exit layout. G1 uses new opponent seeds. '
                  'The handwritten opponent repeats the same deterministic game across slots of a layout, '
                  'so its 28 case slots represent seven distinct layouts. Each report covers one training seed.', '']
    else:
        lines += ['This run uses one training seed and recurring maze layouts on the known development suite. '
                  'Use independent training seeds and a separate test suite before drawing a general conclusion.', '']
    return '\n'.join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = reportRun(args.run)
    if args.output is None:
        print(report)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(report)


if __name__ == '__main__':
    main()
