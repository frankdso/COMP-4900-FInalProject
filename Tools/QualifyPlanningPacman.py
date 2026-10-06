"""Fresh qualification of an explicitly labeled planning/DQN hybrid opponent."""
import argparse
import hashlib
from pathlib import Path
import zipfile
from Source.Policies.DQNPacmanPolicy import DQNPacmanPolicy
from Source.Policies.PlanningDQNPacmanPolicy import PlanningDQNPacmanPolicy
from Source.Policies.RandomGhostPolicy import RandomGhostPolicy
from Source.Policies.PursuitGhostPolicy import PursuitGhostPolicy
from Source.Evaluation.BaselineEvaluation import buildEpisodeSuite
from Source.Evaluation.NeuralEvaluation import runNeuralEpisode, checkPacmanAcceptance
from Source.Evaluation.ReplicationAnalysis import summarizeBehavior
from Tools.RunBaselineEvaluation import getSourceHashes
from Tools.RunGhostReplication import writeJson


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=Path('Artifacts/PacmanDQNJunction/FinalPacman.pt'))
    parser.add_argument('--output', type=Path, default=Path('Artifacts/PlanningPacman'))
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--suite-seed', type=int, default=150000)
    args = parser.parse_args()
    source, metadata = DQNPacmanPolicy.loadCheckpoint(args.source)
    policy = PlanningDQNPacmanPolicy(network=source.network)
    hashes = getSourceHashes()
    provenance = {'sourceCheckpoint': args.source.as_posix(),
                  'sourceCheckpointHash': hashlib.sha256(args.source.read_bytes()).hexdigest(),
                  'originalTraining': metadata, 'clearAreaRadiusPixels': policy.CLEAR_AREA_RADIUS,
                  'controller': 'Fixed route planning in clear areas; trained junction DQN near ghosts; fixed corridor avoidance'}
    writeJson(args.output / 'Plan.json', {'provenance': provenance, 'sourceHashes': hashes,
              'suiteSeed': args.suite_seed, 'episodesPerMatchup': args.episodes,
              'gates': ['solo100%/<=6s', 'random>=98%/<=0.5 captures', 'pursuit>=98%/<=0.5 captures'],
              'selection': 'Fixed final source weights; no further training or intermediate checkpoint selection'})
    with zipfile.ZipFile(args.output / 'ExperimentSource.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in hashes:
            archive.write(path, path)
    checkpoint = args.output / 'FinalPacman.pt'
    policy.saveCheckpoint(checkpoint, provenance)
    suite = buildEpisodeSuite(args.episodes, args.suite_seed)
    summaries, rows = {}, []
    for matchup in ('solo', 'random', 'pursuit'):
        selected = []
        for case in suite:
            frozen, _ = PlanningDQNPacmanPolicy.loadCheckpoint(checkpoint)
            ghosts = PursuitGhostPolicy() if matchup == 'pursuit' else RandomGhostPolicy(case['ghostSeed'])
            selected.append(runNeuralEpisode({**case, 'matchup': matchup}, frozen, ghosts))
        summaries[matchup] = summarizeBehavior(selected)
        rows.extend(selected)
        print(f'{matchup}: {summaries[matchup]["escapes"]}/{args.episodes}, '
              f'time {summaries[matchup]["meanSuccessfulEscapeSeconds"]:.3f}, '
              f'captures {summaries[matchup]["meanCapturesAllEpisodes"]:.3f}', flush=True)
    gates = checkPacmanAcceptance(summaries)
    for path, digest in hashes.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'Qualification source changed: {path}')
    writeJson(args.output / 'Report.json', {'provenance': provenance, 'sourceHashes': hashes,
        'checkpointHash': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'evaluation': {'accepted': all(gates.values()), 'gates': gates, 'summaries': summaries,
                       'suite': suite, 'episodes': rows}})
    print('Planning/DQN opponent accepted:', all(gates.values()), gates, flush=True)


if __name__ == '__main__':
    main()
