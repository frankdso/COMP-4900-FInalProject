"""Small, explicitly labelled Version 2.0 ghost PPO integration smoke test.

This is NOT training evidence or a qualification run. Use a new output directory.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time
import zipfile

import torch

from Source.Training.CommunicationPPOTrainer import CommunicationPPOConfig, CommunicationPPOTrainer
from Source.Policies.CommunicatingGhostTeam import CommunicatingGhostTeam
from Tools.RunBaselineEvaluation import getSourceHashes


def main() -> None:
    parser = argparse.ArgumentParser(description='Short G1 pipeline smoke test; no teacher, no messages')
    parser.add_argument('--pacman', type=Path, required=True, help='Existing frozen P0 policy-only .pt checkpoint')
    parser.add_argument('--output', type=Path, required=True, help='New, non-existing output directory')
    parser.add_argument('--seed', type=int, default=18000)
    parser.add_argument('--episodes', type=int, default=2)
    parser.add_argument('--max-steps', type=int, default=30)
    parser.add_argument('--owner', default='Francis D Souza')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a new directory')
    if not args.pacman.is_file():
        parser.error('P0 checkpoint is missing')
    if args.episodes < 1 or args.max_steps < 1:
        parser.error('Episodes and max-steps must be positive')
    config = CommunicationPPOConfig(
        seed=args.seed, episodes=args.episodes, maxEpisodeSteps=args.max_steps,
        batchEpisodes=1, demonstrationEpisodes=0, demonstrationUpdates=0,
        communication=False)
    trainer = CommunicationPPOTrainer(config, args.pacman)
    # Snapshot parameters so this smoke test verifies a real PPO update.
    actorBefore = [parameter.detach().clone() for parameter in trainer.team.actor.parameters()]
    criticBefore = [parameter.detach().clone() for parameter in trainer.team.critic.parameters()]
    senderBefore = [parameter.detach().clone() for parameter in trainer.team.sender.parameters()]
    pacmanBefore = {name: value.detach().clone() for name, value in trainer.pacman.network.state_dict().items()}
    started = time.perf_counter()
    history = trainer.train()
    wallSeconds = time.perf_counter() - started
    actorChanged = any(not torch.equal(old, now) for old, now in zip(actorBefore, trainer.team.actor.parameters()))
    criticChanged = any(not torch.equal(old, now) for old, now in zip(criticBefore, trainer.team.critic.parameters()))
    senderChanged = any(not torch.equal(old, now) for old, now in zip(senderBefore, trainer.team.sender.parameters()))
    if not actorChanged and not criticChanged:
        raise RuntimeError('No actor or critic parameter changed during PPO smoke test')
    if senderChanged:
        raise RuntimeError('Silent-mode sender parameters changed unexpectedly')
    networks = (trainer.team.actor, trainer.team.critic, trainer.team.sender)
    if not all(torch.isfinite(value).all() for network in networks for value in network.parameters()):
        raise RuntimeError('Nonfinite ghost parameters')
    if trainer.demonstrations or trainer.demonstrationHistory:
        raise RuntimeError('Unexpected teacher data in teacher-free run')
    if any(not torch.equal(value, trainer.pacman.network.state_dict()[name]) for name, value in pacmanBefore.items()):
        raise RuntimeError('Frozen in-memory Pac-Man weights changed')
    if hashlib.sha256(args.pacman.read_bytes()).hexdigest() != trainer.pacmanHash:
        raise RuntimeError('Frozen Pac-Man checkpoint changed')
    root = Path(__file__).resolve().parents[1]
    git = ['git', '-c', f'safe.directory={root.as_posix()}']
    revision = subprocess.run([*git, 'rev-parse', 'HEAD'], cwd=root,
                              capture_output=True, text=True, check=True).stdout.strip()
    trackedDiff = subprocess.run([*git, 'diff', 'HEAD'], cwd=root,
                                 capture_output=True, check=True).stdout
    sourceHashes = getSourceHashes()
    args.output.mkdir(parents=True)
    checkpoint = args.output / 'GhostSmoke.pt'
    trainer.saveCheckpoint(checkpoint)
    loaded, metadata = CommunicatingGhostTeam.loadCheckpoint(checkpoint, communicationMode='silent')
    if any(not torch.equal(value, loaded.actor.state_dict()[name]) for name, value in trainer.team.actor.state_dict().items()):
        raise RuntimeError('Saved actor does not reload exactly')
    report = {
        'purpose': 'integration smoke test only — NOT research results',
        'dateUtc': datetime.now(timezone.utc).isoformat(),
        'owner': args.owner,
        'status': 'complete_smoke_only',
        'hypothesis': 'Teacher-free silent PPO executes genuine finite updates while preserving frozen P0.',
        'algorithm': 'Shared movement actor, centralized critic, joint clipped PPO and GAE; gamma=1',
        'actorArchitecture': str(trainer.team.actor),
        'criticArchitecture': str(trainer.team.critic),
        'startingGhostCheckpoint': None,
        'revision': revision,
        'sourceHashes': sourceHashes,
        'trackedDiffSha256': hashlib.sha256(trackedDiff).hexdigest(),
        'runtime': {'python': platform.python_version(), 'platform': platform.platform(), 'torch': str(torch.__version__)},
        'config': asdict(config),
        'pacmanCheckpoint': str(args.pacman),
        'pacmanPolicyVersion': trainer.pacmanVersion,
        'pacmanSha256': trainer.pacmanHash,
        'ghostCheckpoint': str(checkpoint),
        'ghostSha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'actorChanged': actorChanged,
        'criticChanged': criticChanged,
        'silentSenderChanged': senderChanged,
        'frozenPacmanWeightsUnchanged': True,
        'frozenPacmanGradientsDisabled': all(not value.requires_grad for value in trainer.pacman.network.parameters()),
        'teacherEpisodes': len(trainer.demonstrationHistory),
        'teacherExamples': len(trainer.demonstrations),
        'allGhostParametersFinite': True,
        'checkpointReloadVerified': True,
        'reloadedCommunicationEnabled': metadata['communicationEnabled'],
        'metrics': dict(trainer.metrics),
        'wallSeconds': wallSeconds,
        'simulationFramesPerSecond': trainer.metrics['simulationFrames'] / max(wallSeconds, 1e-9),
        'limitations': ['Only an integration check; no learning or cooperation claim.',
                        'Sender architecture remains for compatibility; silent messages are constant.',
                        'Frame-level PPO credit assignment is still an open feasibility concern.'],
        'aiAssistance': 'AI-assisted implementation and automated checks; human code/experiment review still required.',
        'episodeHistory': history,
    }
    with zipfile.ZipFile(args.output / 'SmokeSource.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for name in sourceHashes:
            archive.write(root / name, name)
        archive.write(root / 'requirements.txt', 'requirements.txt')
    (args.output / 'SmokeReport.json').write_text(json.dumps(report, indent=2))
    print('G1 smoke test passed; results are infrastructure checks, not trained-strategy evidence')
    print(f'Ghost model: {checkpoint}')
    print(f'Report: {args.output / "SmokeReport.json"}')


if __name__ == '__main__':
    main()
