"""Small, explicitly labelled Version 2.0 ghost PPO integration smoke test.

This is NOT training evidence or a qualification run. Use a new output directory.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess

import torch

from Source.Training.CommunicationPPOTrainer import CommunicationPPOConfig, CommunicationPPOTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description='Short G1 pipeline smoke test; no teacher, no messages')
    parser.add_argument('--pacman', type=Path, required=True, help='Existing frozen P0 policy-only .pt checkpoint')
    parser.add_argument('--output', type=Path, required=True, help='New, non-existing output directory')
    parser.add_argument('--seed', type=int, default=18000)
    parser.add_argument('--episodes', type=int, default=2)
    parser.add_argument('--max-steps', type=int, default=30)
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
    history = trainer.train()
    actorChanged = any(not torch.equal(old, now) for old, now in zip(actorBefore, trainer.team.actor.parameters()))
    criticChanged = any(not torch.equal(old, now) for old, now in zip(criticBefore, trainer.team.critic.parameters()))
    senderChanged = any(not torch.equal(old, now) for old, now in zip(senderBefore, trainer.team.sender.parameters()))
    if not actorChanged and not criticChanged:
        raise RuntimeError('No actor or critic parameter changed during PPO smoke test')
    if senderChanged:
        raise RuntimeError('Silent-mode sender parameters changed unexpectedly')
    if hashlib.sha256(args.pacman.read_bytes()).hexdigest() != trainer.pacmanHash:
        raise RuntimeError('Frozen Pac-Man checkpoint changed')
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
    args.output.mkdir(parents=True)
    checkpoint = args.output / 'GhostSmoke.pt'
    trainer.saveCheckpoint(checkpoint)
    report = {
        'purpose': 'integration smoke test only — NOT research results',
        'revision': revision,
        'config': asdict(config),
        'pacmanCheckpoint': str(args.pacman),
        'pacmanPolicyVersion': trainer.pacmanVersion,
        'pacmanSha256': trainer.pacmanHash,
        'ghostCheckpoint': str(checkpoint),
        'ghostSha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'actorChanged': actorChanged,
        'criticChanged': criticChanged,
        'silentSenderChanged': senderChanged,
        'episodeHistory': history,
    }
    (args.output / 'SmokeReport.json').write_text(json.dumps(report, indent=2))
    print('G1 smoke test passed; results are infrastructure checks, not trained-strategy evidence')
    print(f'Ghost model: {checkpoint}')
    print(f'Report: {args.output / "SmokeReport.json"}')


if __name__ == '__main__':
    main()
