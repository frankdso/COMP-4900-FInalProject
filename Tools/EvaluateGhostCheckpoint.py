"""Evaluate a frozen ghost checkpoint without running or resuming training."""
import argparse
import json
from pathlib import Path
import numpy as np

from Source.Evaluation.BaselineEvaluation import buildEpisodeSuite
from Source.Policies.LearnedGhostPolicy import LearnedGhostPolicy
from Source.Training.GhostTrainer import getPacmanHash
from Tools.RunBaselineEvaluation import getSourceHashes
from Tools.TrainGhostSpike import evaluatePolicies


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("Artifacts/GhostLearningSpike/FinalGhostPolicy.json"))
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=60000)
    parser.add_argument("--output", type=Path, default=Path("Artifacts/GhostLearningSpike/Evaluation1000.json"))
    args = parser.parse_args()
    if args.episodes < 2:
        parser.error("episodes must be at least 2")
    policy, metadata = LearnedGhostPolicy.loadCheckpoint(args.checkpoint)
    if metadata["pacmanHash"] != getPacmanHash():
        parser.error("Pac-Man differs from the checkpoint's frozen opponent")
    suite = buildEpisodeSuite(args.episodes, args.seed)
    config = metadata["trainingConfig"]
    trainingRng = np.random.default_rng(config["seed"]+1)
    trainingSeeds = {int(trainingRng.integers(0, 2**31)) for _ in range(config["episodes"])}
    if trainingSeeds.intersection(case["environmentSeed"] for case in suite):
        parser.error("Evaluation reset seeds overlap training")
    before = policy.weights.copy()
    evaluation = evaluatePolicies(policy, suite, config["maxEpisodeSteps"])
    if not np.array_equal(policy.weights, before) or metadata["pacmanHash"] != getPacmanHash():
        raise RuntimeError("Policy changed during evaluation")
    report = {"purpose": "Frozen checkpoint evaluation; no updates", "checkpoint": str(args.checkpoint),
              "metadata": metadata, "suiteSeed": args.seed, "suite": suite,
              "sourceHashes": getSourceHashes(), "evaluation": evaluation}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"summaries": evaluation["summaries"], "comparison": evaluation["comparison"]}, indent=2))


if __name__ == "__main__":
    main()
