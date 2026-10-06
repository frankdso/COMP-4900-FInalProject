"""Train four shared-policy ghosts and evaluate checkpoints on separate seeds."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import statistics
import numpy as np

from Source.Evaluation.BaselineEvaluation import buildEpisodeSuite, runEpisode, summarizeEpisodes
from Source.Policies.HeuristicPacmanPolicy import HeuristicPacmanPolicy
from Source.Policies.LearnedGhostPolicy import LearnedGhostPolicy
from Source.Training.GhostTrainer import GhostTrainer, GhostTrainingConfig, getPacmanHash
from Tools.RunBaselineEvaluation import getSourceHashes


def evaluatePolicies(policy, suite, maxSteps):
    results = []
    for name in ("random", "pursuit", "untrained", "learned"):
        for case in suite:
            ghostPolicy = None
            if name in ("untrained", "learned"):
                ghostPolicy = LearnedGhostPolicy(case["ghostSeed"], policy.weights if name == "learned" else None)
            results.append(runEpisode(case, name, maxSteps, ghostPolicy))
            if (case["episodeId"]+1) % 50 == 0:
                print(f"evaluation {name}: {case['episodeId']+1}/{len(suite)}", flush=True)
    summaries = {}
    horizonSeconds = maxSteps / 30
    for name in ("random", "pursuit", "untrained", "learned"):
        rows = [row for row in results if row["matchup"] == name]
        summary = summarizeEpisodes(rows)
        summary["meanTeamScoreSeconds"] = statistics.mean(row["returns"]["blinky"]*horizonSeconds for row in rows)
        summary["byMaze"] = {str(index): summarizeEpisodes([row for row in rows if row["mazeIndex"] == index]) for index in (0, 1)}
        summaries[name] = summary
    initial = {row["episodeId"]: row for row in results if row["matchup"] == "untrained"}
    learned = [row for row in results if row["matchup"] == "learned"]
    differences = np.array([(row["returns"]["blinky"]-initial[row["episodeId"]]["returns"]["blinky"])*horizonSeconds for row in learned])
    # Descriptive paired bootstrap; fixed layouts limit population generalization.
    rng = np.random.default_rng(91023)
    bootstrap = [float(rng.choice(differences, size=len(differences), replace=True).mean()) for _ in range(2000)]
    comparison = {"pairedMeanTeamScoreGainSeconds": float(differences.mean()),
                  "descriptiveBootstrap95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
                  "caveat": "One training seed and fixed layouts; not proof of generalization or learned coordination"}
    return {"summaries": summaries, "comparison": comparison, "episodes": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--eval-episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7000)
    parser.add_argument("--eval-seed", type=int, default=50000)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--max-steps", type=int, default=3600)
    parser.add_argument("--output", type=Path, default=Path("Artifacts/GhostLearningSpike"))
    args = parser.parse_args()
    if args.eval_episodes < 2:
        parser.error("eval-episodes must be at least 2")
    config = GhostTrainingConfig(episodes=args.episodes, seed=args.seed,
                                learningRate=args.learning_rate, maxEpisodeSteps=args.max_steps)
    trainer = GhostTrainer(config)
    args.output.mkdir(parents=True, exist_ok=True)
    trainer.saveCheckpoint(args.output / "InitialGhostPolicy.json")
    def progress(rows):
        recent = rows[-100:]
        print(f"training {len(rows)}/{config.episodes}: team score {statistics.mean(row['teamScoreSeconds'] for row in recent):.2f}s, "
              f"game-overs {sum(row['outcome']=='lives_exhausted' for row in recent)}", flush=True)
        trainer.saveCheckpoint(args.output / "LatestGhostPolicy.json")
    training = trainer.train(progress)
    trainer.saveCheckpoint(args.output / "FinalGhostPolicy.json")
    # All policy updates finish before the evaluation suite is run.
    evaluationSuite = buildEpisodeSuite(args.eval_episodes, args.eval_seed)
    trainingSeeds = {row["seed"] for row in training}
    if trainingSeeds.intersection(case["environmentSeed"] for case in evaluationSuite):
        raise RuntimeError("Training and evaluation reset seeds overlap")
    evaluation = evaluatePolicies(trainer.policy, evaluationSuite, args.max_steps)
    if getPacmanHash() != trainer.pacmanHash:
        raise RuntimeError("Frozen Pac-Man changed during evaluation")
    report = {"algorithm": "Shared linear softmax episodic REINFORCE", "discount": 1.0,
              "config": asdict(config), "pacmanVersion": HeuristicPacmanPolicy.VERSION,
              "pacmanHash": trainer.pacmanHash, "sourceHashes": getSourceHashes(),
              "evaluationSeed": args.eval_seed, "evaluationSuite": evaluationSuite,
              "training": training, "evaluation": evaluation,
              "limitations": ["Single training seed", "Only two mazes and seven exit pairs", "No proof of learned coordination",
                              "No PPO, neural network, recurrent memory, or adaptive Pac-Man"]}
    (args.output / "Report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"summaries": evaluation["summaries"], "comparison": evaluation["comparison"]}, indent=2))


if __name__ == "__main__":
    main()
