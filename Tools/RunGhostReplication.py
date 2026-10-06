"""Replicate fixed ghost training across seeds with portable worker processes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
import multiprocessing
from pathlib import Path
import statistics

import numpy as np
from Source.Evaluation.BaselineEvaluation import buildEpisodeSuite, runEpisode
from Source.Evaluation.ReplicationAnalysis import summarizeBehavior, comparePolicies, summarizeReplications
from Source.Policies.LearnedGhostPolicy import LearnedGhostPolicy
from Source.Training.GhostTrainer import GhostTrainer, GhostTrainingConfig, getPacmanHash
from Tools.RunBaselineEvaluation import getSourceHashes


def writeJson(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def trainReplication(configData: dict, directory: str) -> str:
    config = GhostTrainingConfig(**configData)
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    trainer = GhostTrainer(config)
    trainer.saveCheckpoint(output / "InitialGhostPolicy.json")
    def progress(rows):
        recent = rows[-100:]
        print(f"seed {config.seed} training {len(rows)}/{config.episodes}: "
              f"credit {statistics.mean(row['teamScoreSeconds'] for row in recent):.2f}s", flush=True)
        trainer.saveCheckpoint(output / "LatestGhostPolicy.json")
        writeJson(output / "TrainingProgress.json", {"config": configData, "completedEpisodes": len(rows),
                    "pacmanHash": trainer.pacmanHash, "episodes": rows})
    rows = trainer.train(progress)
    checkpoint = output / "FinalGhostPolicy.json"
    trainer.saveCheckpoint(checkpoint)
    writeJson(output / "Training.json", {"config": configData, "pacmanHash": trainer.pacmanHash, "episodes": rows})
    return str(checkpoint)


def evaluateReplication(name: str, checkpoint: str | None, suite: list[dict],
                        maxSteps: int, outputPath: str) -> str:
    weights = None
    fingerprint = None
    if checkpoint:
        policy, metadata = LearnedGhostPolicy.loadCheckpoint(Path(checkpoint))
        if metadata["pacmanHash"] != getPacmanHash():
            raise RuntimeError("Checkpoint opponent mismatch")
        weights = policy.weights.copy()
        fingerprint = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    rows = []
    for case in suite:
        policy = LearnedGhostPolicy(case["ghostSeed"], weights) if checkpoint or name == "untrained" else None
        matchup = "learned" if checkpoint else name
        rows.append(runEpisode(case, matchup, maxSteps, policy, recordBehavior=True))
        if (case["episodeId"]+1) % 100 == 0:
            print(f"{name} evaluation {case['episodeId']+1}/{len(suite)}", flush=True)
            writeJson(Path(outputPath).with_name(Path(outputPath).stem+"Progress.json"),
                      {"name": name, "completedEpisodes": len(rows), "episodes": rows})
    writeJson(Path(outputPath), {"name": name, "checkpoint": checkpoint, "checkpointHash": fingerprint,
                               "suite": suite, "summary": summarizeBehavior(rows), "episodes": rows})
    return outputPath


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[7000,7001,7002])
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--eval-episodes", type=int, default=500)
    parser.add_argument("--eval-seed", type=int, default=70000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--reuse-checkpoint", type=Path, default=Path("Artifacts/GhostLearningSpike/FinalGhostPolicy.json"))
    parser.add_argument("--output", type=Path, default=Path("Artifacts/GhostReplication"))
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds)<2:
        parser.error("Use at least two distinct training seeds")
    if args.eval_episodes<2 or args.workers<1:
        parser.error("eval-episodes must be at least 2 and workers positive")
    configs = {seed: GhostTrainingConfig(episodes=args.episodes,seed=seed) for seed in args.seeds}
    suite = buildEpisodeSuite(args.eval_episodes,args.eval_seed)
    for config in configs.values():
        rng = np.random.default_rng(config.seed+1)
        seeds = {int(rng.integers(0,2**31)) for _ in range(config.episodes)}
        if seeds.intersection(case["environmentSeed"] for case in suite):
            parser.error("Training and evaluation reset seeds overlap")
    sourceHashes = getSourceHashes()
    pacmanHash = getPacmanHash()
    args.output.mkdir(parents=True,exist_ok=True)
    plan = {"trainingConfigs": {str(seed):asdict(config) for seed,config in configs.items()},
            "evaluationSuite":suite,"evaluationSeed":args.eval_seed,"workers":args.workers,
            "pacmanHash":pacmanHash,"sourceHashes":sourceHashes,
            "policySelection":"Final checkpoint after fixed episode count; no best-seed selection",
            "replicationUnit":"Independent training run, not pooled episode"}
    writeJson(args.output/"Plan.json",plan)
    checkpoints = {}
    if args.reuse_checkpoint.exists():
        _, metadata = LearnedGhostPolicy.loadCheckpoint(args.reuse_checkpoint)
        seed = metadata["trainingConfig"]["seed"]
        if seed in configs:
            if metadata["trainingConfig"] != asdict(configs[seed]) or metadata["pacmanHash"] != pacmanHash:
                parser.error("Reused checkpoint differs from replication protocol")
            # Compare actual environment/policy/training source with the old experiment.
            oldReportPath=args.reuse_checkpoint.parent/"Report.json"
            if oldReportPath.exists():
                old=json.loads(oldReportPath.read_text(encoding="utf-8"))
                for path,digest in old["sourceHashes"].items():
                    if path.startswith(("Source/Environment/","Source/Policies/","Source/Training/")) and sourceHashes.get(path)!=digest:
                        parser.error(f"Core experiment source changed: {path}")
            checkpoints[seed]=str(args.reuse_checkpoint.resolve())
            print(f"Reusing completed seed {seed}",flush=True)
    evaluations={}
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        trainingJobs={pool.submit(trainReplication,asdict(config),str((args.output/f"Seed{seed}").resolve())):seed
                      for seed,config in configs.items() if seed not in checkpoints}
        evalJobs={}
        for name in ("solo","random","pursuit","untrained"):
            path=str((args.output/f"Evaluation{name.title()}.json").resolve())
            evalJobs[pool.submit(evaluateReplication,name,None,suite,3600,path)]=name
        for seed,checkpoint in checkpoints.items():
            name=f"seed{seed}"
            path=str((args.output/f"EvaluationSeed{seed}.json").resolve())
            evalJobs[pool.submit(evaluateReplication,name,checkpoint,suite,3600,path)]=name
        for job in as_completed(trainingJobs):
            seed=trainingJobs[job]
            checkpoints[seed]=job.result()
            name=f"seed{seed}"
            path=str((args.output/f"EvaluationSeed{seed}.json").resolve())
            evalJobs[pool.submit(evaluateReplication,name,checkpoints[seed],suite,3600,path)]=name
        for job in as_completed(evalJobs):
            evaluations[evalJobs[job]]=json.loads(Path(job.result()).read_text(encoding="utf-8"))
    if getPacmanHash()!=pacmanHash or getSourceHashes()!=sourceHashes:
        raise RuntimeError("Experiment source changed during replication")
    initial=evaluations["untrained"]["episodes"]
    comparisons={str(seed):comparePolicies(initial,evaluations[f"seed{seed}"]["episodes"]) for seed in configs}
    aggregate=summarizeReplications(comparisons)
    report={"plan":plan,"checkpoints":{str(seed):path for seed,path in checkpoints.items()},
            "summaries":{name:record["summary"] for name,record in evaluations.items()},
            "comparisons":comparisons,"aggregate":aggregate,
            "limitations":["Three training seeds remain a small replication sample","Same two mazes and seven exit pairs",
                           "Conditional capture-free comparisons can have selection bias","No proof of learned coordination"]}
    writeJson(args.output/"Report.json",report)
    print(json.dumps({"comparisons":comparisons,"aggregate":aggregate},indent=2))


if __name__ == "__main__":
    main()
