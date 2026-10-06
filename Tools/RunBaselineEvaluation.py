"""Run and save a balanced reproducible baseline suite on Windows or macOS."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy
import pygame
from Source.Policies.HeuristicPacmanPolicy import HeuristicPacmanPolicy
from Source.Evaluation.BaselineEvaluation import (
    MATCHUPS, buildEpisodeSuite, runEpisode, summarizeMatchups)


def getSourceHashes() -> dict:
    root = Path(__file__).resolve().parents[1]
    paths = [path for directory in ("Source", "Game", "Tools")
             for path in (root / directory).rglob("*") if path.suffix in (".py", ".txt")]
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(paths)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=200, help="Episodes per matchup, split across both mazes")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=3600)
    parser.add_argument("--output", type=Path, default=Path("Artifacts/BaselineDevelopment.json"))
    args = parser.parse_args()
    if args.episodes < 2 or args.max_steps <= 0:
        parser.error("episodes must be at least 2 and max-steps must be positive")
    suite = buildEpisodeSuite(args.episodes, args.seed)
    results = []
    for matchup in MATCHUPS:
        for case in suite:
            results.append(runEpisode(case, matchup, args.max_steps))
            if (case["episodeId"] + 1) % 50 == 0:
                print(f"{matchup}: {case['episodeId'] + 1}/{args.episodes}", flush=True)
    summaries = summarizeMatchups(results)
    report = {"purpose": "Development evaluation; no training or baseline acceptance",
              "suiteSeed": args.seed, "maxEpisodeSteps": args.max_steps,
              "pacmanPolicy": {"name": "HeuristicPacmanPolicy", "dangerCost": 48,
                               "version": HeuristicPacmanPolicy.VERSION},
              "ghostPolicies": {"solo": "RandomGhostPolicy (contact disabled)",
                                "random": "RandomGhostPolicy", "pursuit": "PursuitGhostPolicy"},
              "runtime": {"python": sys.version, "platform": platform.platform(),
                          "numpy": numpy.__version__, "pygame": pygame.version.ver},
              "sourceHashes": getSourceHashes(), "suite": suite,
              "statisticalCaveats": [
                  "Balanced fixed placements; Wilson intervals are descriptive binomial approximations, not guarantees across layouts.",
                  "Solo and pursuit are deterministic: repeated placements repeat behavior and are not independent new evidence.",
                  "Successful delay excludes failed and timed-out runs; interpret alongside escape rate and outcome counts.",
                  "Solo heuristic is an unobstructed reference, not a proven shortest-time planner."],
              "summaries": summaries, "episodes": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({matchup: {key: value for key, value in summary.items()
                              if key not in ("byMaze", "byExitPair")}
                      for matchup, summary in summaries.items()}, indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
