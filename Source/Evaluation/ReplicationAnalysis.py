"""Separate seed-to-seed variability from episode-level paired comparisons."""
import statistics
import numpy as np
from Source.Evaluation.BaselineEvaluation import summarizeEpisodes


def summarizeBehavior(rows: list[dict]) -> dict:
    summary = summarizeEpisodes(rows)
    summary["meanTeamScoreSeconds"] = statistics.mean(row["returns"]["blinky"]*row["config"]["maxEpisodeSteps"]*row["config"]["stepSeconds"] for row in rows)
    successes = [row for row in rows if row["outcome"] == "escaped"]
    clean = [row for row in successes if row["captures"] == 0]
    summary["captureFreeEscapes"] = len(clean)
    summary["meanCaptureFreeEscapeSeconds"] = statistics.mean(row["elapsedSeconds"] for row in clean) if clean else None
    summary["meanSuccessfulTravelPixels"] = statistics.mean(row["behavior"]["traveledPixels"] for row in successes) if successes else None
    summary["meanSuccessfulWaitingSeconds"] = statistics.mean(row["behavior"]["stationarySteps"]*row["config"]["stepSeconds"] for row in successes) if successes else None
    summary["meanSuccessfulReversals"] = statistics.mean(row["behavior"]["reversals"] for row in successes) if successes else None
    summary["byMaze"] = {str(index): summarizeEpisodes([row for row in rows if row["mazeIndex"] == index])
                         for index in (0, 1) if any(row["mazeIndex"] == index for row in rows)}
    return summary


def comparePolicies(initial: list[dict], learned: list[dict]) -> dict:
    baseline = {row["episodeId"]: row for row in initial}
    if len(baseline) != len(initial) or {row["episodeId"] for row in learned} != set(baseline) or len(learned) != len(initial):
        raise ValueError("Comparisons require uniquely matched episode IDs")
    differences = []
    cleanTime = []
    cleanDistance = []
    for row in learned:
        other = baseline[row["episodeId"]]
        for key in ("mazeIndex", "environmentSeed", "ghostSeed", "exitColumns", "config"):
            if row[key] != other[key]:
                raise ValueError(f"Unmatched {key}")
        seconds = row["config"]["maxEpisodeSteps"]*row["config"]["stepSeconds"]
        differences.append((row["returns"]["blinky"]-other["returns"]["blinky"])*seconds)
        if row["outcome"] == other["outcome"] == "escaped" and row["captures"] == other["captures"] == 0:
            cleanTime.append(row["elapsedSeconds"]-other["elapsedSeconds"])
            cleanDistance.append(row["behavior"]["traveledPixels"]-other["behavior"]["traveledPixels"])
    values = np.array(differences)
    rng = np.random.default_rng(91023)
    bootstrap = [float(rng.choice(values, size=len(values), replace=True).mean()) for _ in range(2000)]
    return {"pairedMeanTeamScoreGainSeconds": float(values.mean()),
            "descriptiveEpisodeBootstrap95": np.quantile(bootstrap,[0.025,0.975]).tolist(),
            "bothCaptureFreeEscapePairs": len(cleanTime),
            "pairedCaptureFreeTimeGainSeconds": statistics.mean(cleanTime) if cleanTime else None,
            "pairedCaptureFreeTravelGainPixels": statistics.mean(cleanDistance) if cleanDistance else None,
            "caveat": "Capture-free subset is conditional; path length is not proof of optimality or coordination"}


def summarizeReplications(comparisons: dict) -> dict:
    gains = [row["pairedMeanTeamScoreGainSeconds"] for row in comparisons.values()]
    return {"trainingSeeds": len(gains), "positiveGainSeeds": sum(gain > 0 for gain in gains),
            "meanSeedGainSeconds": statistics.mean(gains),
            "standardDeviationAcrossSeeds": statistics.stdev(gains) if len(gains)>1 else None,
            "minSeedGainSeconds": min(gains), "maxSeedGainSeconds": max(gains),
            "caveat": "Independent training seeds are the replication units; shared evaluation rounds are not additional training replications"}
