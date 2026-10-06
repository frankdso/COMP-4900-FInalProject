"""Fixed-policy matched episodes; no training or environment state mutation."""
from dataclasses import asdict
import math
from pathlib import Path
import random
import statistics
import numpy as np

from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Evaluation.BehaviorMetrics import BehaviorMetrics
from Source.Environment.Maze import Maze
from Source.Environment.PacmanEnvironment import PacmanEnvironment, GHOST_IDS
from Source.Policies.HeuristicPacmanPolicy import HeuristicPacmanPolicy
from Source.Policies.PursuitGhostPolicy import PursuitGhostPolicy
from Source.Policies.RandomGhostPolicy import RandomGhostPolicy

MATCHUPS = ("solo", "random", "pursuit")


def buildEpisodeSuite(episodes: int, seed: int) -> list[dict]:
    if episodes < 2:
        raise ValueError("At least two episodes are required to cover both mazes")
    root = Path(__file__).resolve().parents[2]
    placements = {}
    for mazeIndex in (0, 1):
        data = np.loadtxt(root / "Game" / f"maze{mazeIndex + 1}.txt", dtype="<U1")
        pairs = Maze.getExitPairs(data)
        if not pairs:
            raise ValueError("Maze has no valid exit placements")
        placements[mazeIndex] = [(pair, []) for pair in pairs]
    # Balance both mazes and their placements; find reset seeds using the exact
    # exit sampler. Ghost seeds are independent, so repeated layouts vary randomly.
    nextSeeds = {0: seed, 1: seed}
    suite = []
    for episode in range(episodes):
        mazeIndex = episode % 2
        pairs = placements[mazeIndex]
        pairIndex = (episode // 2) % len(pairs)
        pair, cachedSeeds = pairs[pairIndex]
        while not cachedSeeds:
            candidate = nextSeeds[mazeIndex]
            nextSeeds[mazeIndex] += 1
            selected = random.Random(candidate).choice([item[0] for item in pairs])
            pairs[[item[0] for item in pairs].index(selected)][1].append(candidate)
        environmentSeed = cachedSeeds.pop(0)
        suite.append({"episodeId": episode, "mazeIndex": mazeIndex,
                      "environmentSeed": environmentSeed, "ghostSeed": seed + 1000000 + episode,
                      "exitColumns": list(pair)})
    return suite


def runEpisode(case: dict, matchup: str, maxSteps: int, ghostPolicy=None, recordBehavior: bool = False) -> dict:
    if matchup not in MATCHUPS and ghostPolicy is None:
        raise ValueError("Unknown matchup")
    config = EnvironmentConfig(mazeIndex=case["mazeIndex"], maxEpisodeSteps=maxSteps,
                               ghostsEnabled=matchup != "solo")
    environment = PacmanEnvironment(config)
    try:
        observations, _ = environment.reset(case["environmentSeed"])
        pacman = HeuristicPacmanPolicy()
        ghosts = ghostPolicy if ghostPolicy is not None else (
            PursuitGhostPolicy() if matchup == "pursuit" else RandomGhostPolicy(case["ghostSeed"]))
        returns = {name: 0.0 for name in observations}
        behavior = BehaviorMetrics() if recordBehavior else None
        while True:
            pacmanAction = pacman.selectAction(observations["pacman"])
            if behavior is not None:
                behavior.recordAction(observations["pacman"], pacmanAction,
                                      config.speedPixelsPerSecond * config.stepSeconds)
            observations, rewards, terminated, truncated, info = environment.step(
                pacmanAction,
                [ghosts.selectAction(observations[name]) for name in GHOST_IDS])
            if behavior is not None and info.captures == 0:
                behavior.captureFreeSteps += 1
            for name, reward in rewards.items():
                returns[name] += reward
            if terminated or truncated:
                break
        exits = environment.getGlobalState().exits
        if [int(position[0] / 16) for position in exits] != case["exitColumns"]:
            raise RuntimeError("Suite placement does not match environment sampler")
        result = {**case, "matchup": matchup, "config": asdict(config), **asdict(info),
                  "exits": exits, "returns": returns}
        if behavior is not None:
            result["behavior"] = asdict(behavior)
        return result
    finally:
        environment.close()


def getWilsonInterval(successes: int, count: int) -> list[float]:
    if count <= 0:
        raise ValueError("Interval requires episodes")
    z = 1.959963984540054
    fraction = successes / count
    denominator = 1 + z*z / count
    center = (fraction + z*z / (2*count)) / denominator
    radius = z * math.sqrt(fraction*(1-fraction)/count + z*z/(4*count*count)) / denominator
    return [max(0.0, center-radius), min(1.0, center+radius)]


def summarizeEpisodes(episodes: list[dict]) -> dict:
    successes = [episode for episode in episodes if episode["outcome"] == "escaped"]
    times = [episode["elapsedSeconds"] for episode in successes]
    return {"episodes": len(episodes), "escapes": len(successes),
            "escapeRate": len(successes)/len(episodes),
            "escapeRateWilson95": getWilsonInterval(len(successes), len(episodes)),
            "gameOvers": sum(episode["outcome"] == "lives_exhausted" for episode in episodes),
            "timeouts": sum(episode["outcome"] == "timeout" for episode in episodes),
            "meanCapturesAllEpisodes": statistics.mean(episode["captures"] for episode in episodes),
            "meanCapturesSuccessfulEscapes": statistics.mean(episode["captures"] for episode in successes) if successes else None,
            "meanSuccessfulEscapeSeconds": statistics.mean(times) if times else None,
            "medianSuccessfulEscapeSeconds": statistics.median(times) if times else None,
            "distinctMazeExitPairs": len({(episode["mazeIndex"], tuple(episode["exitColumns"])) for episode in episodes})}


def summarizeMatchups(results: list[dict]) -> dict:
    summaries = {}
    solo = {episode["episodeId"]: episode for episode in results if episode["matchup"] == "solo"}
    for matchup in MATCHUPS:
        episodes = [episode for episode in results if episode["matchup"] == matchup]
        summary = summarizeEpisodes(episodes)
        summary["byMaze"] = {str(index): summarizeEpisodes([episode for episode in episodes if episode["mazeIndex"] == index]) for index in (0, 1)}
        groups = {}
        for episode in episodes:
            key = f"maze{episode['mazeIndex'] + 1}:{episode['exitColumns']}"
            groups.setdefault(key, []).append(episode)
        summary["byExitPair"] = {key: summarizeEpisodes(group) for key, group in groups.items()}
        differences = [episode["elapsedSeconds"] - solo[episode["episodeId"]]["elapsedSeconds"]
                       for episode in episodes if episode["outcome"] == "escaped"
                       and solo[episode["episodeId"]]["outcome"] == "escaped"]
        summary["pairedSuccessfulSoloComparisons"] = len(differences)
        summary["meanSuccessfulDelayVsSoloSeconds"] = statistics.mean(differences) if differences else None
        summaries[matchup] = summary
    return summaries
