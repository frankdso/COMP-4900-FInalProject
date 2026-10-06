"""Reproducible reward ordering checks and real safe-waiting episodes."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from Source.Environment.Action import Action
from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanEnvironment import PacmanEnvironment, GHOST_IDS
from Source.Environment.RewardManager import RewardManager
from Source.Policies.RandomGhostPolicy import RandomGhostPolicy


def getScoreScenarios(config: EnvironmentConfig) -> dict:
    manager = RewardManager(config)
    horizon = config.maxEpisodeSteps
    scenarios = {
        "safe_fast_escape": (0, "escaped", max(1, horizon // 4)),
        "safe_slow_escape": (0, "escaped", horizon),
        "sacrifice_fast_escape": (1, "escaped", 1),
        "last_life_fast_escape": (config.initialLives - 1, "escaped", 1),
        "early_game_over": (config.initialLives, "lives_exhausted", 1),
        "late_game_over": (config.initialLives, "lives_exhausted", horizon),
        "safe_timeout": (0, "timeout", horizon),
        "ordinary_capture_mid_episode": (1, None, 1),
    }
    return {name: {"captures": captures, "outcome": outcome, "stepCount": steps,
                  "rewards": manager.calculateRewards(captures, outcome, steps)}
            for name, (captures, outcome, steps) in scenarios.items()}


def checkScoreOrdering(scenarios: dict) -> dict[str, bool]:
    def score(name: str, agent: str = "pacman") -> float:
        return scenarios[name]["rewards"][agent]
    return {
        "saved_life_beats_any_time_saving": score("safe_slow_escape") > score("sacrifice_fast_escape"),
        "same_lives_faster_escape_wins": score("safe_fast_escape") > score("safe_slow_escape"),
        "last_life_escape_beats_game_over": score("last_life_fast_escape") > score("early_game_over"),
        "escape_beats_waiting_timeout": score("safe_slow_escape") > score("safe_timeout"),
        "ghosts_prefer_longer_escape": score("safe_slow_escape", "blinky") > score("safe_fast_escape", "blinky"),
        "ghosts_do_not_cash_out_by_killing": score("late_game_over", "blinky") == score("early_game_over", "blinky") == 0,
        "timeout_is_bounded_delay": score("safe_timeout", "blinky") == 1,
        "ordinary_capture_has_no_immediate_credit": all(value == 0 for value in scenarios["ordinary_capture_mid_episode"]["rewards"].values()),
    }


def runWaitingEpisode(mazeIndex: int, seed: int, maxSteps: int) -> dict:
    # Disable contact to isolate whether waiting alone earns Pac-Man anything.
    config = EnvironmentConfig(mazeIndex=mazeIndex, maxEpisodeSteps=maxSteps, ghostsEnabled=False)
    environment = PacmanEnvironment(config)
    try:
        observations, _ = environment.reset(seed)
        ghosts = RandomGhostPolicy(seed)
        returns = {name: 0.0 for name in observations}
        for _ in range(maxSteps):
            observations, rewards, terminated, truncated, info = environment.step(
                Action.STAY, [ghosts.selectAction(observations[name]) for name in GHOST_IDS])
            for name, reward in rewards.items():
                returns[name] += reward
            if terminated or truncated:
                break
        return {"mazeIndex": mazeIndex, **asdict(info), "returns": returns,
                "passed": info.outcome == "timeout" and info.captures == 0 and returns["pacman"] == 0}
    finally:
        environment.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("Artifacts/RewardSpike.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=3600)
    args = parser.parse_args()
    config = EnvironmentConfig(maxEpisodeSteps=args.max_steps)
    scenarios = getScoreScenarios(config)
    checks = checkScoreOrdering(scenarios)
    waiting = [runWaitingEpisode(index, args.seed, args.max_steps) for index in (0, 1)]
    passed = all(checks.values()) and all(result["passed"] for result in waiting)
    report = {"config": asdict(config), "requiredDiscount": 1.0,
              "scope": "Constructed reward comparisons and actual isolated waiting; no learned-policy evidence",
              "scenarios": scenarios, "checks": checks, "waitingEpisodes": waiting, "passed": passed}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"checks": checks, "waitingEpisodes": waiting, "passed": passed}))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
