"""Matched Pac-Man comparisons with untouched frozen ghost opponents."""
from dataclasses import asdict
from pathlib import Path
import statistics

from Source.Environment.Action import Action
from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanEnvironment import PacmanEnvironment, GHOST_IDS
from Source.Evaluation.BaselineEvaluation import buildEpisodeSuite, summarizeEpisodes
from Source.Evaluation.BehaviorMetrics import BehaviorMetrics
from Source.Policies.CoordinatedGhostTeam import CoordinatedGhostTeam
from Source.Policies.CommunicatingGhostTeam import CommunicatingGhostTeam
from Source.Policies.DQNPacmanPolicy import DQNPacmanPolicy
from Source.Policies.HeuristicPacmanPolicy import HeuristicPacmanPolicy
from Source.Policies.PlanningDQNPacmanPolicy import PlanningDQNPacmanPolicy
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy
from Source.Policies.PursuitGhostPolicy import PursuitGhostPolicy
from Source.Policies.RandomGhostPolicy import RandomGhostPolicy

ROOT = Path(__file__).resolve().parents[2]
OPPONENTS = ('solo', 'random', 'pursuit', 'coordinated', 'communicating12000', 'communicating12001')
BASELINES = ('heuristic', 'junction', 'planning')
FROZEN_OPPONENT = 'frozenLearned'


def makeOpponent(name: str, seed: int, *, checkpoint: Path | None = None):
    """Load existing opponents; never optimize or save their weights."""
    if name in ('solo', 'random'):
        return RandomGhostPolicy(seed)
    if name == 'pursuit':
        return PursuitGhostPolicy()
    if name == 'coordinated':
        return CoordinatedGhostTeam()
    if name == FROZEN_OPPONENT:
        if checkpoint is None:
            raise ValueError('A specified frozen ghost checkpoint is required')
        team, _ = CommunicatingGhostTeam.loadCheckpoint(checkpoint, seed=seed, communicationMode='silent')
        for network in (team.actor, team.sender, team.critic):
            network.eval()
            network.requires_grad_(False)
        return team
    if name in ('communicating12000', 'communicating12001'):
        trainingSeed = name.removeprefix('communicating')
        path = ROOT / 'Artifacts' / 'CommunicatingGhosts' / f'Seed{trainingSeed}' / 'Communication' / 'FinalGhosts.pt'
        return CommunicatingGhostTeam.loadCheckpoint(path, seed=seed)[0]
    raise ValueError(f'Unknown opponent: {name}')


def makePacman(name: str, checkpoint: Path | None = None):
    if name == 'heuristic':
        return HeuristicPacmanPolicy()
    if name == 'junction':
        return DQNPacmanPolicy.loadCheckpoint(ROOT / 'Artifacts/PacmanDQNJunction/FinalPacman.pt')[0]
    if name == 'planning':
        return PlanningDQNPacmanPolicy.loadCheckpoint(ROOT / 'Artifacts/PlanningPacman/FinalPacman.pt')[0]
    if name == 'learned' and checkpoint is not None:
        return PacmanTimePolicy.loadCheckpoint(checkpoint)[0]
    raise ValueError('Unknown Pac-Man or missing checkpoint')


def getGhostActions(opponent, observations: dict) -> list[Action]:
    if hasattr(opponent, 'selectActions'):
        return opponent.selectActions(observations)
    return [opponent.selectAction(observations[name]) for name in GHOST_IDS]


def runTimeEpisode(case: dict, pacman, opponentName: str, maxSteps: int = 3600,
                   renderer=None, recordTrace: bool = False, opponentCheckpoint: Path | None = None) -> dict:
    config = EnvironmentConfig(mazeIndex=case['mazeIndex'], maxEpisodeSteps=maxSteps,
                               ghostsEnabled=opponentName != 'solo')
    environment = PacmanEnvironment(config)
    opponent = makeOpponent(opponentName, case['ghostSeed'], checkpoint=opponentCheckpoint)
    behavior = BehaviorMetrics()
    trace = []
    try:
        observations, _ = environment.reset(case['environmentSeed'])
        if hasattr(pacman, 'reset'):
            pacman.reset()
        while True:
            action = pacman.selectAction(observations['pacman'])
            behavior.recordAction(observations['pacman'], action, config.speedPixelsPerSecond * config.stepSeconds)
            ghostActions = getGhostActions(opponent, observations)
            observations, _, terminated, truncated, info = environment.step(action, ghostActions)
            if renderer is not None:
                renderer(environment, observations)
            if recordTrace:
                trace.append({'step': info.stepCount, 'state': asdict(observations['pacman'].state),
                              'pacmanAction': int(action), 'ghostActions': [int(value) for value in ghostActions]})
            if terminated or truncated:
                break
        horizon = maxSteps * config.stepSeconds
        return {**case, 'opponent': opponentName, **asdict(info), 'behavior': asdict(behavior),
                'exits': observations['pacman'].state.exits,
                'objectiveSeconds': -info.elapsedSeconds if info.outcome == 'escaped' else -2 * horizon,
                **({'trace': trace} if recordTrace else {})}
    finally:
        environment.close()


def summarizeTimeEpisodes(rows: list[dict]) -> dict:
    summary = summarizeEpisodes(rows)
    summary['meanObjectiveSeconds'] = statistics.mean(row['objectiveSeconds'] for row in rows)
    summary['meanReversals'] = statistics.mean(row['behavior']['reversals'] for row in rows)
    summary['meanTraveledPixels'] = statistics.mean(row['behavior']['traveledPixels'] for row in rows)
    return summary


def compareTimePolicies(rows: list[dict]) -> dict:
    """Report paired successful time as well as all-case success differences."""
    result = {}
    for opponent in sorted({row['opponent'] for row in rows}):
        selected = [row for row in rows if row['opponent'] == opponent]
        summaries = {name: summarizeTimeEpisodes([row for row in selected if row['policy'] == name])
                     for name in sorted({row['policy'] for row in selected})}
        paired = {}
        learned = {row['episodeId']: row for row in selected if row['policy'] == 'learned'}
        for name in BASELINES:
            baseline = [row for row in selected if row['policy'] == name]
            common = [(row, learned[row['episodeId']]) for row in baseline if row['episodeId'] in learned]
            times = [new['elapsedSeconds'] - old['elapsedSeconds'] for old, new in common
                     if new['outcome'] == old['outcome'] == 'escaped']
            if common:
                paired[name] = {'matchedCases': len(common), 'bothEscaped': len(times),
                                'meanLearnedMinusBaselineSeconds': statistics.mean(times) if times else None,
                                'lostEscapes': sum(old['outcome'] == 'escaped' and new['outcome'] != 'escaped' for old, new in common),
                                'gainedEscapes': sum(old['outcome'] != 'escaped' and new['outcome'] == 'escaped' for old, new in common)}
        result[opponent] = {'summaries': summaries, 'paired': paired}
    return result
