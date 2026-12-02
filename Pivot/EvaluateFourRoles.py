"""Run the scripted four-role feasibility check and audit alternatives to capture."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import torch
from Game import constants
from Pivot.AnalyzeG1Coverage import GHOST_NAMES, MOVEMENT, buildNodes, updateAccess
from Pivot.FourRoleGhostTeam import CAPTURE_BUDGET, FourRoleGhostTeam, ROLES
from Pivot.RescoreG1Streaks import checkHash, read
from Pivot.RunG1Pilot import ROOT, writeJson
from Source.Environment.CollisionManager import CollisionManager
from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.MovementManager import Actor
from Source.Environment.PacmanEnvironment import PacmanEnvironment
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy


def contactingGhost(obs, actions, distance):
    """Recover the simulator's first contacting ghost before respawn erased its position."""
    nodes = buildNodes(obs.connections)
    movements = []
    for old, action, name in zip(obs.state.agents, actions, (constants.PACMAN, *GHOST_NAMES), strict=True):
        updateAccess(nodes, obs.connections, old.agentId, name)
        actor = Actor(old.agentId, name, nodes[old.node], nodes[old.target], old.position,
                      old.direction, old.pendingReverse)
        warped = MOVEMENT.move(actor, action, distance)
        movements.append((old.position, actor.position, warped))
    p0, p1, pWarp = movements[0]
    for i, (g0, g1, gWarp) in enumerate(movements[1:]):
        if CollisionManager.isContact(p1 if pWarp or gWarp else p0, p1, g1 if pWarp or gWarp else g0, g1):
            return i
    raise ValueError('Could not reproduce the recorded contact')


def play(case, pacman, render=None, team=None):
    config = EnvironmentConfig(mazeIndex=case['mazeIndex'])
    env = PacmanEnvironment(config)
    pacman.reset()
    team = FourRoleGhostTeam() if team is None else team
    team.reset()
    trace, captures = [], []
    choices = [None] * 4
    switches = 0
    try:
        observations, _ = env.reset(case['environmentSeed'])
        if [int(x/16) for x,_ in observations['pacman'].state.exits] != case['exitColumns']:
            raise ValueError('Mismatched development layout')
        while True:
            before = observations['pacman']
            previous = team.assignment
            sameLife = before.state.lives == team.lastLives
            action = pacman.selectAction(before)
            moves = team.selectActions(observations)
            switches += int(sameLife and previous != team.assignment)
            if sorted(team.assignment) != list(range(4)):
                raise ValueError('Duplicate or missing formation role')
            for i, actor in enumerate(before.state.agents[1:]):
                if len(actor.legalActions) > 1:
                    choices[i] = (before.state.stepCount, team.emergency, ROLES[team.assignment[i]])
            observations, _, done, timeout, info = env.step(action, moves)
            trace.append((action, *moves))
            if render:
                render(env, observations['pacman'].state)
            if info.lifeLost:
                i = contactingGhost(before, (action, *moves), config.stepSeconds*config.speedPixelsPerSecond)
                choice = choices[i]
                captures.append({'contactFrame':info.stepCount, 'ghostIndex':i, 'lastChoice':choice,
                                 'capturesBefore':info.captures-1, 'contactRole':ROLES[team.assignment[i]]})
                choices = [None] * 4
            if done or timeout:
                score = (0 if info.outcome == 'lives_exhausted' else info.elapsedSeconds) - 2*info.captures
                return {**case, 'outcome':info.outcome, 'frames':info.stepCount, 'seconds':info.elapsedSeconds,
                        'captures':info.captures, 'budgetViolation':info.captures > CAPTURE_BUDGET,
                        'firstLifeSeconds':captures[0]['contactFrame']*config.stepSeconds if captures else info.elapsedSeconds,
                        'originalScore':score, 'roleChanges':switches, 'contacts':captures,
                        'traceSha256':hashlib.sha256(json.dumps(trace).encode()).hexdigest()}, trace
    finally:
        env.close()


def continueBranch(env, pacman, team, action, moves, deadline):
    branch, pac, ghosts = deepcopy(env), deepcopy(pacman), deepcopy(team)
    try:
        while True:
            observations, _, done, timeout, info = branch.step(action, moves)
            if info.lifeLost or done or timeout or info.stepCount >= deadline:
                return {'event':'capture' if info.lifeLost else (info.outcome or 'still_alive'), 'frame':info.stepCount}
            action = pac.selectAction(observations['pacman'])
            moves = ghosts.selectActions(observations)
    finally:
        branch.close()


def auditContacts(row, trace, pacman):
    contacts = deepcopy(row['contacts'])
    schedule = {}
    for contact in contacts:
        choice = contact['lastChoice']
        contact['alternatives'] = []
        if choice is not None and contact['contactFrame']-choice[0] <= 60:
            schedule.setdefault(choice[0], []).append(contact)
    if not schedule:
        return contacts
    env = PacmanEnvironment(EnvironmentConfig(mazeIndex=row['mazeIndex']))
    team = FourRoleGhostTeam()
    pacman.reset()
    try:
        observations, _ = env.reset(row['environmentSeed'])
        for step in range(max(schedule)+1):
            action = pacman.selectAction(observations['pacman'])
            moves = team.selectActions(observations)
            if (action,*moves) != trace[step]:
                raise ValueError('Capture prefix did not reproduce')
            for contact in schedule.get(step, []):
                i = contact['ghostIndex']
                deadline = contact['contactFrame'] + 60
                base = continueBranch(env,pacman,team,action,moves,deadline)
                if base != {'event':'capture','frame':contact['contactFrame']}:
                    raise ValueError('Original capture did not reproduce in branch')
                for alternate in observations['pacman'].state.agents[i+1].legalActions:
                    if alternate != moves[i]:
                        changed = list(moves)
                        changed[i] = alternate
                        contact['alternatives'].append({'action':alternate.name,
                            **continueBranch(env,pacman,team,action,changed,deadline)})
            observations, *_ = env.step(action,moves)
    finally:
        env.close()
    return contacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--output',type=Path)
    mode.add_argument('--watch-case',type=int,choices=range(28))
    parser.add_argument('--tactical-checkpoint',type=Path,help='Tactical policy JSON to watch instead of the script')
    args = parser.parse_args()
    if args.tactical_checkpoint and args.watch_case is None:
        parser.error('--tactical-checkpoint requires --watch-case')
    pair = ROOT/'Pivot/Runs/G1PositionPair18002'
    plan = read(pair/'Plan.json')
    cases = plan['developmentCases']
    p0 = ROOT/plan['p0Checkpoint']
    checkHash(p0,plan['p0Sha256'])
    torch.set_num_threads(1)
    pacman,_ = PacmanTimePolicy.loadCheckpoint(p0)
    if args.watch_case is not None:
        import pygame
        from Source.Presentation.GameRenderer import GameRenderer
        case = next(c for c in cases if c['episodeId']==args.watch_case)
        renderer = None
        clock = pygame.time.Clock()
        def render(env,state):
            nonlocal renderer
            if renderer is None:
                renderer = GameRenderer(case['mazeIndex'],env.getMazeData())
            if any(event.type == pygame.QUIT for event in pygame.event.get()):
                raise KeyboardInterrupt
            renderer.render(state)
            clock.tick(30)
        try:
            team = None
            if args.tactical_checkpoint:
                from Pivot.TacticalGhostTeam import TacticalGhostTeam
                team = TacticalGhostTeam.fromCheckpoint(read(args.tactical_checkpoint))
            play(case,pacman,render,team)
        finally:
            if renderer:
                renderer.close()
        return
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    sources = [Path(__file__), ROOT/'Pivot/FourRoleGhostTeam.py', ROOT/'Pivot/AuditG1JunctionTurns.py']
    writeJson(out/'Plan.json',{'cases':cases,'p0Sha256':plan['p0Sha256'],'captureBudget':CAPTURE_BUDGET,
        'sources':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}})
    rows, audits = [], {}
    started = time.monotonic()
    for case in cases:
        row,trace = play(case,pacman)
        key = f"{row['mazeIndex']}-{row['exitColumns']}-{row['traceSha256']}"
        row['auditKey'] = key
        if key not in audits:
            audits[key] = auditContacts(row,trace,pacman)
            writeJson(out/'CaptureAlternatives.json',audits)
        rows.append(row)
        writeJson(out/'Cases.json',rows)
    checkHash(p0,plan['p0Sha256'])
    writeJson(out/'Completion.json',{'cases':len(rows),'distinctTraces':len(audits),'wallSeconds':time.monotonic()-started})


if __name__ == '__main__':
    main()
