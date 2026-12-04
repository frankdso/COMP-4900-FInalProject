
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
from pathlib import Path
import platform
import random
from statistics import mean
import subprocess
import sys
import time
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from Pivot.AuditG1JunctionTurns import balancedCases
from Pivot.FourRoleGhostTeam import CAPTURE_BUDGET, FourRoleGhostTeam
from Pivot.RescoreG1Streaks import checkHash, read
from Pivot.RunG1Pilot import ROOT, writeJson
from Pivot.TacticalGhostTeam import TacticalGhostTeam
from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanEnvironment import PacmanEnvironment
from Source.Policies.PacmanTimePolicy import PacmanTimePolicy


SEEDS = (48101, 48102)
TRAIN_FRAMES = 60000
TRAIN_SECONDS = 180
PASSES = 8


def trainingSchedule(seed, development):
    rng = random.Random(seed)
    reserved = {case['environmentSeed'] for case in development}
    schedule = []
    for index in range(PASSES):
        slots = balancedCases(513000000 + 10000*(seed-SEEDS[0]) + 100*index, reserved)
        layouts = {}
        for case in slots:
            layouts.setdefault((case['mazeIndex'],tuple(case['exitColumns'])),case)
        block = list(layouts.values())
        rng.shuffle(block)
        schedule.extend(block)
        reserved.update(case['environmentSeed'] for case in block)
    return schedule


def episode(case, pacman, team, *, training=False, check=None, render=None, maxEpisodeSteps=3600,
            ghostReleaseSeconds=(0, 1)):
    inkyRelease, clydeRelease = ghostReleaseSeconds
    config = EnvironmentConfig(mazeIndex=case['mazeIndex'], maxEpisodeSteps=maxEpisodeSteps,
                               inkyReleaseSeconds=inkyRelease, clydeReleaseSeconds=clydeRelease)
    env = PacmanEnvironment(config)
    pacman.reset()
    team.reset()
    firstContact = None
    score = 0.0
    try:
        observations, _ = env.reset(case['environmentSeed'])
        if [int(x/16) for x,_ in observations['pacman'].state.exits] != case['exitColumns']:
            raise ValueError('Wrong exit configuration')
        while True:
            if check:
                check()
            pacAction = pacman.selectAction(observations['pacman'])
            moves = team.selectActions(observations)
            observations, _, ended, timeout, info = env.step(pacAction,moves)
            violation = info.captures > CAPTURE_BUDGET
            if firstContact is None and info.lifeLost:
                firstContact = info.elapsedSeconds
            reward = (-60.0-score) if violation else config.stepSeconds - 2.0*info.lifeLost
            score += reward
            if training:
                team.observeReward(reward,ended or timeout or violation)
            if render:
                render(env,observations['pacman'].state)
            if ended or timeout or (training and violation):
                expected = -60.0 if violation else info.elapsedSeconds-2.0*info.captures
                if not math.isclose(expected,score,abs_tol=1e-7):
                    raise ArithmeticError('Incremental tactical return mismatch')
                return {**case,'outcome':info.outcome or 'budget_stop','frames':info.stepCount,
                        'seconds':info.elapsedSeconds,'captures':info.captures,'violation':violation,
                        'score':score,'historicalScore':(0 if info.outcome=='lives_exhausted' else info.elapsedSeconds)-2*info.captures,
                        'firstLifeSeconds':firstContact if firstContact is not None else info.elapsedSeconds,
                        'decisions':getattr(team,'decisions',0),'ghostChoices':getattr(team,'ghostChoices',0),
                        'yieldChoices':getattr(team,'yields',0)}
    finally:
        env.close()


def train(path, plan, seed, pacman):
    team = TacticalGhostTeam(seed, learning=True)
    schedule = plan['schedules'][str(seed)]
    started = time.monotonic()
    history = []
    frames = 0
    path.mkdir()
    writeJson(path/'Pass0.json',team.export())
    selectedPass = 0
    reason = 'episode_limit'
    def check():
        nonlocal frames
        if time.monotonic()-started >= TRAIN_SECONDS-3:
            raise TimeoutError('wall_limit')
        if frames >= TRAIN_FRAMES:
            raise TimeoutError('frame_limit')
        frames += 1
    try:
        for i,case in enumerate(schedule):
            team.epsilon = 0.35 - 0.25*i/(len(schedule)-1)
            row = episode(case,pacman,team,training=True,check=check)
            history.append({**row,'epsilon':team.epsilon,'updates':team.updates})
            writeJson(path/'History.json',history)
            if (i+1)%7 == 0:
                selectedPass = (i+1)//7
                writeJson(path/f'Pass{selectedPass}.json',team.export())
    except TimeoutError as exc:
        reason = str(exc)
    selected = path/f'Pass{selectedPass}.json'
    writeJson(path/'Training.json',{'stop':reason,'episodes':len(history),'frames':frames,
        'pass':selectedPass,'seconds':time.monotonic()-started,'checkpoint':selected.name,
        'checkpointSha256':hashlib.sha256(selected.read_bytes()).hexdigest(),'completedUpdates':team.updates})


def evaluate(path, plan, label, pacman):
    path.mkdir()
    if label in ('Script','Initial'):
        team = FourRoleGhostTeam() if label=='Script' else TacticalGhostTeam(0)
    else:
        run = path.parent/label
        end = read(run/'Training.json')
        checkpoint = run/end['checkpoint']
        checkHash(checkpoint,end['checkpointSha256'])
        team = TacticalGhostTeam.fromCheckpoint(read(checkpoint))
    rows = []
    started = time.monotonic()
    for case in plan['development']:
        rows.append(episode(case,pacman,team))
        writeJson(path/'Cases.json',rows)
    if label=='Script':
        previous = read(ROOT/'Pivot/Runs/FourRoleBudget2/Cases.json')
        for a,b in zip(rows,previous,strict=True):
            if any(a[k]!=b[k] for k in ('environmentSeed','ghostSeed','frames','captures','outcome')):
                raise ValueError('Script differs from the previous benchmark')
    n = len(rows)
    escapes = [r for r in rows if r['outcome']=='escaped']
    summary = {'games':n,'escapes':len(escapes),'violations':sum(r['violation'] for r in rows),
        'aliveTimeouts':sum(r['outcome']=='timeout' for r in rows),
        'compliantTimeouts':sum(r['outcome']=='timeout' and not r['violation'] for r in rows),
        'eliminations':sum(r['outcome']=='lives_exhausted' for r in rows),
        'meanCaptures':mean(r['captures'] for r in rows),'firstLifeSeconds':mean(r['firstLifeSeconds'] for r in rows),
        'meanSuccessfulSeconds':mean(r['seconds'] for r in escapes) if escapes else None,
        'meanScore':mean(r['score'] for r in rows),'meanHistoricalScore':mean(r['historicalScore'] for r in rows),
        'evaluationSeconds':time.monotonic()-started}
    writeJson(path/'Summary.json',summary)


def prepare(output):
    original = read(ROOT/'Pivot/Runs/G1PositionPair18002/Plan.json')
    output.mkdir(parents=True,exist_ok=False)
    source = output/'Source.zip'
    with ZipFile(source,'w',ZIP_DEFLATED) as archive:
        for folder in ('Source','Game','Pivot'):
            for path in sorted((ROOT/folder).rglob('*.py')):
                if 'Runs' not in path.relative_to(ROOT).parts:
                    archive.write(path,path.relative_to(ROOT))
        for path in (ROOT/'Game').glob('maze*.txt'):
            archive.write(path,path.relative_to(ROOT))
    revision = subprocess.check_output(['git','-c',f'safe.directory={ROOT.as_posix()}','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    writeJson(output/'Plan.json',{'p0Checkpoint':original['p0Checkpoint'],'p0Sha256':original['p0Sha256'],
        'development':original['developmentCases'],'schedules':{str(s):trainingSchedule(s,original['developmentCases']) for s in SEEDS},
        'git':revision,'sourceSha256':hashlib.sha256(source.read_bytes()).hexdigest(),'python':platform.python_version(),
        'torch':str(torch.__version__),'owner':'Francis D Souza','dateUtc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        'budget':{'trainSecondsPerSeed':TRAIN_SECONDS,'framesPerSeed':TRAIN_FRAMES,'passes':PASSES}})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--worker',choices=('train','eval'))
    parser.add_argument('--label',choices=['Script','Initial',*map(str,SEEDS)])
    args = parser.parse_args()
    out = args.output.resolve()
    if args.worker:
        plan = read(out/'Plan.json')
        p0 = ROOT/plan['p0Checkpoint']
        checkHash(p0,plan['p0Sha256'])
        torch.set_num_threads(1)
        pacman,_ = PacmanTimePolicy.loadCheckpoint(p0)
        pacman.network.requires_grad_(False)
        if args.worker=='train':
            train(out/args.label,plan,int(args.label),pacman)
        else:
            evaluate(out/f'Eval{args.label}',plan,args.label,pacman)
        checkHash(p0,plan['p0Sha256'])
        return
    prepare(out)
    def launch(mode,label):
        subprocess.run([sys.executable,'-m','Pivot.TrainTacticalGhosts','--output',str(out),
                        '--worker',mode,'--label',str(label)],cwd=ROOT,check=True,
                       timeout=TRAIN_SECONDS+10 if mode=='train' else 180)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda s:launch('train',s),SEEDS))
        list(pool.map(lambda s:launch('eval',s),['Script','Initial',*SEEDS]))


if __name__=='__main__':
    main()
