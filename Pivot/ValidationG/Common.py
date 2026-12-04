"""Independent case manifests and episode execution for validation G."""

from collections import Counter
import hashlib
import json
from pathlib import Path

from Source.Environment.EnvironmentConfig import EnvironmentConfig
from Source.Environment.PacmanEnvironment import PacmanEnvironment
from Source.Evaluation.BaselineEvaluation import buildEpisodeSuite


ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, data):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data, indent=2)+'\n', encoding='utf-8')
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cases(seed, repeats, styles=()):
    selected = []
    layouts = Counter()
    for row in buildEpisodeSuite(56, seed):
        key = row['mazeIndex'], tuple(row['exitColumns'])
        if layouts[key] >= repeats:
            continue
        layouts[key] += 1
        row = {**row, 'episodeId': len(selected)}
        if styles:
            row['pacmanStyle'] = styles[len(selected) % len(styles)]
        selected.append(row)
    if len(selected) != 7*repeats or set(layouts.values()) != {repeats}:
        raise ValueError('Expected seven balanced maze and exit configurations')
    return selected


def play(case, pacman, ghosts, check=None):
    env = PacmanEnvironment(EnvironmentConfig(mazeIndex=case['mazeIndex']))
    try:
        obs, _ = env.reset(case['environmentSeed'])
        if [int(x/16) for x, _ in obs['pacman'].state.exits] != case['exitColumns']:
            raise ValueError('Case exit placement differs from manifest')
        if hasattr(pacman, 'reset'):
            pacman.reset()
        ghosts.reset()
        while True:
            if check:
                check()
            action = pacman.selectAction(obs['pacman'])
            obs, _, done, timeout, info = env.step(action, ghosts.selectActions(obs))
            if done or timeout:
                objective = -info.elapsedSeconds if info.outcome == 'escaped' else -240.
                return {**case, 'outcome': info.outcome, 'captures': info.captures, 'frames': info.stepCount,
                        'seconds': info.elapsedSeconds, 'pacmanObjective': objective}
    finally:
        env.close()


def summarize(rows):
    outcomes = Counter(r['outcome'] for r in rows)
    times = [r['seconds'] for r in rows if r['outcome'] == 'escaped']
    return {'games': len(rows), 'wins': outcomes['lives_exhausted'], 'escapes': outcomes['escaped'],
            'timeouts': outcomes['timeout'], 'captures': sum(r['captures'] for r in rows),
            'meanSuccessfulSeconds': sum(times)/len(times) if times else None,
            'meanPacmanObjective': sum(r['pacmanObjective'] for r in rows)/len(rows)}
