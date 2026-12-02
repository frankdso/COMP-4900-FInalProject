"""Check current research guidance and evidence references without training."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import unittest


QUESTION = ('Does training Pac-Man against a learned cooperative ghost team improve its escape '
            'performance compared with equal-budget training against a fixed, rule-based ghost team?')
GUIDES = ('AGENTS.md', 'README.md', 'pickuphere.MD', 'Docs/Version2Research.md')


def checkCurrentGuidance(root: Path) -> list[str]:
    issues = []
    for name in GUIDES:
        path = root / name
        text = path.read_text(encoding='utf-8')
        if QUESTION not in ' '.join(text.split()):
            issues.append(f'Current research question missing: {name}')
        for link in re.findall(r'\[[^\]]*\]\(([^)]+)\)', text):
            if '://' in link or link.startswith('#'):
                continue
            target = path.parent / link.split('#')[0]
            if not target.exists():
                issues.append(f'Broken local link: {name}: {link}')
            elif '#' in link and target.suffix == '.md':
                anchor = link.split('#', 1)[1]
                headings = re.findall(r'^#+\s+(.+)$', target.read_text(encoding='utf-8'), re.MULTILINE)
                anchors = {re.sub(r'[^a-z0-9 -]', '', heading.lower()).replace(' ', '-') for heading in headings}
                if anchor not in anchors:
                    issues.append(f'Broken heading anchor: {name}: {link}')
    p0 = json.loads((root / 'Docs/P0Version2.json').read_text(encoding='utf-8'))
    selected = p0['candidateInventory'][str(p0['selectedSeed'])]
    if hashlib.sha256((root / selected['checkpoint']).read_bytes()).hexdigest() != selected['sha256']:
        issues.append('P0 bytes differ from recorded identity')
    for name in ('Source/Training/CommunicationPPOTrainer.py', 'Source/Training/PacmanTimeTrainer.py',
                 'Source/Policies/PacmanTimePolicy.py', 'Source/Evaluation/PacmanTimeEvaluation.py',
                 'Tools/SmokeGhostV2.py', 'Tests/TestVersion2Integration.py',
                 'Docs/Experiments/G1TeacherFreePilot.json'):
        if not (root / name).is_file():
            issues.append(f'Claimed component missing: {name}')
    verification = json.loads((root / 'Docs/Version2Verification.json').read_text(encoding='utf-8'))
    count = unittest.TestLoader().discover(str(root / 'Tests'), pattern='Test*.py').countTestCases()
    if count != verification.get('currentSuite', verification['fullSuite'])['tests']:
        issues.append(f'Recorded suite count stale: recorded {verification["fullSuite"]["tests"]}, discovered {count}')
    proposal = json.loads((root / 'Docs/Experiments/G1TeacherFreePilot.json').read_text(encoding='utf-8'))
    if proposal['config']['communication'] or proposal['config']['demonstrationEpisodes'] or proposal['config']['demonstrationUpdates']:
        issues.append('Core pilot unexpectedly enables messages or demonstrations')
    if proposal['status'] not in ('proposed_not_launched_requires_human_approval_and_bounded_runner',
                                  'authorized_bounded_runner_validation_in_progress',
                                  'pilot_completed_pending_human_review', 'pilot_interrupted_pending_human_review', 'pilot_running'):
        issues.append('Update this consistency check when pilot implementation/run status changes')
    return issues


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-help', action='store_true', help='Also execute documented CLI help, without training')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    issues = checkCurrentGuidance(root)
    if args.check_help:
        for module in ('Tools.SmokeGhostV2', 'Tools.RunEnvironmentSpike', 'Tools.RunRewardSpike'):
            result = subprocess.run([sys.executable, '-m', module, '--help'], cwd=root,
                                    capture_output=True, text=True)
            if result.returncode:
                issues.append(f'CLI help failed: {module}: {result.stderr}')
    if issues:
        raise SystemExit('\n'.join(issues))
    print('Current V2 question, local links, P0 hash, implementation paths, test count and proposed scope checked.')
    print('This does not establish empirical correctness, professor approval, or successful learning.')


if __name__ == '__main__':
    main()
