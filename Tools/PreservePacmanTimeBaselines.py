"""Snapshot original baselines before a new local time-objective experiment."""
import hashlib
import json
from pathlib import Path
import zipfile


def main() -> None:
    output = Path('Artifacts/PacmanTimeBaseline')
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / 'PreservedHashes.json'
    if manifest.exists():
        hashes = json.loads(manifest.read_text())
        for name, digest in hashes.items():
            if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f'Preserved file changed: {name}')
    else:
        paths = [path for folder in ('Game', 'Source', 'Artifacts/PlanningPacman',
                                    'Artifacts/PacmanDQNJunction', 'Artifacts/CommunicatingGhosts')
                 for path in Path(folder).rglob('*') if path.suffix in ('.py', '.txt', '.pt')
                 and not path.stem.startswith('PacmanTime')]
        hashes = {path.as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        if not any(name.endswith('FinalPacman.pt') for name in hashes):
            raise FileNotFoundError('Historical Pac-Man checkpoints required')
        manifest.write_text(json.dumps(hashes, indent=2))
    archivePath = output / 'BaselineSource.zip'
    if not archivePath.exists():
        with zipfile.ZipFile(archivePath, 'w', zipfile.ZIP_DEFLATED) as archive:
            for name in hashes:
                if Path(name).suffix != '.pt':
                    archive.write(name, name)
            archive.write(manifest, 'PreservedHashes.json')
            archive.write('requirements.txt')
    print(f'Verified {len(hashes)} preserved files; {archivePath}')


if __name__ == '__main__':
    main()
