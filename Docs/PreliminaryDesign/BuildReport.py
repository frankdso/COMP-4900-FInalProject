"""Compile the report using an installed or folder-local Tectonic executable."""
from pathlib import Path
import os
import shutil
import subprocess
import sys


def main() -> None:
    source = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).with_name('PreliminaryProjectDesign.tex')
    localCompiler = source.parent / '.tools' / ('tectonic.exe' if os.name == 'nt' else 'tectonic')
    compiler = str(localCompiler) if localCompiler.exists() else shutil.which('tectonic')
    if compiler is None:
        raise SystemExit('Install Tectonic or place it in this report folder under .tools/. See README.txt.')
    subprocess.run([compiler, '--synctex', '--keep-logs', str(source)], cwd=source.parent, check=True)


if __name__ == '__main__':
    main()
