# COMP-4900-FInalProject

The playable Pac-Man baseline is in `Game/`.

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install pygame==2.6.1 numpy==2.4.6
Set-Location Game
..\.venv\Scripts\python.exe run.py
```

Press Space to start or pause. Use the arrow keys to move.

The game must run with `Game/` as the working directory because it loads assets using relative paths.
