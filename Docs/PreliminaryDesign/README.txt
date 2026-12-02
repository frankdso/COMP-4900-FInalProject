PRELIMINARY DESIGN REPORT — EDITING AND PDF PREVIEW

Open THIS FOLDER in VS Code, not just the .tex file, so its workspace settings apply.
Main source: PreliminaryProjectDesign.tex
Compiled PDF: PreliminaryProjectDesign.pdf
Submit only the compiled PDF after reviewing and finalizing the design.

1. Extension: LaTeX Workshop by James Yu, ID James-Yu.latex-workshop.
2. Open PreliminaryProjectDesign.tex.
3. Ctrl+Alt+B builds; Ctrl+Alt+V opens the PDF beside the source.
4. Saving the source automatically builds and refreshes the PDF.
5. If a shortcut conflicts, Ctrl+Shift+P -> LaTeX Workshop: Build LaTeX project,
   or LaTeX Workshop: View LaTeX PDF file.
6. The internal PDF viewer is configured to open in the right editor group.

The supplied build recipe uses Python + portable Tectonic. It does not require
latexmk, Perl, a system-wide TeX distribution, or changing the game dependencies.
The local Windows compiler is .tools/tectonic.exe (official Tectonic 0.17.0).
First builds download required TeX packages and may require Internet access.
LaTeX Workshop is an editor extension; a compiler is still needed.

Terminal build from this folder:
python BuildReport.py
If Python is not found, select an installed Python interpreter or run with its
full path. On macOS/Linux, use python3 BuildReport.py and change the workspace
tool command from python to python3 if that is the available command.
For macOS/Linux install Tectonic on PATH or use the platform's .tools/tectonic;
do not reuse the Windows executable on another OS.
Official installation: https://tectonic-typesetting.github.io/en-US/install.html

You can instead use a normal LaTeX distribution: the source uses conventional
packages and an embedded bibliography. Run pdflatex twice. If using the default
latexmk recipe, ensure latexmk and its Perl runtime exist; our supplied recipe
avoids that requirement.

Editing guide:
- Title-page artwork is vector TikZ; no external images are needed.
- Dates, authors, title and team division are in the .tex source.
- Confirm the proposed workload split and exact training/evaluation scope.
- The time-minimizing Pac-Man objective permitting spare-life sacrifices was
  confirmed by the student on October 15, 2026; old life-priority results remain
  separate exploratory evidence.
- The core ghost comparison is no-message shared PPO vs intent communication.
- This is a preliminary design draft, not an instructor-approved project plan.
- Obtain the course's Complete mark before new solution work. Final deadline:
  October 20 at 11:59 PM; preliminary report due Sunday, October 18.

Rubric coverage:
Title: cover.
Environment-agent interaction: section 2.
Agent goals and rewards: section 3.
Real/virtual-life motivation: section 1.
Environment+goal+algorithm baseline: section 4.
Solution and backup: section 5.
Testing/comparison/ablations: section 6.
Team and Gantt-style schedule: section 7.
Approval gate and deliverables: section 8.

LaTeX Workshop references:
https://github.com/James-Yu/LaTeX-Workshop/wiki/Install
https://github.com/James-Yu/LaTeX-Workshop/wiki/View
