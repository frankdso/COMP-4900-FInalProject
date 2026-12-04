# P1 versus P1-Control with capture-qualified G1

Both Pac-Man arms start from the selected P0 weights with empty replay buffers and fresh optimizer state. They use seed 23001, the same exploration and update schedules, and 100,000 training frames each. P1 faces the frozen capture-qualified G1. P1-Control faces the existing coordinated rule-based team. The learned G1 uses the standard ghost release timing, the setting in which it won 19 of 28 qualification games against P0.

The evaluation compares P0, P1, and P1-Control against both opponents on the same 28 standard-release cases. Environment and ghost seeds are disjoint from the G1 training, development, and qualification manifests. The suite uses familiar maze and exit layouts and supports a development comparison. Its performance score is negative escape time for successful episodes and minus twice the 120-second horizon for failed episodes. Report escape counts, time on common successful cases, and the failure-inclusive scores. Compare each adapted model with P0 and compare the two adapted models under each evaluation opponent.

The paired profile pins both checkpoint hashes and allows up to 30 minutes for training. A separate evaluation pass can save each case as it finishes. The capture-qualified G1 comes from a teacher-free PPO parent followed by pursuit imitation, as disclosed by the profile. P1 and P1-Control learn through environment interaction.

```powershell
python -m Pivot.RunP1Pair --config Docs/Experiments/P1CaptureQualifiedCandidate.json --output Pivot/Runs/P1CaptureQualified23001 --run-approved --train-only
python -m Pivot.EvaluateP1Pair --run Pivot/Runs/P1CaptureQualified23001 --output Pivot/Runs/P1CaptureQualified23001Evaluation --wall-seconds 900 --run-approved
```
