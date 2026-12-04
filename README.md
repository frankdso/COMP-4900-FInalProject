# Pac-Man, four ghosts, and two exits

Khush and I started with a simple idea for COMP 4900. Give Pac-Man two exits and see if four ghosts can work together to keep him in the maze longer. At first, I wanted the ghosts to delay him while keeping him alive. I pictured one ghost covering an exit and another chasing, and wondered if sending little messages like “I’ve got this exit” would help.

## How the question changed

The ghosts could already see the whole game state, so the feedback about what messages actually added made sense to me. Watching the games raised another question. If Pac-Man got to practise against a learned ghost team, would he get better at escaping unfamiliar ghosts than if he spent the same time practising against a team that follows rules we wrote?

I also thought about having Pac-Man and the ghosts take turns learning from each other. We kept it to one round of adaptation so we could focus on what difference the training opponent made.

We kept **P0**, our original trained Pac-Man, as the starting point. **P1** started with P0’s weights and practised against our learned ghost team, **G1**. **P1-Control** started with the same weights and got the same training budget against coordinated ghosts that followed fixed rules.

## Why I went back to G1

In early games, I’d watch a ghost turn away from Pac-Man or leave an obvious opening. Pac-Man sometimes ran straight into a ghost. I wanted G1 to give him a harder game, so we tried more training, different rewards and better ways to cover corridors. We also ran a separate capture-focused experiment so the ghosts could use Pac-Man’s spare lives to their advantage.

The G1 we ended up using started with a reinforcement learning policy and then learned from examples of a scripted pursuit team. The trained network played on its own after that. It stopped P0 from escaping in 19 of 28 fresh games with the settings we used for P1. In the first matched training block, P1 lagged behind the control. After both got another equally sized block of practice, P1 escaped G1 in 19 of 28 games, compared with 13 for the control and 7 for P0.

## Why we built another ghost team

Beating G1 told me that P1 had learned something about the opponent it practised against. I still wanted to see what happened against a ghost team none of the three Pac-Men had faced. We called that team **G**. It started with randomly chosen teamwork settings and improved them by playing against separate practice Pac-Men we wrote for this purpose. We used another set of practice styles to check its strength. I set the bar at 24 wins out of 28, kept all three project Pac-Men out of those games, and approved the frozen teams before the final matchups.

Here’s how often each Pac-Man escaped in the same set of 28 games per team.

| Unseen ghost team | P0 | P1 | P1-Control |
| --- | ---: | ---: | ---: |
| G31003 | 16 | 20 | 0 |
| G31004 | 8 | 0 | 0 |
| G31002 | 4 | 12 | 4 |

G31002 was the first team to clear the bar. That matchup gave me the clearest example of what I was looking for. P1 escaped 12 times, compared with 4 for each of the other two. P1 beat the control on two teams and tied it on the third. Across our two main test teams, G31003 and G31004, P0 had more escapes than P1 overall. Each set of 28 games repeated seven layouts. I came away thinking the training opponent mattered, and how much it helped depended on which ghosts Pac-Man faced.

I used Codex to help implement the ideas, run experiments and draft this write-up. The calls to strengthen G1, build a separate G and set a bar before testing came from the questions I kept asking as we watched the games.

[G1 training](Pivot/TrainG1Pursuit.py) · [Matched Pac-Man training plan](Docs/Experiments/P1CaptureQualifiedCandidate.json) · [Independent ghost team code](Pivot/ValidationG/)

## Where to look for the evidence

The [G1 report](Pivot/Reports/G1PursuitLearning/Report.md) follows the ghost experiments into the checkpoint we froze. The [matched training report](Pivot/Reports/P1ControlExtraPractice23002/Report.md) covers the second practice block. The [G validation report](Pivot/ValidationG/ValidationReport.md) explains the rules for choosing the challengers and the results. The [saved games and totals](Pivot/Runs/ValidationG/ApprovedPanel/) are there if you want to check a specific matchup.

With the dependencies in [requirements.txt](requirements.txt) installed, this command replays the approved comparison using the frozen checkpoints.

```sh
python -m Pivot.ValidationG.EvaluatePanel --run Pivot/Runs/ValidationG/Stronger --original Pivot/Runs/ValidationG/First --approval Pivot/Runs/ValidationG/ApprovedPanel.json --output Pivot/Runs/ValidationG/Replay
```
