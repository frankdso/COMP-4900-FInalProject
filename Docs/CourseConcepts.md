> **Historical scope notice (2026-11-14):** Historical course-to-implementation mapping. Current Version2 uses inherited silent shared PPO and a controlled opponent-training comparison; see [Version2Research.md](Version2Research.md). Do not interpret old extension proposals as the current task queue.

﻿# Course concepts and the Pac-Man project

Based on the supplied lecture PDFs for Albrecht, Christianos and Schafer, Multi-Agent Reinforcement Learning: Foundations and Modern Approaches (MIT Press,2024). Page references below are physical PDF pages, starting at1, because incremental slide builds repeat printed slide numbers. Source PDFs remain outside the repository; extracted reading files are local ignored artifacts, not redistributed course material.

## Historical linear baseline

| Course material | Project connection | Status |
|---|---|---|
| Ch1-2: environment, state, action, reward, policy, return | Environment.step advances one joint action; policies map observations to actions; training optimizes terminal return | Implemented |
| Ch3 PDF pp14-15,23-29: game classes and stochastic games | The four ghosts form a common-reward team against a fixed Pac-Man policy | Implemented |
| Ch4 PDF pp13-21: best responses and Nash equilibrium | We seek improved responses to a fixed opponent; experiments do not establish an optimal best response or Nash equilibrium | Interpretation only |
| Ch5 PDF pp26-32: non-stationarity | Frozen Pac-Man avoids a moving opponent; the shared ghost policy still changes during learning | Controlled, not eliminated |
| Ch5 PDF pp37-42: multi-agent credit assignment | All four ghosts receive terminal team credit; the update does not identify individual causal contributions | Shared-return baseline; challenge unresolved |
| Ch8 PDF pp47-50: REINFORCE | Complete episodes produce Monte Carlo policy-gradient updates | Implemented with linear softmax |
| Ch8 PDF pp51-60: variance-reduction baselines | A running past-episode return baseline per maze is subtracted before updating | Implemented; not a trained state-value network |
| Ch9 Part2 PDF pp43-44: parameter sharing | All ghosts share one weight vector, updated from all four ghosts' sampled decisions | Implemented; identity features permit some differences |

The full five-character game's rewards are not zero-sum: Pac-Man prioritizes escaping with lives, while the ghosts receive delay credit. They are not exact negative rewards. With Pac-Man fixed, the ghost learning problem is a cooperative common-reward problem induced by that opponent.

## What one update means

An episode produces a return R and sampled actions from all four agents. Let b be the prior running return baseline for that maze. Training uses the following direction before batch averaging and gradient clipping:

```text
update direction = (R - b) * sum over decisions and ghosts of gradient(log probability(chosen action))
```

A better-than-expected episode pushes probabilities toward sampled decisions; a worse-than-expected episode pushes away. This is statistical credit, not a causal explanation of a particular turn. The joint policy factorizes into individual action distributions conditioned on full observed state. Shared weights do not force identical actions: each ghost has a different position and identity.

There are two meanings of baseline: the comparison policies used to measure performance, and the running reward estimate b used to reduce learning noise. They serve different purposes.

## Course-aligned upgrades

1. Ch7 neural networks and backpropagation: replace the linear action score with a small nonlinear actor if limited feature interactions are a demonstrated bottleneck. This would make the policy deep RL; feature engineering alone does not.
2. Ch8 PDF pp64-66 actor-critic and Ch9 Part1 PDF pp33-34 centralized advantage actor-critic: learn a value estimator from global state to guide the actors. This is a natural next algorithm experiment, compared with REINFORCE under a fixed budget. A critic does not automatically solve per-ghost credit assignment.
3. Ch9 Part1 PDF pp39-42 counterfactual multi-agent policy gradients: estimate how a ghost's chosen action compares with its alternatives while holding teammates' actions fixed. This directly targets credit assignment but adds substantial implementation and estimation complexity. Not implemented.
4. Ch9 Part1 PDF pp68-72 VDN/QMIX: alternative value-based team learning methods. They impose decomposition assumptions and are alternatives to investigate, not features to pile onto REINFORCE. Not implemented.
5. Ch9 Part2 policy self-play and population-based training: later investigate adaptation and robustness to multiple Pac-Man opponents. Zero-sum self-play guarantees cannot be assumed for our current rewards. Not implemented.

The historical linear baseline uses global state during training AND evaluation and has no centralized critic or restricted local observation interface. Describe that baseline as full-information, parameter-sharing policy-gradient MARL.

## Current neural communication milestone

The route-feature comparison produced mixed results across training seeds. A subsequent capture-cost comparison reduced captures and final-life losses, so the new neural experiment uses a two-second capture cost. Historical checkpoints remain preserved.

The [communication milestone](CommunicationMilestone.md) now implements Ch7 neural networks/backpropagation, Ch8 Double DQN for the demonstration-assisted Pac-Man, and shared neural movement/message actors with a centralized team-value critic and PPO for the ghosts. The Pac-Man deployment also contains fixed route planning and corridor avoidance; it is explicitly a hybrid opponent. It passed the operational acceptance gates on a fresh 300-round suite.

Ghost PPO uses a joint movement/message likelihood ratio, episodic GAE and the common team return. The critic estimates expected future team reward; it does not identify each ghost's causal contribution. Actors still receive global state at execution, so this is not a restricted-local-observation CTDE experiment or an exact MAPPO reproduction. Explicit semantic messages are supplied, and a planner supplies demonstrations; learned symbol choices must be distinguished from emergent language and programmed starting tactics. Full communication/control results are pending.

Muted/shuffled messages test reliance on that input, and a separately trained silent team provides an additional comparison. Assess delay together with captures/failures and inspect capture-free trajectories. More training, a neural network, or visible messages alone cannot establish successful coordination.
