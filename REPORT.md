# Pixel Drift RL

## 1. Problem and motivation

An autonomous racing car must finish a procedurally generated circuit quickly while avoiding barrier collisions and off-road driving. Inertia, steering limits and different road surfaces make immediate acceleration potentially harmful later. Reinforcement learning (RL) is suitable because a controller can learn from the consequences of its own actions without labelled optimal trajectories. The main question is how tabular and neural RL compare with manually programmed driving policies under an equal episode budget, on unseen circuit seeds.

## 2. Environment and MDP formulation

The Python/Numba simulator uses a sampled closed centerline, generated from a seeded random polygon with rounded corners, smoothed transitions and clearance checks. A continuous car state consists of along-track progress `s`, lateral offset `e`, heading relative to the road `h`, speed `v`, slip angle `b`, collision count and off-road step count. Track geometry and surface are fixed within each episode. Physics is shared by training, evaluation and the visual replay. Cars are independent ghosts; they do not collide with each other.

| Observation feature | Tabular bins | Neural representation |
|---|---:|---|
| Lateral offset | 5 | e / 24 |
| Heading error | 7 | h / 0.70 |
| Speed | 5 | v / 132 |
| Slip angle | 3 | b / 0.66 |
| Current curvature | 5 | curvature / 0.02 |
| Upcoming curvature | 5 | curvature at s + 18 + 0.43v, divided by 0.02 |
| Grip | 3 | (grip - 0.72) / 0.28 |

The tabular observation has 39,375 possible combinations and 354,375 Q-values. DQN and PPO receive the same seven features before discretization. Absolute location and the circuit seed are omitted to encourage generalization.

**Actions.** Nine discrete combinations of throttle (brake, coast, gas) and steering (left, straight, right). All controllers use identical actions. **Transitions.** Each action advances the simulator by 0.16 s. Speed changes from engine force, braking, drag and off-road resistance; yaw depends on steering, speed and local grip; slip relaxes toward zero. Velocity is projected onto the local track tangent and normal, accounting for curvature. Crossing the barrier reduces speed and resets slip. **Termination.** Reaching the finish ends the episode; the 400-step (64 s) limit truncates it. Training may start partway around the track; evaluation starts at the start line. Bootstrapping is masked at the finish, but not at time-limit truncation.

**Reward per step:**

`r = 0.14 * delta_s - 0.32 - 1.35 * offroad - 9 * collision - 0.12 * (e / 24)^2 + 30 * finish`

Progress is rewarded; time, unsafe driving and lateral deviation are penalized. Separately, evaluation uses adjusted time = elapsed seconds + 3 seconds per barrier hit. The scoring rule predates this experiment but was selected during earlier development; it is not preregistered. An unfinished lap receives the 64 s time limit plus collision penalties, and completion is reported independently.

## 3. Controllers and training

| Controller | Implementation |
|---|---|
| SARSA | On-policy TD: Q(s,a) moves toward r + gamma Q(s',a'), with a' actually selected by epsilon-greedy. |
| Q-Learning | Off-policy TD: target r + gamma max Q(s',a'). |
| DQN | One 64-unit tanh hidden layer, nine Q outputs; experience replay, separate target network, Huber-gradient update with Adam. |
| PPO | One 64-unit tanh hidden layer, nine categorical actor logits and one critic value; GAE, clipped ratio objective, entropy bonus and Adam. |

SARSA and Q-Learning start from zero Q-tables; alpha = 0.08, gamma = 0.96, epsilon = max(0.025, 0.45(1 - episode/total)^2). DQN/PPO use a discount of 0.99, rewards scaled by 0.1, 16 parallel environments, 128-sample minibatches and custom NumPy networks. DQN uses learning rate 0.001, a 30,000-transition replay buffer, warmup of 256, update interval 32 transitions and target synchronization every 160 optimizer updates; epsilon decays from 1 toward 0.06 by 75% of training. PPO uses learning rate 0.0003, GAE lambda 0.95, clip 0.2, four epochs, value coefficient 0.5 and entropy coefficient 0.01. PPO uses stochastic actions while training and greedy actor logits for evaluation; DQN/tabular evaluation also uses argmax. No external RL library is used.

**Baselines.** Random samples actions uniformly; Greedy uses full throttle with lane-following steering; Reactive uses a curvature-dependent speed limit and feedback steering; Predictive additionally calculates a braking-distance-based speed limit from the road ahead. These fixed controllers use the same physics, action space and initial conditions as learned controllers. Reactive is a meaningful strong baseline rather than a deliberately weak competitor.

## 4. Experimental protocol

- Main experiment: all four RL methods, 10,000 episodes each, independent from-scratch runs with training seeds 42, 43, 44 (12 runs; 120,000 episodes).
- Training circuits: geometry seeds 0–23 crossed with dry (1.0), wet (0.72), ice (0.48), giving 72 scenarios. Training randomly samples circuits and initial conditions; 70% of episodes start partway along the circuit.
- Evaluation: 90 separate geometry seeds 10000–10089, 30 per surface. The same initial offset and heading are generated for every controller with RNG seed 726; random-baseline action seeds are 500–589. This set is disjoint from both training and the previous application benchmark (100–189). No training during evaluation.
- Report the mean of the 90 scenarios for each training run, then mean and sample standard deviation across the three independent runs. Fixed baselines are evaluated once on the same cases; a training-seed SD is not defined for them. No selection of the best seed is used in the main comparison.
- A common episode budget was chosen for the feasible endterm experiment, not a common transition or compute budget. The original long-budget checkpoints are assessed separately. The experiment records source hashes, seed settings and checkpoint IDs in `results/`.

## 5. Results

| Policy | Completion (%) | Adjusted time (s) | Collisions | Return |
|---|---:|---:|---:|---:|
| Random | 0.00 | 74.03 | 3.34 | -589.66 |
| Greedy | 100.00 | 67.70 | 10.33 | 87.60 |
| Reactive | 100.00 | 37.31 | 0.00 | 304.67 |
| Predictive | 97.78 | 40.87 | 0.53 | 266.24 |
| SARSA | 19.26 ± 1.28 | 77.34 ± 1.48 | 4.87 ± 0.49 | -132.24 ± 9.85 |
| Q-Learning | 9.26 ± 3.39 | 75.81 ± 1.19 | 4.09 ± 0.36 | -130.95 ± 13.03 |
| DQN | 98.89 ± 1.92 | 29.14 ± 1.85 | 0.00 ± 0.00 | 316.72 ± 4.97 |
| PPO | 100.00 ± 0.00 | 36.56 ± 2.38 | 2.38 ± 0.58 | 256.98 ± 10.86 |

Mean ± sample SD across training seeds (RL only). See `results/summary.csv` for raw time, off-road time and progress.

![Adjusted race time on the new test set. Dots show individual training-seed means.](results/figures/adjusted_time.png){width=95%}

### Individual DQN runs

| Seed | Completion (%) | Adjusted time (s) | Collisions |
|---|---:|---:|---:|
| 42 | 96.67 | 29.71 | 0.00 |
| 43 | 100.00 | 30.64 | 0.00 |
| 44 | 100.00 | 27.07 | 0.00 |

DQN has the lowest mean adjusted time, 29.14 ± 1.85 s, versus Reactive's 37.31 s (21.89% lower). Every DQN seed has a lower mean adjusted time than Reactive, with no barrier hits in 270 evaluation runs, but three ice scenarios time out for seed 42. Reactive completes every scenario. PPO finishes all scenarios and has a slightly lower adjusted time than Reactive on average (36.56 vs 37.31 s), but it incurs more collisions and its advantage is not consistent across seeds. The tabular algorithms perform poorly at the 10,000-episode budget; they have not learned sufficiently reliable policies. These results support a DQN advantage in this specific experiment, not universal RL superiority.

![Training reward: mean and sample SD across seeds. Curves show online exploratory behavior, not greedy test performance.](results/figures/learning_reward.png){width=95%}

![Adjusted time by road surface (30 different track geometries per surface).](results/figures/surface_comparison.png){width=95%}

## 6. Limitations and improvements

The Frenet arcade simulator is not a calibrated vehicle dynamics model; there are no inter-car collisions, tire forces, or multi-agent decisions. The local observation aliases some driving situations and has limited lookahead. All methods use discrete controls. Training uses only 24 circuit geometries, and each test geometry is evaluated on a single surface, so surface comparisons also reflect different geometries. Three training seeds estimate variability only coarsely. Equal episodes do not imply equal environment steps, optimizer updates or wall time; the current historical logs do not record comparable environment-step totals for all four methods. A longer equal-transition experiment, additional independent seeds, more training geometries and a separate validation split are recommended. The test set was selected separately from earlier development benchmarks, but no preregistered statistical test was performed. Continuous PPO actions, a richer curvature preview, and a calibrated physics model are possible extensions.

## 7. Reproducibility and demonstration

Run `python experiments/verify_results.py` from `backend/` to reproduce evaluation from the exact saved checkpoints. To train again, follow the full command in `README.md`; outputs are isolated from application models. The result directory contains per-scenario CSV data, per-seed means, aggregated tables, learning histories, eight figures, training configurations and checkpoints. The visual demo uses React/Canvas, FastAPI and the same Python simulator; the inspector displays actual model outputs and optional physics-based constant-action predictions. The predictions are not internal model deliberation.