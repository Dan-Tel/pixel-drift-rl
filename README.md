# PIXEL DRIFT RL

A 2D pixel-art autonomous racing lab. Python / NumPy / Numba / FastAPI + React / TypeScript / Canvas. The repository includes pretrained SARSA, Q-learning, DQN and PPO models, original PNG sprites and tiles, deterministic procedural circuits, a racing dashboard and a training laboratory.

## Quick start (Windows / macOS / Linux)

Use Python 3.11 or 3.12 (3.13 was used for the included tests), Node.js 20.19+ or 22+, npm, and an internet connection for first-time dependency installation. No GPU required. Extract the entire archive, including `backend/models/`.

**Terminal 1 - backend**

```bash
cd backend
python -m venv .venv
or
py -m venv venv
```

Activate the environment:
- Windows PowerShell: `.\.venv\Scripts\Activate.ps1`
- Windows CMD: `.venv\Scripts\activate.bat`
- macOS / Linux: `source .venv/bin/activate`

```bash
python -m pip install -r requirements.txt
python -m uvicorn pixel_drift.api:app --host 127.0.0.1 --port 8000
```

**Terminal 2 - frontend** (from repository root)

```bash
cd frontend
npm install
npm run dev
```

Open **http://127.0.0.1:5173**. Vite proxies `/api` to the Python server. The default demonstration is seed 100 on ice. Click **Start race**. The included models mean that training is not necessary to start playing.

## Features

- 2D Canvas: original 8 colored pixel car sprites, grass/asphalt/wet/ice texture tiles, tree sprites, checkerboard start line, curbs, skid marks, driver markers and velocity vector.
- Any nonnegative integer track seed (up to 2^31-1) generates a reproducible circuit. Layouts include long straights, chicanes, infield sections and tight turnarounds. Dry, wet and ice use the same geometry for a given seed.
- 1-8 drivers, editable names, colors and models. Random, greedy full-throttle, reactive heuristic, predictive heuristic, SARSA, Q-learning, DQN and PPO.
- Live standings, progress, timing, collision count, selected driver's speed, lateral offset, slip and accumulated reward. Official time adds 3 seconds per barrier hit, equally for every driver. Cars are ghosts (no inter-car physics).
- The agent inspector shows inputs before each decision and telemetry after the physics step. SARSA and Q-learning show the discrete state, Q-values and training visits. DQN shows normalized inputs and Q-values. PPO shows normalized inputs, action probabilities and the critic's value estimate.
- Replay pause/reset/single-step/scrubbing, 0.25-8x playback speed, trails and labels switches, JSON replay export. Physics and decisions are computed in Python before replay.
- Training lab: train any of the four learned policies from scratch, set the seed and episode count, review training curves and compare saved models on the benchmark. Training saves immutable versioned checkpoints; the supplied flat `.npz` files remain unchanged.

## CLI training and evaluation

From `backend`, with the virtual environment active:

```bash
# Quick experiment (creates a new run; preserves supplied model)
python -m pixel_drift.train --model qlearning --episodes 10000
# Train both tabular agents
python -m pixel_drift.train --model both --episodes 250000 --seed 42
# or
python -m pixel_drift.train --model sarsa --episodes 250000 --seed 42
python -m pixel_drift.train --model qlearning --episodes 250000 --seed 42
# Train either neural agent
python -m pixel_drift.train --model dqn --episodes 250000 --seed 42
python -m pixel_drift.train --model ppo --episodes 250000 --seed 42
# Evaluate only, without changing weights
python -m pixel_drift.train --benchmark-only --scenarios 90
```

Training runs on the CPU using NumPy and Numba. The training seed controls track sampling and exploration. The UI supports 500-500,000 episodes. Models are stored as compressed NumPy arrays with their training history. The benchmark evaluates the latest saved nonzero checkpoint of each available algorithm and regenerates `models/benchmark.json`, with checkpoint IDs recorded.

DQN and PPO use the existing nine actions and seven features. The neural policies receive normalized continuous inputs. DQN updates a value network from replayed transitions using a separate target network. PPO samples actions during training and updates a categorical actor and critic with generalized advantage estimation and a clipped objective. Its initial action distribution favors throttle equally in all steering directions to encourage early exploration while moving. Races and benchmark laps use the highest-scoring action for either model.

The original checkpoint episode counts and seed are displayed from their metadata in the Model garage. The endterm report records the independent-seed experiment on a separate test set. The benchmark shown in the app uses its original exploratory scenarios.

## Structure

```
backend/
  pixel_drift/track.py      # seeded geometry + world poses
  pixel_drift/physics.py    # continuous local physics + state discretization + baselines
  pixel_drift/learning.py   # SARSA, Q-learning and evaluation loops
  pixel_drift/neural.py     # normalized observations and neural network
  pixel_drift/deep_learning.py # DQN replay, PPO rollouts and updates
  pixel_drift/train.py      # model persistence, training, benchmark CLI
  pixel_drift/api.py        # FastAPI endpoints and training job status
  pixel_drift/race.py       # policy decisions, race simulation and replay frames
  models/                   # pretrained Q tables and networks, history, benchmark
  tests/                    # physics, model and API tests
frontend/
  src/App.tsx               # tabs and shared error display
  src/useRace.ts            # circuit settings, race requests and replay clock
  src/RaceDashboard.tsx     # circuit setup, replay, standings and agent inspector
  src/TrackCanvas.tsx       # static track, moving cars and trails
  src/useTraining.ts        # training requests, status polling and model data
  src/TrainingLab.tsx       # experiment settings, learning curve and benchmark
  src/types.ts              # typed API contract
  public/assets/            # original PNG game art
tools/make_assets.py        # optional original asset generator (Pillow)
REPORT.md                  # concise academic report and measured findings
```

### Limitations

- Arcade Frenet-coordinate physics: inertia and grip, not a full rigid-body tire-force simulation. Speed and distances are simulation units labeled m/s and m; parameter magnitudes are not intended to model a particular car.
- Single-lap ghost racing, no overtaking interactions. Race output is precomputed, then replayed; policy visualization is the real decision trace.

### Race analysis / Agent Inspector

Start a race and use the analysis tabs above the track. Select the driver using the leaderboard or inspector.
- **Action prediction:** works during playback and while paused. Choose a driver and a horizon of 3-20 physics steps. Forecasts for that replay are calculated in one `POST /api/predict-batch` request and cached locally (up to four driver/horizon combinations per replay), so scrubbing and playback require no per-frame requests. Live forecasts use the action for the current playback interval; paused forecasts match the recorded decision in Agent Inspector (frame zero shows the first action). The white ring marks the pre-action position. Each of the nine actions is held fixed; this is a counterfactual physics simulation, not the policy's plan. Use **Live prediction** to disable the overlay during playback or **Show table** (off by default) to reveal the comparison table. The table keeps its rows while loading; select alternatives using Compare or a table row. Rewards are undiscounted. The original single-state `POST /api/predict` remains available.
- **Collision heatmap:** counts new barrier hits, grouped into 22-unit cells using post-impact positions. Intensity is relative to the busiest cell in the selected replay range.
- **Racing lines:** compare recorded driver trajectories by color, for elapsed or entire replay, all or selected driver.
- **Speed map:** selected driver's recorded mean segment speed or actual speed change (including distinct impact color); does not infer pedal use from velocity.
- **Before / after:** the inspector explicitly distinguishes the input state and Q-values/probabilities from post-action telemetry. On the initial frame or after a driver finishes, no new decision is shown.

No changes to physics, training algorithms or model checkpoints. Restart both servers after updating; generate a new replay to get the before/after data. Analysis overlays suppress particle effects and short trails to avoid obscuring the data.


## Model Registry edition

The original flat model files are still selectable as `legacy`; they are never
modified by the new training code. New runs save independent files such as
`models/dqn/seed42_ep10000_<run-id>.npz`. A unique run ID prevents collisions
between experiments with the same seed and episode count. Every run saves its
initial state, milestones at 1,000 / 10,000 / 50,000 episodes (if crossed), the
configured interval (default 10,000 additional episodes), and the final state.
The UI limits the number of saved checkpoints per run to bound disk use.

- **Training Lab → Starting checkpoint:** From scratch or select a saved version.
  In resume mode, Episodes means *additional* episodes and the parent's seed is used.
- **Race control → Starting grid:** Choose an algorithm and checkpoint per driver.
  Enable Equal start for a controlled ghost-car comparison (cars overlap initially).
  Each replay records the resolved checkpoint IDs and version labels, even when
  the Latest saved option is selected.
- **Model garage:** Expand each algorithm to see its saved checkpoints. New
  snapshots become available as training proceeds. Latest saved means most
  recently saved positive-episode checkpoint, not necessarily the best or final.
- **Resume:** Tabular snapshots retain Q values and visit counts. New neural
  snapshots additionally retain Adam moments, update counter, NumPy RNG state,
  and for DQN the target network, valid replay data, cursor and update remainder.
  Saves occur at episode-batch boundaries, after PPO's rollout update. Legacy
  neural checkpoints have weights only, so their continuation is a **warm start**
  with a new optimizer/replay state. Historical intermediate snapshots cannot
  be recovered from the old final weights. Extending the target episode budget
  recomputes the exploration schedule; a changed budget is not bit-identical
  to the original run. A resume is always a new branch, preserving its parent.

CLI example (from `backend/`):

```bash
python -m pixel_drift.train --model dqn --episodes 50000 --checkpoint-every 10000
python -m pixel_drift.train --model dqn --resume legacy --episodes 5000
# or use the full filename stem of any version in models/dqn/
```

Restart both servers when applying the patch. No model retraining is required
for existing races. New intermediate snapshots appear only after real training.
The benchmark remains a latest-per-algorithm comparison, not a benchmark of all
historical versions. For a specific version use the race setup.

## Endterm: reproduce the independent-seed experiment

The primary experiment is the **equal 10,000-episode budget**, with 12 independent
training runs (four RL algorithms * seeds 42, 43, 44). It uses the current
procedural generator, train geometry seeds 0-23 and a separate test set of 90
geometry seeds 10000-10089, with 30 cases per surface. This is separate from the
app's exploratory benchmark (seed 100-189). The original long-budget models
remain unchanged and are evaluated separately as `legacy` in the research data.

From `backend/` in the activated environment:

```bash
python -m pip install -r requirements-experiments.txt
# Verify the submitted experiment from saved policies, without retraining:
python experiments/verify_results.py
# Recreate all 12 independent runs into a NEW folder (does not touch app models):
python experiments/run_experiments.py --seeds 42 43 44 --episodes 10000 --scenarios 90 --test-start 10000 --workers 3 --output ../results_reproduced
# Recreate plots from the submitted CSV files:
python experiments/plot_results.py --output ../results
```

Use `--workers 1` on a lower-memory computer. The script fixes BLAS thread counts.
To continue an interrupted experiment, repeat the same command with `--reuse`.
This skips only completed runs with matching configuration; incomplete runs
restart from scratch. It is not resume training from a different seed.

`results/experiment_config.json` records the configuration, dependency versions,
and SHA-256 hashes of the backend implementation. `results/runs/` records exact
checkpoint IDs and per-scenario measurements. `results/checkpoints/` contains
all retained experiment snapshots, isolated from the app. `raw_results.csv`,
`per_run.csv`, `summary.csv`, `surface_summary.csv`, `learning_curves.csv`, and
`figures/` are the evidence used in the report. `summary.csv` uses sample SD
(ddof=1) across training-seed means, not across 270 correlated evaluation rows.
No training-seed SD is assigned to fixed baselines or single legacy policies.
UUIDs and wall-clock times vary between runs; numerical results may also differ
slightly across platforms. The saved checkpoints permit direct evaluation.

To race the experimental snapshots in the UI, copy the desired `.npz` files
from `results/checkpoints/<algorithm>/` to `backend/models/<algorithm>/` (create
the subfolder if absent), refresh the Model garage, and select explicit versions.
Do not replace the flat `legacy` models. Select Equal start for a fair replay.

See `REPORT.md` for the current experiment and limitations.
The project uses the existing discrete actions for all four RL algorithms.
