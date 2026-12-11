import argparse
import json
import time
import uuid

from .registry import checkpoint_path, resolve_checkpoint
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .deep_learning import train_neural
from .learning import (
    FULL_THROTTLE_POLICY,
    LEARNED_POLICY,
    PREDICTIVE_POLICY,
    Q_LEARNING,
    RANDOM_POLICY,
    REACTIVE_POLICY,
    SARSA,
    evaluate_one,
    pack_tracks,
    train_batch,
)
from .neural import NETWORK_FORMAT, NEURAL_MODELS, Network, evaluate_neural
from .physics import DT, MAX_STEPS, N_ACTIONS, N_STATES
from .track import SURFACES, generate

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
TABULAR_MODELS = ("sarsa", "qlearning")
TRAINABLE_MODELS = (*TABULAR_MODELS, *NEURAL_MODELS)
TABULAR_EPISODES = 250_000
NEURAL_EPISODES = 5_000
TRAINING_TRACK_SEEDS = range(24)
BATCH_SIZE = 500
NEURAL_BATCH_SIZE = 100
LEARNING_RATE = 0.08
DISCOUNT = 0.96
BENCHMARK_SEED_START = 100
COLLISION_PENALTY_SECONDS = 3
BENCHMARK_POLICIES = (
    ("random", RANDOM_POLICY),
    ("greedy", FULL_THROTTLE_POLICY),
    ("heuristic", REACTIVE_POLICY),
    ("predictive", PREDICTIVE_POLICY),
    *((name, LEARNED_POLICY) for name in TRAINABLE_MODELS),
)


def train(name, episodes=None, seed=42, callback=None, output=MODEL_DIR,
          resume=None, checkpoint_every=10000, on_checkpoint=None):
    if name not in TRAINABLE_MODELS:
        raise ValueError(f"Unknown trainable model: {name}")
    episodes = default_episodes(name) if episodes is None else episodes
    if episodes <= 0 or checkpoint_every <= 0:
        raise ValueError("Episodes and checkpoint interval must be positive")
    output = Path(output)
    (output / name).mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex
    history, restored, start_episode = [], None, 0
    parent = None
    if resume:
        parent, path = resolve_checkpoint(output, name, resume)
        with np.load(path, allow_pickle=False) as saved:
            meta = json.loads(str(saved['meta']))
            restored = ({k: saved[k] for k in saved.files if k != 'meta'}, meta)
        start_episode = meta['episodes']
        seed = meta['seed']
        history = list(meta['history'])
    total = start_episode + episodes
    milestones = sorted({total, *(m for m in (1000, 10000, 50000) if start_episode < m <= total),
                         *range(start_episode + checkpoint_every, total, checkpoint_every)})
    if len(milestones) > 100:
        raise ValueError('Choose a larger checkpoint interval (maximum 100 snapshots per run)')
    tracks = pack_tracks([generate(s, surface) for s in TRAINING_TRACK_SEEDS for surface in SURFACES])
    started = time.perf_counter()
    last_metadata = {}

    def record(end, rewards, collisions, completed):
        info = dict(episode=end, reward=round(float(rewards.mean()), 2),
                    completion=round(float(completed.mean()), 3), collisions=round(float(collisions.mean()), 2))
        history.append(info)
        if callback:
            callback(info)

    def checkpoint(end, arrays, details):
        nonlocal last_metadata
        version = f'seed{seed}_ep{end}_{run_id}'
        last_metadata = dict(name=name, episodes=end, seed=seed,
            seconds=round(time.perf_counter() - started, 2), history=list(history),
            trainingTrackSeeds=list(TRAINING_TRACK_SEEDS), runId=run_id,
            checkpoint=version, parent=parent, createdAt=time.time(), trainerState=True,
            targetEpisodes=total, resumeMode=('full' if restored and (name in TABULAR_MODELS or restored[1].get('trainerState')) else 'warm-start' if restored else 'scratch'),
            **({'format': NETWORK_FORMAT} if name in NEURAL_MODELS else {}), **details)
        save_model(checkpoint_path(output, name, version), last_metadata, arrays)
        if on_checkpoint:
            on_checkpoint(version, end)

    if name in NEURAL_MODELS:
        train_neural(name, tracks, total, seed, NEURAL_BATCH_SIZE, record,
                     start_episode, restored, checkpoint, milestones)
    else:
        train_tabular(name, tracks, total, seed, record, start_episode, restored, checkpoint, milestones)
    return last_metadata


def default_episodes(name):
    return NEURAL_EPISODES if name in NEURAL_MODELS else TABULAR_EPISODES


def train_tabular(name, tracks, episodes, seed, record, start_episode=0,
                  restored=None, checkpoint=None, milestones=()):
    q = np.zeros((N_STATES, N_ACTIONS), np.float32)
    counts = np.zeros_like(q, dtype=np.int32)
    if restored:
        q[:], counts[:] = restored[0]['q'], restored[0]['counts']
    algorithm = SARSA if name == "sarsa" else Q_LEARNING
    if checkpoint:
        checkpoint(start_episode, {'q': q, 'counts': counts}, {})
    start = start_episode
    while start < episodes:
        end = min(start + BATCH_SIZE, episodes, next((m for m in milestones if m > start), episodes))
        batch = train_batch(q, counts, *tracks, end-start, start, episodes,
                            algorithm, (seed + start) % (2**32), LEARNING_RATE, DISCOUNT)
        rewards, _, collisions, completed = batch.T
        record(end, rewards, collisions, completed)
        if checkpoint and end in milestones:
            checkpoint(end, {'q': q, 'counts': counts}, {})
        start = end
    return q, counts


def save_model(path, metadata, arrays):
    with NamedTemporaryFile(
        dir=path.parent, suffix=".tmp.npz", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        np.savez_compressed(temporary_path, meta=json.dumps(metadata), **arrays)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load(name, folder=MODEL_DIR, checkpoint=None):
    _, path = resolve_checkpoint(folder, name, checkpoint)
    with np.load(path, allow_pickle=False) as model:
        return model["q"], model["counts"], json.loads(str(model["meta"]))


def load_metadata(name, folder=MODEL_DIR, checkpoint=None):
    _, path = resolve_checkpoint(folder, name, checkpoint)
    with np.load(path, allow_pickle=False) as model:
        return json.loads(str(model["meta"]))


def load_policy(name, folder=MODEL_DIR, checkpoint=None):
    if name in TABULAR_MODELS:
        q, counts, _ = load(name, folder, checkpoint)
        return q, counts
    _, path = resolve_checkpoint(folder, name, checkpoint)
    with np.load(path, allow_pickle=False) as model:
        return Network(
            model["input_weights"],
            model["hidden_bias"],
            model["output_weights"],
            model["output_bias"],
        )


def benchmark(n=90, folder=MODEL_DIR):
    if n <= 0:
        raise ValueError("Benchmark needs at least one scenario")
    rng = np.random.default_rng(726)
    surfaces = tuple(SURFACES)
    scenarios = [
        (
            generate(BENCHMARK_SEED_START + index, surfaces[index % len(surfaces)]),
            float(rng.uniform(-4, 4)),
            float(rng.uniform(-0.07, 0.07)),
        )
        for index in range(n)
    ]
    results = []

    empty_q = np.empty((0, N_ACTIONS), np.float32)
    for name, policy in BENCHMARK_POLICIES:
        q, network = empty_q, None
        checkpoint = None
        if policy == LEARNED_POLICY:
            try:
                checkpoint, _ = resolve_checkpoint(folder, name)
                agent = load_policy(name, folder, checkpoint)
            except FileNotFoundError:
                continue
            if isinstance(agent, Network):
                network = agent
            else:
                q, _ = agent
        laps = np.array(
            [
                evaluate_neural(network, track, offset, heading)
                if network is not None
                else evaluate_one(
                    q,
                    track.curvature,
                    track.ds,
                    track.grip,
                    policy,
                    500 + index,
                    offset,
                    heading,
                )
                for index, (track, offset, heading) in enumerate(scenarios)
            ]
        )
        rewards, times, collisions, offroad_steps, completed, progress = laps.T
        success = completed > 0
        adjusted_times = times + COLLISION_PENALTY_SECONDS * collisions
        results.append(
            dict(
                model=name,
                checkpoint=checkpoint,
                completion=round(float(success.mean()) * 100, 2),
                meanTime=round(float(times.mean()), 2),
                adjustedTime=round(float(adjusted_times.mean()), 2),
                finishedMeanTime=round(float(times[success].mean()), 2)
                if success.any()
                else None,
                collisions=round(float(collisions.mean()), 2),
                offroadSeconds=round(float(offroad_steps.mean() * DT), 2),
                reward=round(float(rewards.mean()), 2),
                progress=round(float(np.minimum(progress, 1).mean() * 100), 2),
            )
        )

    report = dict(
        scenarios=n,
        seedStart=BENCHMARK_SEED_START,
        maxSeconds=int(MAX_STEPS * DT),
        collisionPenaltySeconds=COLLISION_PENALTY_SECONDS,
        results=results,
    )
    with NamedTemporaryFile(dir=folder, suffix=".tmp.json", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        temporary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        temporary_path.replace(Path(folder) / "benchmark.json")
    finally:
        temporary_path.unlink(missing_ok=True)
    return report


def print_progress(info):
    if info["episode"] % 3000 == 0:
        print(info, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", choices=["both", "all", *TRAINABLE_MODELS], default="both"
    )
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", help="Checkpoint ID for a single --model")
    parser.add_argument("--checkpoint-every", type=int, default=10000)
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--scenarios", type=int, default=90)
    args = parser.parse_args()
    if args.episodes is not None and args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.scenarios <= 0:
        parser.error("--scenarios must be positive")

    if args.resume and args.model not in TRAINABLE_MODELS:
        parser.error("--resume needs one algorithm")
    if not args.benchmark_only:
        if args.model == "both":
            models = TABULAR_MODELS
        elif args.model == "all":
            models = TRAINABLE_MODELS
        else:
            models = [args.model]
        for name in models:
            print("Training", name, flush=True)
            metadata = train(name, args.episodes, args.seed, print_progress, resume=args.resume, checkpoint_every=args.checkpoint_every)
            print(metadata["seconds"], flush=True)

    print(json.dumps(benchmark(args.scenarios), indent=2), flush=True)


if __name__ == "__main__":
    main()
