import json
import math
import threading

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .registry import list_checkpoints, resolve_checkpoint
from .race import predict_actions, simulate_race
from .physics import MAX_STEPS
from .track import SURFACES, generate
from .train import (
    MODEL_DIR,
    TRAINABLE_MODELS,
    benchmark,
    default_episodes,
    load_metadata,
    load_policy,
    train,
)

app = FastAPI(title="Pixel Drift RL")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_SEED = 2147483647
MODELS = {
    "random": "Random",
    "greedy": "Greedy full throttle",
    "heuristic": "Reactive baseline",
    "predictive": "Predictive baseline",
    "sarsa": "SARSA",
    "qlearning": "Q-Learning",
    "dqn": "DQN",
    "ppo": "PPO",
}


class Driver(BaseModel):
    name: str = Field(min_length=1, max_length=32)
    model: str
    color: str = "cyan"
    checkpoint: str | None = None
    checkpointLabel: str | None = None


class RaceRequest(BaseModel):
    seed: int = Field(default=42, ge=0, le=MAX_SEED)
    surface: str = "dry"
    drivers: list[Driver] = Field(min_length=1, max_length=8)
    equalStart: bool = False


PhysicsState = tuple[float, float, float, float, float, float, float]


class PredictionRequest(BaseModel):
    seed: int = Field(ge=0, le=MAX_SEED)
    surface: str
    car: PhysicsState
    steps: int = Field(default=8, ge=1, le=20)


class BatchPredictionRequest(BaseModel):
    seed: int = Field(ge=0, le=MAX_SEED)
    surface: str
    cars: list[PhysicsState | None] = Field(min_length=1, max_length=MAX_STEPS + 1)
    steps: int = Field(default=8, ge=1, le=20)


class TrainRequest(BaseModel):
    model: str = "qlearning"
    episodes: int | None = Field(default=None, ge=500, le=500000)
    seed: int = Field(default=42, ge=0, le=MAX_SEED)
    resume: str | None = None
    checkpointEvery: int = Field(default=10000, ge=500, le=500000)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/track")
def track(seed: int = 42, surface: str = "dry"):
    if not 0 <= seed <= MAX_SEED or surface not in SURFACES:
        raise HTTPException(400, "Invalid track settings")
    return generate(seed, surface).payload()


@app.get("/api/models")
def models():
    result = []
    for name, label in MODELS.items():
        data = {"id": name, "label": label, "available": True}
        if name in TRAINABLE_MODELS:
            try:
                data.update(load_metadata(name, MODEL_DIR))
                data["checkpoints"] = list_checkpoints(MODEL_DIR, name)
                data["latestCheckpoint"], _ = resolve_checkpoint(MODEL_DIR, name)
            except FileNotFoundError:
                data["available"] = False
                data["checkpoints"] = []
        result.append(data)
    return result


@app.get("/api/benchmark")
def results():
    path = MODEL_DIR / "benchmark.json"
    return (
        json.loads(path.read_text())
        if path.exists()
        else {"scenarios": 0, "results": []}
    )


@app.post("/api/race")
def race(req: RaceRequest):
    if req.surface not in SURFACES:
        raise HTTPException(400, "Invalid surface")
    circuit = generate(req.seed, req.surface)
    driver_models = [driver.model for driver in req.drivers]
    learned_policies = {}
    keys = []
    resolved_drivers = []
    for driver in req.drivers:
        name = driver.model
        if name not in MODELS:
            raise HTTPException(400, "Unknown model")
        if name in TRAINABLE_MODELS:
            try:
                version, _ = resolve_checkpoint(MODEL_DIR, name, driver.checkpoint)
                key = (name, version)
                if key not in learned_policies:
                    learned_policies[key] = load_policy(name, MODEL_DIR, version)
                meta = load_metadata(name, MODEL_DIR, version)
                driver = driver.model_copy(update={'checkpoint': version, 'checkpointLabel': f"{meta['episodes']:,} ep · seed {meta['seed']} · {meta.get('runId', 'legacy')[:8]}"})
            except (FileNotFoundError, ValueError) as exc:
                raise HTTPException(409, str(exc)) from exc
        else:
            key = name
            driver = driver.model_copy(update={'checkpoint': None, 'checkpointLabel': None})
        keys.append(key)
        resolved_drivers.append(driver.model_dump())
    replay = simulate_race(circuit, driver_models, learned_policies, keys, req.equalStart)
    return dict(track=circuit.payload(), drivers=resolved_drivers, **replay)


def validate_prediction_state(car: PhysicsState):
    if not all(math.isfinite(value) for value in car):
        raise HTTPException(400, "Invalid car state")
    distance, offset, heading, speed, slip, hits, off = car
    if not (-1e6 <= distance <= 1e6 and abs(offset) <= 32 and
            abs(heading) <= math.pi and 0 <= speed <= 132 and
            abs(slip) <= .66 and 0 <= hits <= MAX_STEPS and 0 <= off <= MAX_STEPS):
        raise HTTPException(400, "Car state outside simulation bounds")


@app.post("/api/predict")
def predict(req: PredictionRequest):
    if req.surface not in SURFACES:
        raise HTTPException(400, "Invalid surface")
    validate_prediction_state(req.car)
    return predict_actions(generate(req.seed, req.surface), req.car, req.steps)


@app.post("/api/predict-batch")
def predict_batch(req: BatchPredictionRequest):
    """Forecast an entire replay for one driver; preserve frame indices."""
    if req.surface not in SURFACES:
        raise HTTPException(400, "Invalid surface")
    for car in req.cars:
        if car is not None:
            validate_prediction_state(car)
    circuit = generate(req.seed, req.surface)
    return {"predictions": [
        predict_actions(circuit, car, req.steps) if car is not None else None
        for car in req.cars
    ]}


job = {"status": "idle"}
lock = threading.Lock()


@app.get("/api/training")
def training():
    with lock:
        return dict(job)


def run_training(req: TrainRequest):
    def record_progress(info):
        with lock:
            job["history"] = [*job["history"], info]

    def saved(version, end):
        with lock:
            job['savedCheckpoint'] = version
            job['savedEpisode'] = end

    try:
        train(req.model, req.episodes, req.seed, record_progress, output=MODEL_DIR,
              resume=req.resume, checkpoint_every=req.checkpointEvery, on_checkpoint=saved)
        benchmark(folder=MODEL_DIR)
        with lock:
            job["status"] = "done"
    except Exception as exc:
        with lock:
            job.update(status="error", error=str(exc))


@app.post("/api/training")
def start_training(req: TrainRequest):
    if req.model not in TRAINABLE_MODELS:
        raise HTTPException(400, "Only RL models can be trained")
    if req.episodes is None:
        req = req.model_copy(update={"episodes": default_episodes(req.model)})
    start_episode = 0
    previous_history = []
    if req.resume:
        try:
            version, _ = resolve_checkpoint(MODEL_DIR, req.model, req.resume)
            meta = load_metadata(req.model, MODEL_DIR, version)
            start_episode = meta['episodes']
            previous_history = meta['history']
            req = req.model_copy(update={'resume': version, 'seed': meta['seed']})
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(400, str(exc)) from exc
    if req.episodes // req.checkpointEvery + 4 > 100:
        raise HTTPException(400, 'Choose a larger checkpoint interval')
    with lock:
        if job["status"] == "running":
            raise HTTPException(409, "Training already running")
        job.clear()
        job.update(status="running", model=req.model, episodes=start_episode + req.episodes, startEpisode=start_episode, history=previous_history)

    threading.Thread(target=run_training, args=(req,), daemon=True).start()
    return {"status": "running"}
