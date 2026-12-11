import numpy as np
import pytest
from fastapi.testclient import TestClient
from pixel_drift.api import app
from pixel_drift.physics import (
    DIMS,
    MAX_STEPS,
    N_ACTIONS,
    N_STATES,
    advance,
    features,
    heuristic,
    initial,
    state_id,
)
from pixel_drift.track import generate
from pixel_drift.train import load, train


@pytest.mark.parametrize("surface", ["dry", "wet", "ice"])
def test_track_reproducible(surface):
    track = generate(123, surface)
    repeated_track = generate(123, surface)
    assert np.allclose(track.points, repeated_track.points)
    assert track.length > 500 and track.ds > 0
    assert np.isfinite(track.curvature).all()
    assert np.allclose(track.pose(0, 0, 0), track.pose(track.length, 0, 0))


@pytest.mark.parametrize("seed", [0, 1, 4, 11, 2**31 - 1])
def test_track_has_a_starting_straight_and_room_between_sections(seed):
    track = generate(seed)
    assert np.max(np.abs(track.curvature[:10])) < 0.001
    assert np.max(np.abs(track.curvature)) < 0.018

    indices = np.arange(len(track.points))
    index_gaps = np.abs(indices[:, None] - indices)
    arc_gaps = np.minimum(index_gaps, len(indices) - index_gaps) * track.ds
    remote = arc_gaps >= 135
    deltas = track.points[:, None, :] - track.points
    assert np.min(np.linalg.norm(deltas[remote], axis=1)) >= 80


def test_chicane_bends_in_both_directions_on_each_surface():
    dry = generate(11, "dry")
    ice = generate(11, "ice")
    assert np.array_equal(dry.points, ice.points)
    straight = np.abs(dry.curvature) < 0.001
    assert straight.sum() * dry.ds > 120
    assert dry.curvature.min() < -0.005
    assert dry.curvature.max() > 0.005


def test_action_and_state():
    track = generate(100)
    start = car = initial()
    for _ in range(30):
        action = heuristic(car, track.curvature, track.ds, track.grip)
        assert 0 <= action < N_ACTIONS
        car, reward, _ = advance(car, action, track.curvature, track.ds, track.grip)
        state = state_id(car, track.curvature, track.ds, track.grip)
        bins = features(car, track.curvature, track.ds, track.grip)
        assert 0 <= state < N_STATES
        assert state == np.ravel_multi_index(bins, DIMS)
        assert np.isfinite(np.array(car)).all() and np.isfinite(reward)
    assert car[0] > start[0] and car[3] > 0


def test_offroad_can_recover():
    track = generate(10)
    car = initial(27)
    next_car, _, _ = advance(car, 7, track.curvature, track.ds, track.grip)
    assert next_car[3] > 0


@pytest.mark.parametrize("model", ["sarsa", "qlearning"])
def test_pretrained_policy(model):
    q, counts, meta = load(model)
    assert q.shape == counts.shape == (N_STATES, N_ACTIONS)
    assert np.isfinite(q).all() and counts.sum() > 0
    assert meta["name"] == model
    assert meta["episodes"] == meta["history"][-1]["episode"] > 0


@pytest.mark.parametrize("model", ["sarsa", "qlearning"])
def test_training_saves_a_loadable_model(model, tmp_path):
    history = []
    train(model, episodes=5, seed=42, callback=history.append, output=tmp_path)

    q, counts, metadata = load(model, tmp_path)
    assert q.shape == counts.shape == (N_STATES, N_ACTIONS)
    assert np.isfinite(q).all()
    assert 0 < counts.sum() <= 5 * MAX_STEPS
    assert metadata["history"] == history
    assert history[-1]["episode"] == 5


def test_api_and_real_q_values():
    c = TestClient(app)
    assert c.get("/api/health").json() == {"status": "ok"}
    assert c.get("/api/track?seed=100&surface=ice").status_code == 200
    assert c.get("/api/track?surface=invalid").status_code == 400
    req = {
        "seed": 100,
        "surface": "ice",
        "drivers": [
            {"name": "Agent", "model": "qlearning", "color": "cyan"},
            {"name": "Baseline", "model": "greedy", "color": "gold"},
        ],
    }
    r = c.post("/api/race", json=req)
    assert r.status_code == 200
    data = r.json()
    assert 1 < len(data["frames"]) <= MAX_STEPS + 1
    decision = data["frames"][1][0]["decision"]
    q, counts, _ = load("qlearning")
    sid = decision["state"]
    assert decision["action"] == int(np.argmax(q[sid]))
    assert np.allclose(decision["q"], q[sid], atol=0.0001)
    assert decision["visits"] == counts[sid].tolist()
    assert data["frames"][1][1]["decision"]["q"] is None
    assert c.post("/api/race", json={**req, "surface": "bad"}).status_code == 400
    assert c.get("/api/models").status_code == 200
    assert c.get("/api/benchmark").json()["scenarios"] == 90
