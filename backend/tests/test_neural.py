import numpy as np
import pytest
from fastapi.testclient import TestClient
from pixel_drift import api
from pixel_drift.deep_learning import (
    CLIP_RANGE,
    DISCOUNT,
    ENTROPY_COEFFICIENT,
    VALUE_COEFFICIENT,
    generalized_advantages,
    ppo_gradient,
)
from pixel_drift.neural import REWARD_SCALE, Network, log_probabilities, observe
from pixel_drift.physics import N_ACTIONS, initial
from pixel_drift.track import generate
from pixel_drift.train import benchmark, load_policy, train


@pytest.mark.parametrize("model", ["dqn", "ppo"])
def test_train_load_and_race_with_saved_network(model, tmp_path, monkeypatch):
    history = []
    metadata = train(
        model, episodes=12, seed=42, callback=history.append, output=tmp_path
    )
    assert metadata["updates"] > 0
    assert metadata["history"] == history
    assert history[-1]["episode"] == 12
    network = load_policy(model, tmp_path)
    assert isinstance(network, Network)
    assert all(np.isfinite(parameter).all() for parameter in network.parameters)

    monkeypatch.setattr(api, "MODEL_DIR", tmp_path)
    request = {
        "seed": 11,
        "surface": "wet",
        "drivers": [{"name": "Agent", "model": model}],
    }
    with TestClient(api.app) as client:
        models = {entry["id"]: entry for entry in client.get("/api/models").json()}
        assert models[model]["available"] is True
        assert models[model]["episodes"] == 12
        response = client.post("/api/race", json=request)
        assert response.status_code == 200
        decision = response.json()["frames"][1][0]["decision"]

    track = generate(11, "wet")
    inputs = observe(initial(), track.curvature, track.ds, track.grip)
    output, _ = network.forward(inputs)
    assert decision["action"] == int(output[:N_ACTIONS].argmax())
    np.testing.assert_allclose(decision["observation"], inputs, atol=0.0001)
    assert decision["visits"] is None
    if model == "dqn":
        np.testing.assert_allclose(decision["q"], output / REWARD_SCALE, atol=0.0001)
    else:
        assert decision["q"] is None
        assert decision["value"] == pytest.approx(
            output[N_ACTIONS] / REWARD_SCALE, abs=0.0001
        )
        np.testing.assert_allclose(
            decision["probabilities"], np.exp(log_probabilities(output[:N_ACTIONS]))
        )
        assert sum(decision["probabilities"]) == pytest.approx(1)

    report = benchmark(n=2, folder=tmp_path)
    assert report["scenarios"] == 2
    assert report["results"][-1]["model"] == model


def test_ppo_bootstraps_timeouts_but_not_finishes():
    rewards = np.array([[10.0, 10.0]])
    values = np.array([[0.5, 0.5]])
    finished = np.array([[True, False]])
    valid = np.array([[True, True]])
    bootstrap = np.array([1.0, 1.0])
    advantages = generalized_advantages(rewards, values, finished, valid, bootstrap)
    np.testing.assert_allclose(advantages, [[0.5, 0.5 + DISCOUNT]])


def test_ppo_gradient_matches_clipped_objective():
    rng = np.random.default_rng(19)
    output = rng.normal(0, 0.2, size=(4, N_ACTIONS + 1))
    actions = np.array([0, 1, 2, 3])
    rows = np.arange(len(actions))
    advantages = np.array([0.7, -0.8, 0.3, -0.4])
    returns = np.array([0.2, -0.1, 0.5, 0.3])
    log_prob = log_probabilities(output[:, :N_ACTIONS])[rows, actions]
    old_log_prob = log_prob - np.log([1.4, 0.6, 1.05, 0.95])

    def loss(prediction):
        log_probs = log_probabilities(prediction[:, :N_ACTIONS])
        ratio = np.exp(log_probs[rows, actions] - old_log_prob)
        clipped = ratio.clip(1 - CLIP_RANGE, 1 + CLIP_RANGE)
        policy_loss = -np.minimum(ratio * advantages, clipped * advantages).mean()
        entropy_loss = (
            ENTROPY_COEFFICIENT * (np.exp(log_probs) * log_probs).sum(axis=1).mean()
        )
        value_error = prediction[:, N_ACTIONS] - returns
        value_loss = 0.5 * VALUE_COEFFICIENT * (value_error**2).mean()
        return policy_loss + entropy_loss + value_loss

    analytic = ppo_gradient(output, actions, old_log_prob, advantages, returns)
    numeric = np.empty_like(output)
    step = 1e-5
    for index in np.ndindex(output.shape):
        perturbation = np.zeros_like(output)
        perturbation[index] = step
        numeric[index] = (loss(output + perturbation) - loss(output - perturbation)) / (
            2 * step
        )
    np.testing.assert_allclose(analytic, numeric, atol=1e-8)
