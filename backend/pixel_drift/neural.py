from dataclasses import dataclass

import numpy as np
from numba import njit

from .physics import (
    DT,
    MAX_SPEED,
    MAX_STEPS,
    N_ACTIONS,
    advance,
    curv_at,
    initial,
    upcoming_curvature,
)
from .track import HALF_WIDTH

NEURAL_MODELS = ("dqn", "ppo")
OBSERVATION_SIZE = 7
HIDDEN_SIZE = 64
NETWORK_FORMAT = "mlp-v1"
REWARD_SCALE = 0.1


@njit(cache=True)
def observe(car, curvature, ds, grip):
    """The same seven features as the Q-table, scaled before entering the network."""
    distance, offset, heading, speed, slip, _, _ = car
    return np.array(
        [
            offset / HALF_WIDTH,
            heading / 0.70,
            speed / MAX_SPEED,
            slip / 0.66,
            curv_at(distance, curvature, ds) / 0.02,
            upcoming_curvature(distance, speed, curvature, ds) / 0.02,
            (grip - 0.72) / 0.28,
        ],
        dtype=np.float32,
    )


def log_probabilities(logits):
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


@dataclass
class Network:
    input_weights: np.ndarray
    hidden_bias: np.ndarray
    output_weights: np.ndarray
    output_bias: np.ndarray

    @classmethod
    def initialize(cls, model, rng):
        outputs = N_ACTIONS + (model == "ppo")
        input_limit = np.sqrt(6 / (OBSERVATION_SIZE + HIDDEN_SIZE))
        input_weights = rng.uniform(
            -input_limit, input_limit, (OBSERVATION_SIZE, HIDDEN_SIZE)
        )
        output_weights = rng.uniform(-0.03, 0.03, (HIDDEN_SIZE, outputs))
        return cls(
            input_weights.astype(np.float32),
            np.zeros(HIDDEN_SIZE, dtype=np.float32),
            output_weights.astype(np.float32),
            np.zeros(outputs, dtype=np.float32),
        )

    @property
    def parameters(self):
        return (
            self.input_weights,
            self.hidden_bias,
            self.output_weights,
            self.output_bias,
        )

    def forward(self, observations):
        hidden = np.tanh(observations @ self.input_weights + self.hidden_bias)
        return hidden @ self.output_weights + self.output_bias, hidden

    def gradients(self, observations, hidden, output_gradient):
        hidden_gradient = (output_gradient @ self.output_weights.T) * (1 - hidden**2)
        return (
            observations.T @ hidden_gradient,
            hidden_gradient.sum(axis=0),
            hidden.T @ output_gradient,
            output_gradient.sum(axis=0),
        )


class Adam:
    def __init__(self, network, learning_rate):
        self.parameters = network.parameters
        self.learning_rate = learning_rate
        self.first_moments = [np.zeros_like(parameter) for parameter in self.parameters]
        self.second_moments = [
            np.zeros_like(parameter) for parameter in self.parameters
        ]
        self.steps = 0

    def update(self, gradients):
        self.steps += 1
        # Clip the global norm before updating the moments.
        norm = np.sqrt(
            sum(float(np.vdot(gradient, gradient)) for gradient in gradients)
        )
        scale = 1 / max(1, norm)
        for parameter, first, second, gradient in zip(
            self.parameters, self.first_moments, self.second_moments, gradients
        ):
            gradient = gradient * scale
            first *= 0.9
            first += 0.1 * gradient
            second *= 0.999
            second += 0.001 * gradient**2
            corrected_mean = first / (1 - 0.9**self.steps)
            corrected_variance = second / (1 - 0.999**self.steps)
            parameter -= (
                self.learning_rate
                * corrected_mean
                / (np.sqrt(corrected_variance) + 1e-8)
            )


def evaluate_neural(network, track, offset, heading):
    car = initial(offset, heading)
    total_reward = 0.0
    curvature, ds, grip = track.curvature, track.ds, track.grip
    for step in range(MAX_STEPS):
        output, _ = network.forward(observe(car, curvature, ds, grip))
        action = int(output[:N_ACTIONS].argmax())
        car, reward, finished = advance(car, action, curvature, ds, grip)
        total_reward += reward
        if finished:
            break
    distance, _, _, _, _, collisions, offroad_steps = car
    return (
        total_reward,
        (step + 1) * DT,
        collisions,
        offroad_steps,
        float(finished),
        distance / track.length,
    )
