import numpy as np
from numba import njit

from .physics import (
    DT,
    MAX_STEPS,
    N_ACTIONS,
    advance,
    greedy_policy,
    heuristic,
    initial,
    scripted_policy,
    state_id,
)

Q_LEARNING = 0
SARSA = 1

RANDOM_POLICY = 0
REACTIVE_POLICY = 1
PREDICTIVE_POLICY = 2
LEARNED_POLICY = 3
FULL_THROTTLE_POLICY = 4


@njit(cache=True)
def choose(q, state, epsilon):
    if np.random.random() < epsilon:
        return np.random.randint(N_ACTIONS)
    return np.argmax(q[state])


@njit(cache=True)
def train_batch(
    q,
    counts,
    curves,
    sizes,
    steps,
    grips,
    episodes,
    start,
    total,
    algorithm,
    seed,
    alpha,
    gamma,
):
    np.random.seed(seed)
    history = np.empty((episodes, 4))

    for episode in range(episodes):
        track_index = np.random.randint(len(sizes))
        curvature = curves[track_index, : sizes[track_index]]
        ds = steps[track_index]
        grip = grips[track_index]
        offset = np.random.uniform(-7, 7)
        heading = np.random.uniform(-0.12, 0.12)
        car = initial(offset, heading, np.random.uniform(0, 25))
        # Most training episodes start partway around the track, already moving.
        if np.random.random() < 0.70:
            distance = np.random.uniform(0, len(curvature) * ds * 0.85)
            car = (distance, offset, heading, np.random.uniform(15, 90), 0.0, 0.0, 0.0)

        epsilon = max(0.025, 0.45 * (1 - (start + episode) / max(1, total)) ** 2)
        state = state_id(car, curvature, ds, grip)
        action = choose(q, state, epsilon)
        total_reward = 0.0
        finished = False

        for step in range(MAX_STEPS):
            next_car, reward, finished = advance(car, action, curvature, ds, grip)
            next_state = state_id(next_car, curvature, ds, grip)
            next_action = choose(q, next_state, epsilon)
            counts[state, action] += 1

            target = reward
            if not finished:
                # SARSA uses the action actually selected by epsilon-greedy.
                # Q-learning uses the highest value available in the next state.
                if algorithm == SARSA:
                    next_value = q[next_state, next_action]
                else:
                    next_value = np.max(q[next_state])
                target += gamma * next_value
            q[state, action] += alpha * (target - q[state, action])

            total_reward += reward
            car, state, action = next_car, next_state, next_action
            if finished:
                break

        _, _, _, _, _, collisions, _ = car
        history[episode, 0] = total_reward
        history[episode, 1] = step + 1
        history[episode, 2] = collisions
        history[episode, 3] = finished
    return history


@njit(cache=True)
def evaluate_one(q, curvature, ds, grip, policy, seed, offset=0.0, heading=0.0):
    np.random.seed(seed)
    car = initial(offset, heading)
    total_reward = 0.0
    finished = False

    for step in range(MAX_STEPS):
        if policy == RANDOM_POLICY:
            action = np.random.randint(N_ACTIONS)
        elif policy == REACTIVE_POLICY:
            action = heuristic(car, curvature, ds, grip)
        elif policy == PREDICTIVE_POLICY:
            action = scripted_policy(car, curvature, ds, grip)
        elif policy == FULL_THROTTLE_POLICY:
            action = greedy_policy(car, curvature, ds, grip)
        else:
            action = np.argmax(q[state_id(car, curvature, ds, grip)])

        car, reward, finished = advance(car, action, curvature, ds, grip)
        total_reward += reward
        if finished:
            break

    distance, _, _, _, _, collisions, offroad_steps = car
    return np.array(
        [
            total_reward,
            (step + 1) * DT,
            collisions,
            offroad_steps,
            1.0 if finished else 0.0,
            distance / (len(curvature) * ds),
        ]
    )


def pack_tracks(tracks):
    """Store variable-length tracks in arrays suitable for Numba."""
    sizes = np.array([len(track.curvature) for track in tracks])
    curves = np.zeros((len(tracks), max(sizes)))
    for index, track in enumerate(tracks):
        curves[index, : sizes[index]] = track.curvature
    steps = np.array([track.ds for track in tracks])
    grips = np.array([track.grip for track in tracks])
    return curves, sizes, steps, grips
