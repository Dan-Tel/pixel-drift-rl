import numpy as np
from numba import njit

from .neural import (
    OBSERVATION_SIZE,
    REWARD_SCALE,
    Adam,
    Network,
    log_probabilities,
    observe,
)
from .physics import MAX_STEPS, N_ACTIONS, advance

ENVIRONMENTS = 16
MINIBATCH_SIZE = 128
DISCOUNT = 0.99
REPLAY_CAPACITY = 30_000
REPLAY_WARMUP = 256
UPDATE_INTERVAL = 32
TARGET_INTERVAL = 160
PPO_EPOCHS = 4
GAE_LAMBDA = 0.95
CLIP_RANGE = 0.2
VALUE_COEFFICIENT = 0.5
ENTROPY_COEFFICIENT = 0.01


@njit(cache=True)
def observe_drivers(cars, track_ids, curves, sizes, steps, grips):
    observations = np.empty((len(cars), OBSERVATION_SIZE), dtype=np.float32)
    for driver, track_id in enumerate(track_ids):
        observations[driver] = observe(
            cars[driver],
            curves[track_id, : sizes[track_id]],
            steps[track_id],
            grips[track_id],
        )
    return observations


@njit(cache=True)
def step_drivers(cars, active, actions, track_ids, curves, sizes, steps, grips):
    observations = np.empty((len(active), OBSERVATION_SIZE), dtype=np.float32)
    rewards = np.empty(len(active), dtype=np.float32)
    finished = np.empty(len(active), dtype=np.bool_)
    for row, driver_id in enumerate(active):
        track_id = track_ids[driver_id]
        curvature = curves[track_id, : sizes[track_id]]
        ds, grip = steps[track_id], grips[track_id]
        car, reward, done = advance(cars[driver_id], actions[row], curvature, ds, grip)
        for column in range(len(car)):
            cars[driver_id, column] = car[column]
        observations[row] = observe(car, curvature, ds, grip)
        rewards[row] = reward
        finished[row] = done
    return observations, rewards, finished


class DrivingBatch:
    """Independent episodes sharing the same physics and a batched policy."""

    def __init__(self, tracks, count, rng):
        _, sizes, steps, _ = tracks
        self.tracks = tracks
        self.track_ids = rng.integers(len(sizes), size=count)
        self.cars = np.zeros((count, 7))
        self.cars[:, 1] = rng.uniform(-7, 7, count)
        self.cars[:, 2] = rng.uniform(-0.12, 0.12, count)
        self.cars[:, 3] = rng.uniform(0, 25, count)
        rolling = rng.random(count) < 0.70
        track_lengths = sizes[self.track_ids[rolling]] * steps[self.track_ids[rolling]]
        self.cars[rolling, 0] = rng.uniform(0, track_lengths * 0.85)
        self.cars[rolling, 3] = rng.uniform(15, 90, rolling.sum())
        self.observations = observe_drivers(self.cars, self.track_ids, *tracks)
        self.rewards = np.zeros(count)
        self.finished = np.zeros(count, dtype=bool)
        self.active = np.arange(count)

    def step(self, actions):
        active = self.active
        observations, rewards, finished = step_drivers(
            self.cars, active, actions, self.track_ids, *self.tracks
        )
        self.observations[active] = observations
        self.rewards[active] += rewards
        self.finished[active] = finished
        self.active = active[~finished]
        return observations, rewards, finished

    def summary(self):
        return np.column_stack((self.rewards, self.cars[:, 5], self.finished))


class ReplayBuffer:
    def __init__(self):
        shape = (REPLAY_CAPACITY, OBSERVATION_SIZE)
        self.observations = np.empty(shape, dtype=np.float32)
        self.next_observations = np.empty(shape, dtype=np.float32)
        self.actions = np.empty(REPLAY_CAPACITY, dtype=np.int64)
        self.rewards = np.empty(REPLAY_CAPACITY, dtype=np.float32)
        self.finished = np.empty(REPLAY_CAPACITY, dtype=bool)
        self.cursor = 0
        self.size = 0

    def append(self, observations, actions, next_observations, rewards, finished):
        count = len(actions)
        indices = (self.cursor + np.arange(count)) % REPLAY_CAPACITY
        self.observations[indices] = observations
        self.actions[indices] = actions
        self.next_observations[indices] = next_observations
        self.rewards[indices] = rewards * REWARD_SCALE
        self.finished[indices] = finished
        self.cursor = (self.cursor + count) % REPLAY_CAPACITY
        self.size = min(REPLAY_CAPACITY, self.size + count)


class DqnTrainer:
    def __init__(self, rng):
        self.rng = rng
        self.network = Network.initialize("dqn", rng)
        self.target = Network(
            *(parameter.copy() for parameter in self.network.parameters)
        )
        self.optimizer = Adam(self.network, learning_rate=0.001)
        self.replay = ReplayBuffer()
        self.transitions = 0

    def episodes(self, environment, progress):
        epsilon = 0.06 + 0.94 * (1 - min(1, progress / 0.75)) ** 2
        for _ in range(MAX_STEPS):
            if not len(environment.active):
                break
            observations = environment.observations[environment.active]
            values, _ = self.network.forward(observations)
            actions = values.argmax(axis=1)
            explore = self.rng.random(len(actions)) < epsilon
            actions[explore] = self.rng.integers(N_ACTIONS, size=explore.sum())
            next_observations, rewards, finished = environment.step(actions)
            self.replay.append(
                observations, actions, next_observations, rewards, finished
            )
            self.transitions += len(actions)
            if (
                self.replay.size >= REPLAY_WARMUP
                and self.transitions >= UPDATE_INTERVAL
            ):
                self.transitions %= UPDATE_INTERVAL
                self.update()

    def update(self):
        buffer = self.replay
        indices = self.rng.integers(buffer.size, size=MINIBATCH_SIZE)
        observations = buffer.observations[indices]
        actions = buffer.actions[indices]
        target_values, _ = self.target.forward(buffer.next_observations[indices])
        targets = buffer.rewards[indices] + DISCOUNT * target_values.max(axis=1) * (
            ~buffer.finished[indices]
        )
        values, hidden = self.network.forward(observations)
        rows = np.arange(len(indices))
        error = values[rows, actions] - targets
        output_gradient = np.zeros_like(values)
        # The derivative of Huber loss is bounded for large TD errors.
        output_gradient[rows, actions] = np.clip(error, -1, 1) / len(indices)
        self.optimizer.update(
            self.network.gradients(observations, hidden, output_gradient)
        )
        if self.optimizer.steps % TARGET_INTERVAL == 0:
            for target, online in zip(self.target.parameters, self.network.parameters):
                np.copyto(target, online)


def generalized_advantages(rewards, values, finished, valid, next_values):
    """Bootstrap at the time limit and stop the trace when a car finishes."""
    advantages = np.zeros_like(values)
    trace = np.zeros_like(next_values)
    for step in range(len(values) - 1, -1, -1):
        continuing = ~finished[step]
        delta = (
            rewards[step] * REWARD_SCALE
            + DISCOUNT * next_values * continuing
            - values[step]
        )
        trace = (delta + DISCOUNT * GAE_LAMBDA * trace * continuing) * valid[step]
        advantages[step] = trace
        next_values = np.where(valid[step], values[step], next_values)
    return advantages


def ppo_gradient(output, actions, old_log_probs, advantages, returns):
    log_probs = log_probabilities(output[:, :N_ACTIONS])
    probabilities = np.exp(log_probs)
    rows = np.arange(len(actions))
    ratios = np.exp(log_probs[rows, actions] - old_log_probs)
    clipped = ((ratios > 1 + CLIP_RANGE) & (advantages > 0)) | (
        (ratios < 1 - CLIP_RANGE) & (advantages < 0)
    )
    scales = np.where(clipped, 0, -ratios * advantages) / len(actions)
    policy_gradient = -scales[:, None] * probabilities
    policy_gradient[rows, actions] += scales
    mean_log_prob = (probabilities * log_probs).sum(axis=1, keepdims=True)
    policy_gradient += (
        ENTROPY_COEFFICIENT * probabilities * (log_probs - mean_log_prob) / len(actions)
    )
    value_gradient = VALUE_COEFFICIENT * (output[:, N_ACTIONS] - returns) / len(actions)
    return np.column_stack((policy_gradient, value_gradient))


class PpoTrainer:
    def __init__(self, rng):
        self.rng = rng
        self.network = Network.initialize("ppo", rng)
        # Explore while moving from the first rollout. Steering starts unbiased.
        self.network.output_bias[:N_ACTIONS] = np.repeat([-1.5, -1.0, 1.5], 3)
        self.optimizer = Adam(self.network, learning_rate=0.0003)

    def episodes(self, environment, _progress):
        count = len(environment.active)
        shape = (MAX_STEPS, count)
        observations = np.zeros((*shape, OBSERVATION_SIZE), dtype=np.float32)
        actions = np.zeros(shape, dtype=np.int64)
        log_probs = np.zeros(shape, dtype=np.float32)
        rewards = np.zeros(shape, dtype=np.float32)
        values = np.zeros(shape, dtype=np.float32)
        finished = np.zeros(shape, dtype=bool)
        valid = np.zeros(shape, dtype=bool)

        for step in range(MAX_STEPS):
            active = environment.active
            if not len(active):
                break
            current = environment.observations[active]
            output, _ = self.network.forward(current)
            policy = log_probabilities(output[:, :N_ACTIONS])
            cumulative = np.exp(policy).cumsum(axis=1)
            sampled = (self.rng.random((len(active), 1)) >= cumulative).sum(axis=1)
            sampled = np.minimum(sampled, N_ACTIONS - 1)
            _, step_rewards, completed = environment.step(sampled)

            observations[step, active] = current
            actions[step, active] = sampled
            log_probs[step, active] = policy[np.arange(len(active)), sampled]
            rewards[step, active] = step_rewards
            values[step, active] = output[:, N_ACTIONS]
            finished[step, active] = completed
            valid[step, active] = True

        bootstrap = np.zeros(count, dtype=np.float32)
        tail = environment.active
        if len(tail):
            output, _ = self.network.forward(environment.observations[tail])
            bootstrap[tail] = output[:, N_ACTIONS]
        advantages = generalized_advantages(
            rewards, values, finished, valid, bootstrap
        )[valid]
        returns = advantages + values[valid]
        advantages = (advantages - advantages.mean()) / max(advantages.std(), 1e-8)
        self.update(
            observations[valid], actions[valid], log_probs[valid], advantages, returns
        )

    def update(self, observations, actions, old_log_probs, advantages, returns):
        for _ in range(PPO_EPOCHS):
            order = self.rng.permutation(len(actions))
            for start in range(0, len(order), MINIBATCH_SIZE):
                batch = order[start : start + MINIBATCH_SIZE]
                inputs = observations[batch]
                output, hidden = self.network.forward(inputs)
                gradient = ppo_gradient(
                    output,
                    actions[batch],
                    old_log_probs[batch],
                    advantages[batch],
                    returns[batch],
                )
                self.optimizer.update(self.network.gradients(inputs, hidden, gradient))


def trainer_arrays(trainer):
    arrays = dict(vars(trainer.network))
    arrays['adam_steps'] = np.array(trainer.optimizer.steps)
    for index, (first, second) in enumerate(zip(trainer.optimizer.first_moments, trainer.optimizer.second_moments)):
        arrays[f'adam_m_{index}'] = first
        arrays[f'adam_v_{index}'] = second
    if isinstance(trainer, DqnTrainer):
        arrays.update({f'target_{key}': value for key, value in vars(trainer.target).items()})
        arrays['transitions'] = np.array(trainer.transitions)
        arrays['replay_cursor'] = np.array(trainer.replay.cursor)
        arrays['replay_size'] = np.array(trainer.replay.size)
        for key in ('observations', 'next_observations', 'actions', 'rewards', 'finished'):
            arrays[f'replay_{key}'] = getattr(trainer.replay, key)[:trainer.replay.size]
    return arrays


def restore_trainer(trainer, arrays, metadata):
    for key, value in vars(trainer.network).items():
        np.copyto(value, arrays[key])
    if not metadata.get('trainerState'):
        # Legacy policy: warm start, not a full optimizer resume.
        if isinstance(trainer, DqnTrainer):
            for target, online in zip(trainer.target.parameters, trainer.network.parameters):
                np.copyto(target, online)
        return
    trainer.rng.bit_generator.state = metadata['rngState']
    trainer.optimizer.steps = int(arrays['adam_steps'])
    for i, (first, second) in enumerate(zip(trainer.optimizer.first_moments, trainer.optimizer.second_moments)):
        np.copyto(first, arrays[f'adam_m_{i}'])
        np.copyto(second, arrays[f'adam_v_{i}'])
    if isinstance(trainer, DqnTrainer):
        for key, value in vars(trainer.target).items():
            np.copyto(value, arrays[f'target_{key}'])
        trainer.transitions = int(arrays['transitions'])
        trainer.replay.cursor = int(arrays['replay_cursor'])
        trainer.replay.size = int(arrays['replay_size'])
        for key in ('observations', 'next_observations', 'actions', 'rewards', 'finished'):
            getattr(trainer.replay, key)[:trainer.replay.size] = arrays[f'replay_{key}']


def train_neural(name, tracks, episodes, seed, batch_size, record,
                 start_episode=0, restored=None, checkpoint=None, milestones=()):
    rng = np.random.default_rng(seed)
    trainer = DqnTrainer(rng) if name == "dqn" else PpoTrainer(rng)
    if restored is not None:
        restore_trainer(trainer, *restored)
    if checkpoint:
        checkpoint(start_episode, trainer_arrays(trainer), {'updates': trainer.optimizer.steps,
                   'rngState': rng.bit_generator.state})
    start = start_episode
    while start < episodes:
        end = min(start + batch_size, episodes, next((m for m in milestones if m > start), episodes))
        laps = []
        for group in range(start, end, ENVIRONMENTS):
            environment = DrivingBatch(tracks, min(ENVIRONMENTS, end - group), rng)
            trainer.episodes(environment, group / episodes)
            laps.append(environment.summary())
        reward, collisions, completed = np.concatenate(laps).T
        record(end, reward, collisions, completed)
        if checkpoint and end in milestones:
            checkpoint(end, trainer_arrays(trainer), {'updates': trainer.optimizer.steps,
                       'rngState': rng.bit_generator.state})
        start = end
    return trainer.network, trainer.optimizer.steps
