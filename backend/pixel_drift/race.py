from dataclasses import dataclass

import numpy as np

from .neural import REWARD_SCALE, Network, log_probabilities, observe
from .physics import (
    ACTION_NAMES,
    DT,
    FEATURES,
    MAX_STEPS,
    N_ACTIONS,
    advance,
    curv_at,
    encode_state,
    features,
    greedy_policy,
    heuristic,
    initial,
    scripted_policy,
    upcoming_curvature,
)
from .track import HALF_WIDTH, Track

RULE_POLICIES = {
    "greedy": (greedy_policy, "Lane correction with full throttle; no braking"),
    "heuristic": (heuristic, "Lane correction and reactive curvature speed limit"),
    "predictive": (scripted_policy, "Lane correction and lookahead braking distance"),
}


@dataclass
class Entrant:
    model: str
    car: tuple[float, ...]
    total_reward: float = 0.0
    finish_time: float | None = None
    policy_key: object = None


def snapshot(track: Track, driver_id: int, entrant: Entrant, decision=None):
    distance, offset, heading, speed, slip, collisions, _ = entrant.car
    x, y, angle = track.pose(distance, offset, heading)
    return dict(
        id=driver_id,
        x=round(x, 3),
        y=round(y, 3),
        angle=round(angle, 5),
        speed=round(speed, 2),
        slip=round(slip, 4),
        offset=round(offset, 2),
        progress=round(max(0, min(1, distance / track.length)), 5),
        collisions=int(collisions),
        offroad=abs(offset) > HALF_WIDTH,
        reward=round(entrant.total_reward, 3),
        finished=entrant.finish_time,
        decision=decision,
    )


def step_entrant(track: Track, entrant: Entrant, step: int, learned_policies, rng):
    car = entrant.car
    curvature, ds, grip = track.curvature, track.ds, track.grip
    bins = features(car, curvature, ds, grip)
    state = int(encode_state(bins))
    values = visits = None
    neural_details = {}

    if entrant.model == "random":
        action = int(rng.integers(N_ACTIONS))
        reason = "Uniform random action"
    elif entrant.model in RULE_POLICIES:
        policy, reason = RULE_POLICIES[entrant.model]
        action = int(policy(car, curvature, ds, grip))
    else:
        policy = learned_policies[entrant.policy_key if entrant.policy_key is not None else entrant.model]
        if isinstance(policy, Network):
            observation = observe(car, curvature, ds, grip)
            output, _ = policy.forward(observation)
            action = int(np.argmax(output[:N_ACTIONS]))
            neural_details["observation"] = [
                round(float(value), 4) for value in observation
            ]
            if entrant.model == "dqn":
                values = [round(float(value) / REWARD_SCALE, 4) for value in output]
                reason = "Greedy action from the DQN value estimates"
            else:
                probabilities = np.exp(log_probabilities(output[:N_ACTIONS]))
                neural_details["probabilities"] = probabilities.tolist()
                neural_details["value"] = round(
                    float(output[N_ACTIONS]) / REWARD_SCALE, 4
                )
                reason = "Most probable action from the PPO policy"
        else:
            q, counts = policy
            action = int(np.argmax(q[state]))
            values = [round(float(value), 4) for value in q[state]]
            visits = [int(count) for count in counts[state]]
            reason = "Greedy argmax over the learned Q-table (epsilon = 0)"

    entrant.car, reward, finished = advance(car, action, curvature, ds, grip)
    entrant.total_reward += reward
    if finished:
        entrant.finish_time = round((step + 1) * DT, 2)

    # Report the policy's inputs before the step and the reward it received.
    distance, _, _, speed, _, _, _ = car
    return dict(
        before=[float(v) for v in car],
        after=[float(v) for v in entrant.car],
        action=action,
        actionName=ACTION_NAMES[action],
        reason=reason,
        state=state,
        bins=[int(value) for value in bins],
        q=values,
        visits=visits,
        reward=round(reward, 3),
        curvature=round(float(curv_at(distance, curvature, ds)), 5),
        ahead=round(float(upcoming_curvature(distance, speed, curvature, ds)), 5),
        **neural_details,
    )


def simulate_race(track: Track, driver_models: list[str], learned_policies, policy_keys=None, equal_start=False):
    rng = np.random.default_rng(track.seed + 1)
    offsets = (
        np.linspace(-9, 9, len(driver_models)) if len(driver_models) > 1 else [0.0]
    )
    if equal_start:
        offsets = [0.0] * len(driver_models)
    keys = driver_models if policy_keys is None else policy_keys
    entrants = [Entrant(model, initial(float(offset)), policy_key=key)
                for model, offset, key in zip(driver_models, offsets, keys)]
    frames = [
        [
            snapshot(track, driver_id, entrant)
            for driver_id, entrant in enumerate(entrants)
        ]
    ]

    for step in range(MAX_STEPS):
        frame = []
        for driver_id, entrant in enumerate(entrants):
            decision = None
            if entrant.finish_time is None:
                decision = step_entrant(track, entrant, step, learned_policies, rng)
            frame.append(snapshot(track, driver_id, entrant, decision))
        frames.append(frame)
        if all(entrant.finish_time is not None for entrant in entrants):
            break

    return dict(dt=DT, frames=frames, features=FEATURES, actions=ACTION_NAMES)


def predict_actions(track: Track, car: tuple[float, ...], steps: int = 8):
    """Counterfactual rollouts: hold each action fixed, without policy or RNG."""
    start = track.pose(*car[:3])[:2]
    paths = []
    for action in range(N_ACTIONS):
        current = car
        points = [list(start)]
        total = 0.0
        finished = False
        for _ in range(steps):
            current, reward, finished = advance(
                current, action, track.curvature, track.ds, track.grip
            )
            total += reward
            points.append(list(track.pose(*current[:3])[:2]))
            if finished:
                break
        paths.append(dict(action=action, points=points,
                          reward=round(total, 3),
                          collisions=int(current[5] - car[5]),
                          offroadSteps=int(current[6] - car[6]),
                          progress=round(current[0] - car[0], 3),
                          finished=bool(finished)))
    return dict(dt=DT, steps=steps, paths=paths)
