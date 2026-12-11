import math

import numpy as np
from numba import njit

from .track import HALF_WIDTH

DT = 0.16
MAX_SPEED = 132.0
MAX_STEPS = 400

# The action order and state dimensions are part of the saved Q-table format.
ACTIONS = np.array(
    [(throttle, steer) for throttle in (-1, 0, 1) for steer in (-1, 0, 1)],
    dtype=np.float64,
)
ACTION_NAMES = [
    "Brake left",
    "Brake",
    "Brake right",
    "Coast left",
    "Coast",
    "Coast right",
    "Gas left",
    "Gas",
    "Gas right",
]
N_ACTIONS = len(ACTIONS)

FEATURES = [
    "Lateral offset",
    "Heading error",
    "Speed",
    "Slip angle",
    "Current bend",
    "Upcoming bend",
    "Grip",
]
DIMS = (5, 7, 5, 3, 5, 5, 3)
N_STATES = math.prod(DIMS)


@njit(cache=True)
def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


@njit(cache=True)
def clamp(value, lower, upper):
    return min(upper, max(lower, value))


@njit(cache=True)
def curv_at(distance, curvature, ds):
    """Interpolate between curvature samples on a closed track."""
    sample = (distance / ds) % len(curvature)
    index = int(sample)
    fraction = sample - index
    next_index = (index + 1) % len(curvature)
    return curvature[index] * (1 - fraction) + curvature[next_index] * fraction


@njit(cache=True)
def upcoming_curvature(distance, speed, curvature, ds):
    return curv_at(distance + 18 + speed * 0.43, curvature, ds)


@njit(cache=True)
def bend_bin(curvature):
    if curvature < -0.009:
        return 0
    if curvature < -0.0025:
        return 1
    if curvature < 0.003:
        return 2
    if curvature < 0.010:
        return 3
    return 4


@njit(cache=True)
def features(car, curvature, ds, grip):
    distance, offset, heading, speed, slip, _, _ = car
    offset_bin = int(clamp(math.floor((offset + 25) / 10), 0, 4))
    heading_bin = int(clamp(math.floor((heading + 0.70) / 0.20), 0, 6))
    speed_bin = int(clamp(math.floor(speed / 27), 0, 4))
    slip_bin = 0 if slip < -0.055 else 2 if slip > 0.055 else 1
    grip_bin = 0 if grip < 0.6 else 1 if grip < 0.85 else 2
    return (
        offset_bin,
        heading_bin,
        speed_bin,
        slip_bin,
        bend_bin(curv_at(distance, curvature, ds)),
        bend_bin(upcoming_curvature(distance, speed, curvature, ds)),
        grip_bin,
    )


@njit(cache=True)
def encode_state(bins):
    """Flatten the feature bins into a row index for the Q-table."""
    index = 0
    for axis in range(len(DIMS)):
        index = index * DIMS[axis] + bins[axis]
    return index


@njit(cache=True)
def state_id(car, curvature, ds, grip):
    return encode_state(features(car, curvature, ds, grip))


@njit(cache=True)
def initial(offset=0.0, heading=0.0, speed=0.0):
    """Return (distance, offset, heading, speed, slip, collisions, offroad steps)."""
    return (0.0, offset, heading, speed, 0.0, 0.0, 0.0)


@njit(cache=True)
def advance(car, action, curvature, ds, grip):
    """Advance one step in track coordinates and return state, reward and finish."""
    distance, offset, heading, speed, slip, collisions, offroad_steps = car
    throttle, steer = ACTIONS[action]

    # Update speed and direction using the surface under the car.
    offroad = abs(offset) > HALF_WIDTH
    local_grip = grip * (0.58 if offroad else 1.0)
    acceleration = 42 * max(throttle, 0)
    braking = 79 * max(-throttle, 0)
    drag = 0.095 * speed + 0.0011 * speed * speed
    offroad_drag = 24 if offroad else 0
    speed = clamp(
        speed + DT * (acceleration - braking - drag - offroad_drag), 0, MAX_SPEED
    )
    yaw = (
        steer
        * (1.65 * local_grip)
        * min(speed / 19, 1.0)
        * (1 - 0.25 * speed / MAX_SPEED)
    )
    slip = clamp(slip + DT * (-yaw - slip * (2.8 * local_grip + 0.6)), -0.66, 0.66)
    heading = wrap(heading + yaw * DT)

    # Project velocity along and across the centerline, then rotate the local
    # heading into the reference frame at the new position.
    bend = curv_at(distance, curvature, ds)
    progress = DT * speed * math.cos(heading + slip) / max(0.48, 1 - bend * offset)
    lateral_move = DT * speed * math.sin(heading + slip)
    next_distance = distance + progress
    next_offset = offset + lateral_move
    midpoint_bend = curv_at(distance + progress * 0.5, curvature, ds)
    next_heading = wrap(heading - midpoint_bend * progress)

    hit_barrier = abs(next_offset) > HALF_WIDTH + 8
    if hit_barrier:
        collisions += 1
        next_offset = math.copysign(HALF_WIDTH + 5, next_offset)
        speed *= 0.30
        next_heading *= 0.50
        slip = 0.0

    offroad = abs(next_offset) > HALF_WIDTH
    if offroad:
        offroad_steps += 1
    reward = (
        progress * 0.14
        - 0.32
        - (1.35 if offroad else 0.0)
        - (9.0 if hit_barrier else 0.0)
        - 0.12 * (next_offset / HALF_WIDTH) ** 2
    )
    finished = next_distance >= len(curvature) * ds
    if finished:
        reward += 30.0

    next_car = (
        next_distance,
        next_offset,
        next_heading,
        speed,
        slip,
        collisions,
        offroad_steps,
    )
    return next_car, reward, finished


@njit(cache=True)
def lane_steer(offset, heading, speed, slip, bend):
    desired = clamp(
        bend * speed * 0.75 - 0.032 * offset - 1.8 * (heading + slip * 0.65), -1.0, 1.0
    )
    return -1 if desired < -0.21 else 1 if desired > 0.21 else 0


@njit(cache=True)
def heuristic(car, curvature, ds, grip):
    distance, offset, heading, speed, slip, _, _ = car
    bend = curv_at(distance + 12, curvature, ds)
    steer = lane_steer(offset, heading, speed, slip, bend)
    target_speed = clamp(
        math.sqrt(48 * grip / max(abs(bend), 0.003)), 35, MAX_SPEED * 0.91
    )
    if abs(offset) > HALF_WIDTH * 0.72 or abs(heading + slip) > 0.48:
        target_speed = min(target_speed, 38.0)
    throttle = -1 if speed > target_speed + 6 else 1 if speed < target_speed - 3 else 0
    return (throttle + 1) * 3 + steer + 1


@njit(cache=True)
def scripted_policy(car, curvature, ds, grip):
    distance, offset, heading, speed, slip, _, _ = car
    bend = curv_at(distance + speed * 0.18, curvature, ds)
    desired = bend * speed * 0.75 - 0.046 * offset - 2.1 * (heading + slip * 0.85)
    steer = -1 if desired < -0.19 else 1 if desired > 0.19 else 0

    # Work backward from the safe speed at each sampled bend using braking distance.
    target_speed = MAX_SPEED
    for lookahead in range(0, 85, 10):
        upcoming_bend = abs(curv_at(distance + lookahead, curvature, ds))
        safe_speed = math.sqrt(75 * grip / max(upcoming_bend, 0.002))
        speed_limit = math.sqrt(safe_speed * safe_speed + 2 * 55 * lookahead)
        target_speed = min(target_speed, speed_limit)

    if abs(offset) > HALF_WIDTH * 0.8 or abs(heading + slip) > 0.45:
        target_speed = min(target_speed, 42.0)
    throttle = -1 if speed > target_speed + 4 else 1 if speed < target_speed - 3 else 0
    return (throttle + 1) * 3 + steer + 1


@njit(cache=True)
def greedy_policy(car, curvature, ds, grip):
    """Follow the lane at full throttle."""
    distance, offset, heading, speed, slip, _, _ = car
    bend = curv_at(distance + 12, curvature, ds)
    steer = lane_steer(offset, heading, speed, slip, bend)
    return 7 + steer
