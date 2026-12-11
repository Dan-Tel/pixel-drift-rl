from dataclasses import dataclass

import numpy as np

SURFACES = {"dry": 1.0, "wet": 0.72, "ice": 0.48}
HALF_WIDTH = 24.0

MIN_TURN_RADIUS = 64.0
MIN_STRAIGHT = 12.0
TRANSITION_HALF_LENGTH = 64.0
# The canvas draws a 74 m verge. Leave room for it on both sides of nearby straights.
MIN_CENTERLINE_GAP = 80.0
LOCAL_ARC_LENGTH = 135.0
VARIATION_ATTEMPTS = 8

# Each layout is a loop of control points in driving order.
LAYOUTS = (
    # Long straights with a chicane on the far side.
    (
        (-260, 145),
        (-260, -115),
        (-125, -165),
        (-35, -65),
        (75, -65),
        (165, -165),
        (265, -115),
        (260, 145),
        (95, 185),
        (-135, 185),
    ),
    # A sweeping corner at one end and an S-shaped section at the other.
    (
        (-270, 145),
        (-270, -115),
        (-95, -175),
        (165, -175),
        (270, -105),
        (260, 130),
        (130, 185),
        (35, 95),
        (-85, 95),
        (-170, 185),
    ),
    # An infield detour with corners in both directions.
    (
        (-290, 55),
        (-255, -140),
        (-100, -200),
        (90, -195),
        (250, -130),
        (300, -10),
        (255, 190),
        (80, 190),
        (85, 25),
        (-55, 25),
        (-165, 190),
        (-270, 160),
    ),
    # Two long straights leading into a tight turnaround.
    (
        (-300, 120),
        (-235, -155),
        (320, -130),
        (65, 115),
        (-170, 195),
    ),
)


@dataclass
class Track:
    seed: int
    surface: str
    points: np.ndarray
    headings: np.ndarray
    curvature: np.ndarray
    ds: float

    @property
    def length(self):
        return len(self.points) * self.ds

    @property
    def grip(self):
        return SURFACES[self.surface]

    def payload(self):
        return {
            "seed": self.seed,
            "surface": self.surface,
            "grip": self.grip,
            "length": self.length,
            "halfWidth": HALF_WIDTH,
            "points": self.points.round(3).tolist(),
            "ds": self.ds,
            "headings": self.headings.round(5).tolist(),
        }

    def pose(self, s, e, h):
        """Convert distance, lateral offset and relative heading to a world pose."""
        sample = (s % self.length) / self.ds
        index = int(sample)
        next_index = (index + 1) % len(self.points)
        fraction = sample - index
        point = self.points[index] * (1 - fraction) + self.points[next_index] * fraction
        heading_change = self.headings[next_index] - self.headings[index]
        tangent = self.headings[index] + fraction * np.arctan2(
            np.sin(heading_change), np.cos(heading_change)
        )
        return (
            float(point[0] - np.sin(tangent) * e),
            float(point[1] + np.cos(tangent) * e),
            float(tangent + h),
        )


def _round_corners(vertices, preferred_radii):
    """Join the straight segments with tangent circular arcs."""
    edges = np.roll(vertices, -1, axis=0) - vertices
    lengths = np.linalg.norm(edges, axis=1)
    outgoing = edges / lengths[:, None]
    incoming = np.roll(outgoing, 1, axis=0)
    cross = incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0]
    dot = (incoming * outgoing).sum(axis=1)
    turns = np.arctan2(cross, dot)
    tangent_factors = np.tan(np.abs(turns) / 2)

    # Reserve room for the minimum radius at both ends of every straight.
    minimum_trims = MIN_TURN_RADIUS * tangent_factors
    spare = lengths - minimum_trims - np.roll(minimum_trims, -1) - MIN_STRAIGHT
    if np.any(spare < 0):
        return None
    extra_trim = np.minimum(np.roll(spare, 1), spare) / 2
    trims = np.minimum(preferred_radii * tangent_factors, minimum_trims + extra_trim)
    entries = vertices - trims[:, None] * incoming
    exits = vertices + trims[:, None] * outgoing

    # Put the starting grid in the middle of the longest uninterrupted straight.
    straight_lengths = lengths - trims - np.roll(trims, -1)
    start_edge = int(np.argmax(straight_lengths))
    start = (exits[start_edge] + entries[(start_edge + 1) % len(vertices)]) / 2
    pieces = [start[None, :]]
    for step in range(1, len(vertices) + 1):
        index = (start_edge + step) % len(vertices)
        turn = turns[index]
        if turn == 0:
            continue
        radius = trims[index] / tangent_factors[index]
        normal = np.array([-incoming[index, 1], incoming[index, 0]])
        center = entries[index] + np.sign(turn) * radius * normal
        entry_vector = entries[index] - center
        angle = np.arctan2(entry_vector[1], entry_vector[0])
        sample_count = max(2, int(np.ceil(radius * abs(turn) / 1.5)) + 1)
        angles = np.linspace(angle, angle + turn, sample_count)
        arc = center + radius * np.column_stack((np.cos(angles), np.sin(angles)))
        arc[0], arc[-1] = entries[index], exits[index]
        pieces.append(arc)
    return np.concatenate(pieces)


def _sample_centerline(centerline):
    """Resample at equal distances for the physics lookup distance / ds."""
    closed = np.vstack((centerline, centerline[0]))
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    sample_count = max(100, int(distances[-1] / 3.5))
    ds = distances[-1] / sample_count
    samples = np.arange(sample_count) * ds
    points = np.column_stack(
        (
            np.interp(samples, distances, closed[:, 0]),
            np.interp(samples, distances, closed[:, 1]),
        ),
    )
    return points, ds


def _smooth_transitions(points, ds):
    """Ease from straights into corners with a local average around the loop."""
    steps = round(TRANSITION_HALF_LENGTH / ds)
    weights = np.hanning(2 * steps + 1)
    weights /= weights.sum()
    padded = np.pad(points, ((steps, steps), (0, 0)), mode="wrap")
    softened = np.column_stack(
        [np.convolve(padded[:, axis], weights, mode="valid") for axis in range(2)]
    )
    return _sample_centerline(softened)


def _has_clearance(points, ds):
    # Nearby samples along the loop belong to the same stretch of road.
    local_steps = int(np.ceil(LOCAL_ARC_LENGTH / ds))
    left, right = np.triu_indices(len(points), k=local_steps)
    remote = right - left <= len(points) - local_steps
    separation = points[left[remote]] - points[right[remote]]
    squared_distance = np.einsum("ij,ij->i", separation, separation)
    return np.all(squared_distance >= MIN_CENTERLINE_GAP**2)


def _generate_points(rng):
    layout = np.array(LAYOUTS[int(rng.integers(len(LAYOUTS)))], dtype=float)
    angle = rng.uniform(-np.pi, np.pi)
    direction = rng.choice([-1, 1])
    rotation = np.array(
        [[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]
    )

    for attempt in range(VARIATION_ATTEMPTS + 1):
        if attempt < VARIATION_ATTEMPTS:
            scale = rng.uniform(0.94, 1.12, size=2)
            vertices = layout * scale + rng.uniform(-14, 14, size=layout.shape)
            radii = rng.uniform(MIN_TURN_RADIUS, 112, size=len(layout))
        else:
            # Each base layout is valid at the minimum radius.
            vertices = layout
            radii = np.full(len(layout), MIN_TURN_RADIUS)

        centerline = _round_corners(vertices, radii)
        if centerline is None:
            continue
        points, ds = _sample_centerline(centerline)
        points, ds = _smooth_transitions(points, ds)
        if _has_clearance(points, ds):
            points[:, 0] *= direction
            return points @ rotation, ds
    raise RuntimeError("The base track layout is invalid")


def generate(seed, surface="dry"):
    if surface not in SURFACES:
        raise ValueError("Unknown surface")
    points, ds = _generate_points(np.random.default_rng(seed))
    tangent = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    headings = np.arctan2(tangent[:, 1], tangent[:, 0])
    heading_change = np.roll(headings, -1) - np.roll(headings, 1)
    curvature = np.arctan2(np.sin(heading_change), np.cos(heading_change)) / (2 * ds)
    curvature = sum(np.roll(curvature, shift) for shift in range(-2, 3)) / 5
    return Track(seed, surface, points, headings, curvature, ds)
