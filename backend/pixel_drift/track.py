from dataclasses import dataclass
import numpy as np

SURFACES = {"dry": 1.0, "wet": 0.72, "ice": 0.48}
HALF_WIDTH = 24.0
MIN_TURN_RADIUS = 64.0
MIN_STRAIGHT = 12.0
TRANSITION_HALF_LENGTH = 28.0
MIN_CENTERLINE_GAP = 80.0
LOCAL_ARC_LENGTH = 135.0
VARIATION_ATTEMPTS = 80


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
            "seed": self.seed, "surface": self.surface, "grip": self.grip,
            "length": self.length, "halfWidth": HALF_WIDTH,
            "points": self.points.round(3).tolist(), "ds": self.ds,
            "headings": self.headings.round(5).tolist(),
        }

    def pose(self, s, e, h):
        sample = (s % self.length) / self.ds
        index = int(sample)
        next_index = (index + 1) % len(self.points)
        fraction = sample - index
        point = self.points[index] * (1 - fraction) + self.points[next_index] * fraction
        heading_change = self.headings[next_index] - self.headings[index]
        tangent = self.headings[index] + fraction * np.arctan2(
            np.sin(heading_change), np.cos(heading_change)
        )
        return (float(point[0] - np.sin(tangent) * e),
                float(point[1] + np.cos(tangent) * e), float(tangent + h))


def _boundary(cells):
    """Return a single simple boundary of the union of unit grid cells."""
    edges = set()
    for x, y in cells:
        corners = ((x, y), (x+1, y), (x+1, y+1), (x, y+1))
        for a, b in zip(corners, corners[1:] + corners[:1]):
            if (b, a) in edges:
                edges.remove((b, a))
            else:
                edges.add((a, b))
    successors = {}
    for a, b in edges:
        if a in successors:  # diagonal pinch / non-simple boundary
            return None
        successors[a] = b
    start = min(successors)
    loop = [start]
    cur = successors[start]
    while cur != start:
        if cur not in successors or len(loop) >= len(edges):
            return None
        loop.append(cur)
        cur = successors[cur]
    if len(loop) != len(edges):  # hole or disconnected boundary
        return None
    points = np.asarray(loop, dtype=float)
    prev = points - np.roll(points, 1, axis=0)
    nxt = np.roll(points, -1, axis=0) - points
    return points[(prev[:, 0]*nxt[:, 1] - prev[:, 1]*nxt[:, 0]) != 0]


def _random_polygon(rng):
    """Grow a new connected grid shape; its outline is the control polygon."""
    cells = {(0, 0), (1, 0), (0, 1), (1, 1)}
    target = int(rng.integers(6, 12))
    for _ in range(target - len(cells)):
        frontier = sorted({(x+dx, y+dy) for x, y in cells
                           for dx, dy in ((1,0), (-1,0), (0,1), (0,-1))} - cells)
        for index in rng.permutation(len(frontier)):
            candidate = cells | {frontier[index]}
            if _boundary(candidate) is not None:
                cells = candidate
                break
    vertices = _boundary(cells)
    if vertices is None or len(vertices) < 6:
        return None
    # Different grid intervals yield different lengths of straights and hairpins.
    vertices -= vertices.min(axis=0)
    for axis in range(2):
        grid = np.r_[0., np.cumsum(rng.uniform(185., 235., int(vertices[:, axis].max())))]
        vertices[:, axis] = grid[vertices[:, axis].astype(int)]
    vertices -= vertices.mean(axis=0)
    # Shear + independent jitter break the rigid grid geometry.
    shear = np.array([[1., rng.uniform(-.23, .23)], [rng.uniform(-.23, .23), 1.]])
    vertices = vertices @ shear + rng.uniform(-21., 21., vertices.shape)
    # Occasionally bevel a corner to create angled straight sections and softer bends.
    n = len(vertices)
    selected = set()
    for i in rng.permutation(n):
        if len(selected) >= 3:
            break
        if (i-1)%n in selected or (i+1)%n in selected or rng.random() > .22:
            continue
        a, b, c = vertices[(i-1)%n], vertices[i], vertices[(i+1)%n]
        if min(np.linalg.norm(b-a), np.linalg.norm(c-b)) > 190:
            selected.add(int(i))
    out = []
    for i, b in enumerate(vertices):
        if i not in selected:
            out.append(b)
            continue
        a, c = vertices[(i-1)%n], vertices[(i+1)%n]
        u, v = a-b, c-b
        trim = min(np.linalg.norm(u), np.linalg.norm(v)) * rng.uniform(.29, .38)
        out.extend((b + u/np.linalg.norm(u)*trim, b + v/np.linalg.norm(v)*trim))
    return np.asarray(out)


def _round_corners(vertices, preferred_radii):
    edges = np.roll(vertices, -1, axis=0) - vertices
    lengths = np.linalg.norm(edges, axis=1)
    outgoing = edges / lengths[:, None]
    incoming = np.roll(outgoing, 1, axis=0)
    cross = incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0]
    dot = (incoming * outgoing).sum(axis=1)
    turns = np.arctan2(cross, dot)
    tangent_factors = np.tan(np.abs(turns) / 2)
    minimum_trims = MIN_TURN_RADIUS * tangent_factors
    spare = lengths - minimum_trims - np.roll(minimum_trims, -1) - MIN_STRAIGHT
    if np.any(spare < 0):
        return None
    extra_trim = np.minimum(np.roll(spare, 1), spare) / 2
    trims = np.minimum(preferred_radii * tangent_factors, minimum_trims + extra_trim)
    entries = vertices - trims[:, None] * incoming
    exits = vertices + trims[:, None] * outgoing
    straight_lengths = lengths - trims - np.roll(trims, -1)
    start_edge = int(np.argmax(straight_lengths))
    start = (exits[start_edge] + entries[(start_edge + 1) % len(vertices)]) / 2
    pieces = [start[None, :]]
    for step in range(1, len(vertices) + 1):
        index = (start_edge + step) % len(vertices)
        turn = turns[index]
        if abs(turn) < 1e-10:
            pieces.append(vertices[index][None, :])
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
    closed = np.vstack((centerline, centerline[0]))
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    sample_count = max(100, int(distances[-1] / 3.5))
    ds = distances[-1] / sample_count
    samples = np.arange(sample_count) * ds
    points = np.column_stack((np.interp(samples, distances, closed[:, 0]),
                              np.interp(samples, distances, closed[:, 1])))
    return points, ds


def _smooth_transitions(points, ds):
    steps = round(TRANSITION_HALF_LENGTH / ds)
    weights = np.hanning(2 * steps + 1)
    weights /= weights.sum()
    padded = np.pad(points, ((steps, steps), (0, 0)), mode="wrap")
    softened = np.column_stack([np.convolve(padded[:, axis], weights, mode="valid") for axis in range(2)])
    return _sample_centerline(softened)


def _has_clearance(points, ds):
    local_steps = int(np.ceil(LOCAL_ARC_LENGTH / ds))
    left, right = np.triu_indices(len(points), k=local_steps)
    remote = right - left <= len(points) - local_steps
    separation = points[left[remote]] - points[right[remote]]
    squared_distance = np.einsum("ij,ij->i", separation, separation)
    return np.all(squared_distance >= MIN_CENTERLINE_GAP**2)


def _geometry(points, ds):
    tangent = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    headings = np.arctan2(tangent[:, 1], tangent[:, 0])
    heading_change = np.roll(headings, -1) - np.roll(headings, 1)
    raw = np.arctan2(np.sin(heading_change), np.cos(heading_change)) / (2 * ds)
    curvature = sum(np.roll(raw, shift) for shift in range(-2, 3)) / 5
    return headings, curvature


def _generate_points(rng):
    for _ in range(VARIATION_ATTEMPTS):
        vertices = _random_polygon(rng)
        if vertices is None:
            continue
        radii = rng.uniform(MIN_TURN_RADIUS, 106., len(vertices))
        centerline = _round_corners(vertices, radii)
        if centerline is None:
            continue
        points, ds = _sample_centerline(centerline)
        points, ds = _smooth_transitions(points, ds)
        length = len(points) * ds
        if not 1400 <= length <= 3000:
            continue
        _, k = _geometry(points, ds)
        # Check sampled curvature too, since smoothing/resampling can alter radii.
        if np.max(np.abs(k)) > 1.05 / MIN_TURN_RADIUS:
            continue
        if not _has_clearance(points, ds):
            continue
        angle = rng.uniform(-np.pi, np.pi)
        rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        points -= (points.max(axis=0) + points.min(axis=0)) / 2
        if rng.random() < .5:
            points = np.concatenate((points[:1], points[:0:-1]))
        return points @ rotation, ds
    raise RuntimeError("Unable to generate a valid track for this seed")


def generate(seed, surface="dry"):
    if surface not in SURFACES:
        raise ValueError("Unknown surface")
    points, ds = _generate_points(np.random.default_rng(seed))
    headings, curvature = _geometry(points, ds)
    return Track(seed, surface, points, headings, curvature, ds)
