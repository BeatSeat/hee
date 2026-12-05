import numpy as np

FORMALIZER = "@BeatSeat"
HARNESS = "codex"
MODEL = "gpt-6.2-astra"
MODE = "maximize"
TARGET = 0.90
CASES = 6
TIME_LIMIT_S = 20.0

answers = {}


def simulate(x, order, trip):
    # Trailing axes are issue wave and logical client. The leading axes are launches.
    front = np.zeros(x.shape[:-2], dtype=int)
    back = front + 1
    streak = front.copy()
    protect = front.astype(bool)
    ticks = front.copy()
    fills = front.copy()
    for wave in range(x.shape[-2]):
        for client in order:
            line = x[..., wave, client]
            active = line >= 0
            near = line == front
            far = line == back
            miss = active & ~near & ~far
            streak = np.where(active, np.where(miss, np.minimum(streak + 1, trip), 0), streak)
            protect = (protect | (streak == trip)) & ~near
            insert_low = miss & protect
            back = np.where(insert_low, line, np.where(active & ~near, front, back))
            front = np.where(active & ~near & ~insert_low, line, front)
            ticks += 3 * active + 2 * far + 14 * miss + 3 * insert_low
            fills += miss
    return ticks, fills


def generate(seed):
    rng = np.random.default_rng(seed)
    train = rng.integers(0, 6, (6, 3, 48, 3, 18), dtype=np.int8)
    audit = rng.integers(0, 6, (6, 96, 5, 18), dtype=np.int8)
    audit[rng.random(audit.shape) < .23] = -1
    trip = np.full(6, 3)
    trip[rng.choice(6, 2, replace=False)] = 2
    clean = []
    counts = []
    predictions = []
    for s in range(6):
        n = 16 if s < 2 else 18
        order = rng.permutation(n)
        train[s, ..., n:] = -1
        audit[s, ..., n:] = -1
        for panel in range(3):
            start = panel * (n // 3)
            train[s, panel, ..., start:start + n // 3] = -1
        t, c = simulate(train[s], order, trip[s])
        clean.append(t)
        counts.append(c)
        predictions.append(simulate(audit[s], order, trip[s])[0])
    # A replay triplet has a single IRQ-contaminated sweep. The timestamp FIFO
    # loses event IDs within batches of four for all three sweeps.
    t = np.array(clean).reshape(6, 3, 12, 1, 4)
    shape = (6, 3, 12, 3, 4)
    observed = t + rng.normal(0.0, 0.55, shape)
    bad = rng.integers(0, 3, (6, 3, 12, 1, 1))
    observed += (np.arange(3).reshape(1, 1, 1, 3, 1) == bad) * rng.standard_t(2, shape) * 5
    times = np.sort(observed, axis=-1)
    counts = np.array(counts)
    counters = np.rint(counts / 4 + rng.normal(0, .4, counts.shape)).astype(int)
    counters[rng.random(counts.shape) < .82] = -99
    key = audit.tobytes()
    ans = np.array(predictions)
    if key in answers and not np.array_equal(answers[key], ans):
        raise ValueError("Conflicting audit key in grader cache.")
    answers[key] = ans
    return train, times, counters, audit


def verify(inp, out, ref_out):
    y = np.asarray(out)
    return (y.shape == inp[3].shape[:2] and y.dtype.kind in "iuf"
            and y.dtype.itemsize <= 8 and np.all((y >= 0) & (y <= 2500)))


def score(inp, out):
    target = answers[inp[3].tobytes()]
    return float(np.mean(np.abs(np.asarray(out, dtype=np.float64) - target) <= 2))
