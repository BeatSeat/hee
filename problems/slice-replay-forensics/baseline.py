import numpy as np


def features(x):
    active = (x >= 0).sum(axis=(-2, -1))
    counts = np.stack([(x == a).sum(axis=(-2, -1)) for a in range(6)], axis=-1)
    scale = np.maximum(active, 1)
    repeat = (counts * (counts - 1)).sum(axis=-1) / scale
    return np.column_stack((active, repeat, counts[:, 0], counts[:, 1]))


def solve(inp):
    train, times, counters, audit = inp
    result = []
    for x, t, q in zip(train, times, audit):
        rows = x.reshape(-1, 3, x.shape[-1])
        means = np.median(t, axis=-2).mean(axis=-1).ravel()
        design = features(rows).reshape(-1, 4, 4).mean(axis=1)
        beta = np.linalg.lstsq(design, means, rcond=None)[0]
        result.append(features(q) @ beta)
    return np.clip(result, 0, 2500)
