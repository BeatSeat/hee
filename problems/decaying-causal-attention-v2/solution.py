import numpy as np

SOLVER = "@BeatSeat"
HARNESS = "codex"
MODEL = "gpt-6.2-astra"
REASONING_EFFORT = "ultra"
METHOD = "Exact quadratic moments built in dyadic channel groups, batched block prefix sums, and tile-local exponential rescaling of augmented values."


def apply_rotation(x, phase):
    d = x.shape[1]
    pairs = d // 2
    paired = np.ascontiguousarray(x[:, : 2 * pairs], dtype=np.float64).view(
        np.complex128
    )
    rotated = (paired * phase).view(np.float64)
    if d % 2:
        return np.concatenate((rotated, x[:, -1:]), axis=1)
    return rotated


def real_rotate(x, cs, sn):
    n, d = x.shape
    pairs = d // 2
    y = np.empty_like(x, dtype=np.float64)
    a = x[:, : 2 * pairs : 2]
    b = x[:, 1::2]
    y[:, : 2 * pairs : 2] = a * cs - b * sn
    y[:, 1::2] = a * sn + b * cs
    if d % 2:
        y[:, -1] = x[:, -1]
    return y


def features(x, is_query, work):
    blocks, width, d = x.shape
    m = 1 + d + d * (d + 1) // 2
    f = work[: m * blocks * width].reshape(m, blocks * width)
    xt = f[1 : 1 + d]
    f[0] = 1
    xt[:] = x.reshape(blocks * width, d).T
    t = blocks * width
    diag = f[1 + d : 1 + 2 * d]
    np.square(xt, out=diag)
    if is_query:
        diag *= 0.5
    # Each pair first meets across the midpoint of one dyadic group.
    j = 1 + 2 * d
    size = 1
    while size < d:
        pieces = d // (2 * size)
        stop = j + pieces * size * size
        if pieces:
            group = xt[: pieces * 2 * size].reshape(pieces, 2 * size, t)
            np.multiply(
                group[:, :size, None],
                group[:, None, size:],
                out=f[j:stop].reshape(pieces, size, size, t),
            )
        j = stop
        begin = pieces * 2 * size
        rest = d - begin - size
        if rest > 0:
            stop = j + size * rest
            np.multiply(
                xt[begin : begin + size, None],
                xt[None, begin + size :],
                out=f[j:stop].reshape(size, rest, t),
            )
            j = stop
        size *= 2
    return f.reshape(m, blocks, width).transpose(1, 0, 2)


def direct(q, k, v, c):
    # For wide heads, forming all the quadratic moments costs more than direct attention.
    n = len(c)
    out = np.empty(v.shape, dtype=np.float64)
    for start in range(0, n, 64):
        stop = min(start + 64, n)
        scores = q[start:stop] @ k[:stop].T
        scores = 1 + scores + 0.5 * scores * scores
        delta = c[start:stop, None] - c[None, :stop]
        future = np.triu_indices(stop - start, 1)
        delta[future[0], start + future[1]] = -np.inf
        scores *= np.exp(delta)
        out[start:stop] = (scores @ v[:stop]) / scores.sum(axis=1, keepdims=True)
    return out


def direct_conditioned(q, k, v, c):
    # Retain the reference GEMM shape and summation order for sensitive inputs.
    n = len(c)
    scores = q @ k.T
    cols = np.arange(n)
    for start in range(0, n, 64):
        stop = min(start + 64, n)
        dots = scores[start:stop]
        future = cols[None, :] > cols[start:stop, None]
        delta = c[start:stop, None] - c
        delta[future] = -np.inf
        scores[start:stop] = np.exp(delta) * (1 + dots + 0.5 * dots * dots)
    return (scores @ v) / np.sum(scores, axis=1, keepdims=True)


def solve(inp):
    q, k, v = inp["Q"], inp["K"], inp["V"]
    n, d = q.shape
    h = v.shape[1]
    if n == 0:
        return np.empty((0, h))
    freq = inp["freqs"]
    c = np.cumsum(inp["log_decay"])
    vmax = np.max(np.abs(v), initial=0.0)
    q2 = np.max(np.einsum("ij,ij->i", q, q), initial=0.0)
    k2 = np.max(np.einsum("ij,ij->i", k, k), initial=0.0)
    # Large opposing monomials can cancel even when a direct dot product is small.
    # Estimate their scale before choosing the feature representation.
    conditioning = (1 + np.sqrt(q2) * np.sqrt(k2)) ** 2 * vmax
    if conditioning * max(16, d) * np.finfo(np.float64).eps > 1e-10:
        angles = np.arange(n)[:, None] * freq
        cs, sn = np.cos(angles), np.sin(angles)
        return direct_conditioned(real_rotate(q, cs, sn), real_rotate(k, cs, sn), v, c)
    pairs = d // 2
    span = 32
    # Use addition of block and within-block angles at ordinary phase magnitudes.
    if n * np.max(np.abs(freq), initial=0.0) < 8192 and vmax < 32:
        anchors = (np.arange((n + span - 1) // span) * span)[:, None] * freq
        offsets = np.arange(span)[:, None] * freq
        phase = (np.exp(1j * anchors)[:, None] * np.exp(1j * offsets)).reshape(
            len(anchors) * span, pairs
        )[:n]
    else:
        phase = np.exp(1j * (np.arange(n)[:, None] * freq))
    q = apply_rotation(q, phase)
    k = apply_rotation(k, phase)
    m = 1 + d + d * (d + 1) // 2
    if m >= n or m * (h + 1) > 2_000_000:
        return direct(q, k, v, c)
    width = min(64, n)
    batch = 12
    largest = np.max(np.abs(inp["log_decay"][1:]), initial=0.0)
    if largest * width * batch > 256:
        span = max(1, int(256 / largest))
        width = min(width, span)
        batch = max(1, span // width)
    blocks = (n + width - 1) // width
    end = blocks * width
    if end != n:
        q = np.pad(q, ((0, end - n), (0, 0)))
        k = np.pad(k, ((0, end - n), (0, 0)))
        c = np.pad(c, (0, end - n), mode="edge")
    q = q.reshape(blocks, width, d)
    k = k.reshape(blocks, width, d)
    c = c.reshape(blocks, width)
    values = np.zeros((end, h + 1))
    values[:n, :h] = v
    values[:n, h] = 1
    values = values.reshape(blocks, width, h + 1)
    # Per-query exp(c_t - anchor) cancels between numerator and denominator.
    mask = 0.5 * np.tri(width)
    out = np.empty_like(values)
    work = np.empty(m * min(batch, blocks) * width)
    for lo in range(0, blocks, batch):
        hi = min(blocks, lo + batch)
        ks, qs, vs = k[lo:hi], q[lo:hi], values[lo:hi]
        anchor = c[lo, 0]
        vs *= np.exp(anchor - c[lo:hi])[:, :, None]
        dots = qs @ ks.transpose(0, 2, 1)
        dots += 1
        np.square(dots, out=dots)
        dots += 1
        dots *= mask
        out[lo:hi] = dots @ vs
        if blocks == 1:
            break
        count = hi - lo
        lifted = features(ks, False, work)
        states = np.empty((count + 1, lifted.shape[1], h + 1))
        np.matmul(lifted, vs, out=states[1:])
        if lo:
            carry *= np.exp(anchor - last_anchor)
            states[0] = carry
        else:
            states[0] = 0
        # states[i] holds only blocks strictly before block lo+i.
        for i in range(count):
            states[i + 1] += states[i]
        out[lo:hi] += features(qs, True, work).transpose(0, 2, 1) @ states[:-1]
        carry = states[-1]
        last_anchor = anchor
    out = out.reshape(end, h + 1)[:n]
    return out[:, :h] / out[:, h:]
