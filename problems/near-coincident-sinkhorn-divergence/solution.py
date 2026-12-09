"""Shared-anchor evaluation of balanced Sinkhorn divergence."""

from decimal import Context, Decimal
from math import fsum
from numpy import column_stack, ones, sqrt, diag, exp as exponential, add as addition
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg.lapack import dpotrf, dpotrs

SOLVER = "@BeatSeat"
HARNESS = "codex"
MODEL = "gpt-6.2-astra"
REASONING_EFFORT = "ultra"
METHOD = "Shared-anchor dual expansion with cluster Schur corrections, signed mass differences and adaptive-precision dense fallback."


def precise(x, a, y, b, e):
    # The fallback works directly with the input geometry without anchor groups.
    def value(x, a, y, b):
        # Context-bound ufuncs preserve the selected precision in reductions.
        def op(fn, n):
            return np.frompyfunc(fn, n, 1)

        dec = op(Decimal.from_float, 1)
        add, sub, mul, div = (
            op(fn, 2) for fn in (c.add, c.subtract, c.multiply, c.divide)
        )
        exp, log = op(c.exp, 1), op(c.ln, 1)
        X, Y, A, B = map(dec, (x, y, a, b))
        dx = sub(X[:, None], Y)
        cost = div(add.reduce(mul(dx, dx), axis=2), Decimal(-e))
        # Continue from a well-connected Gibbs kernel. Squaring the scaling
        # preserves its potential in cost units when epsilon is halved.
        levels = max(0, int(np.log2(max(1, -float(cost.min())))))
        K = exp(div(cost, 2**levels))
        V = dec(ones(len(b)))
        for level in range(levels + 1):
            if level:
                K, V = mul(K, K), mul(V, V)
            for _ in range(240):
                Q = mul(K, V)
                U = div(A, add.reduce(Q, axis=1))
                P = mul(U[:, None], Q)
                r = sub(B, add.reduce(P))[:-1]
                scale = max(map(abs, r), default=0)
                if scale < Decimal(10) ** (6 - digits):
                    break
                p = np.array(P, float)
                h = (p.T / a) @ p
                np.fill_diagonal(h, 0)
                H = diag(h.sum(1)) - h
                unit = np.linalg.lstsq(
                    H[:-1, :-1], div(r, scale).astype(float), rcond=None
                )[0]
                step = mul(dec(unit), scale)
                damping = max(1, max(map(abs, step)) / 4)
                V[:-1] = mul(V[:-1], exp(div(step, damping)))
            else:
                raise ValueError("transport refinement failed")
        return c.add(add.reduce(mul(A, log(U))), add.reduce(mul(B, log(V))))

    for digits in (54, 108, 216, 432):
        c = Context(prec=digits)
        ab, aa, bb = value(x, a, y, b), value(x, a, x, a), value(y, b, y, b)
        v = c.subtract(ab, c.divide(c.add(aa, bb), Decimal(2)))
        if abs(v) > max(abs(aa), abs(bb), 1) * Decimal(10) ** (20 - digits):
            return float(c.multiply(v, Decimal(e)))
    return 0.0


def solve(inp):
    x, a, y, b, e = inp
    if min(min(a), min(b)) == 0:
        return solve((x[a > 0], a[a > 0], y[b > 0], b[b > 0], e))
    pts = np.concatenate((x, y))
    # Assign each atom to its first neighbor inside a ball scaled by epsilon.
    # Only the offsets from that common anchor enter the expansion.
    ids = (cdist(pts, pts, "sqeuclidean") < 2e-6 * e).argmax(axis=1)
    centers, groups = np.unique(ids, return_inverse=True)
    centers = pts[centers]
    order = groups.argsort()
    labels = groups[order]
    m = len(centers)
    mask = order < len(a)
    i, j = labels[mask], labels[~mask]
    ox, oy = order[mask], order[~mask] - len(a)
    signed = np.r_[a, -b][order]
    x, a, y, b = x[ox], a[ox], y[oy], b[oy]
    first = lambda k: np.r_[0, np.flatnonzero(np.diff(k)) + 1]
    A, B = (np.bincount(k, w, m) for k, w in ((i, a), (j, b)))
    if min(A.min(), B.min()) == 0:
        return precise(*inp)
    W = (A + B) * 0.5
    anchor = centers - centers[0]
    K = exponential(-cdist(centers, centers, "sqeuclidean") / e)
    u = sqrt(W)
    for _ in range(5):
        u = sqrt(u * W / (K @ u))
    factor = lambda H: dpotrf(H, clean=0)[0]
    apply = lambda C, r: dpotrs(C, r)[0]
    for _ in range(6):
        P = u[:, None] * K * u
        row = P.sum(1)
        if (abs(W - row) / W).max() < 1e-15:
            break
        u *= exponential(apply(factor(P + diag(row)), W - row))
    sw = sqrt(W)
    M = P / sw[:, None] / sw
    eye = np.eye(m)
    plus = factor(eye + M)
    minus, info = dpotrf(eye - M + np.outer(sw, sw) / W.sum())
    if info or minus.diagonal().min() < 1e-4:
        return precise(*inp)
    # Exact signed summation preserves small differences in cluster totals.
    dw = np.array([fsum(v) for v in np.split(signed, first(labels)[1:])]) / (2 * W)
    T = P / W[:, None]

    def side(z, k, w, C, delta):
        p = w / C[k]
        d = z - centers[k]
        begin = first(k)
        mean = addition.reduceat(p[:, None] * d, begin)
        L = column_stack((d, anchor[k])) * (2 / e)
        R = column_stack((anchor[k] + d, d))
        field = T @ column_stack((anchor + mean, mean))
        return k, p, mean, L, R, begin, delta[k], W[k] * p, field, P[:, k] * p

    sa, sb = side(x, i, a, A, dw), side(y, j, b, B, -dw)

    def objective(left, right, sym):
        k, p, _, L, _, begin, da, lm, field, _ = left
        l, q, _, _, R, end, db, rm, other, matrix = right

        def invert(r, s):
            ar = addition.reduceat(r * p, begin)
            bs = ar if sym else addition.reduceat(s * q, end)
            pos = apply(plus, sw * ((ar + bs) * 0.5)) / sw
            neg = 0 if sym else apply(minus, sw * ((ar - bs) * 0.5)) / sw
            f = r + (pos + neg - ar)[k]
            return f, f if sym else s + (pos - neg - bs)[l]

        dot = lambda a, b: np.einsum("ij,ij->i", a, b)
        r = da - dot(L, other[k])
        s = r if sym else db - dot(right[3], field[l])
        f, g = invert(r, s)
        base = matrix[k] * p[:, None]
        t = L @ R.T
        t += f[:, None]
        t += g
        # For the linearized optimum, the remaining marginal defect is
        # exactly the row/column sum of the nonlinear exponential remainder.
        rem = t * t * (0.5 + t * (1 / 6 + t * (1 / 24 + t * (1 / 120 + t / 720))))
        weighted = base * rem
        rr = np.einsum("ij->i", weighted)
        ss = rr if sym else np.einsum("ij->j", weighted)
        correction, dual = invert(-rr / lm, -ss / rm)
        step = correction[:, None] + dual
        # Evaluate the gain from this Newton correction using stationarity of
        # the linear system. Keep the change in curvature along the step.
        quadratic = -0.5 * (rr @ correction + ss @ dual)
        gain = quadratic - 0.5 * np.vdot(base, step * step * (t + rem + step / 3))
        energy = rr.sum()
        val = (lm * da) @ f + (rm * db) @ g - energy + gain
        # The defect left by a frozen-Hessian step is first order in the
        # change of curvature. Its remaining objective error is quadratic.
        radius = abs(t).max() + abs(step).max()
        uncertainty = abs(quadratic) * radius**2 + energy * radius**5 / 1000
        return val, uncertainty, energy

    cross, cross_error, ec = objective(sa, sb, False)
    aa, a_error, ea = objective(sa, sa, True)
    bb, b_error, eb = objective(sb, sb, True)
    diff = sa[2] - sb[2]
    spatial = np.vdot(diff, P @ diff)
    v = spatial + e * (cross - (aa + bb) * 0.5)
    if e * (cross_error + a_error + b_error) > 6e-13 * v or v <= 0.005 * (
        abs(spatial) + e * (ec + ea + eb + abs(cross))
    ):
        return precise(*inp)
    return float(v)
