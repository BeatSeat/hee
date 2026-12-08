"""General cancellation-free Sinkhorn divergence for near-coincident clouds.

Groups points by geometric proximity (no lattice or fixed-size assumptions),
anchors each cluster at an exact cluster point (Sterbenz-exact offsets),
solves one symmetric reference OT on the anchors, and evaluates the debiased
divergence in float64 via exact stationary cancellation, weighted cluster-Schur
solves, and L2-tiled block-triangular residual evaluation.
"""

SOLVER = "@BeatSeat"
HARNESS = "codex, antigravity"
MODEL = "gpt-6-astra, gemini-4-carbon"
REASONING_EFFORT = "max, medium"
METHOD = "General proximity-clustered cancellation-free dual expansion with Sterbenz-exact anchor offsets, weighted cluster-Schur solves, and L2-tiled block-triangular quadratic residual evaluation in float64"

import numpy as np
from numpy import (
    add, argsort, bincount, concatenate, cumsum, diag, einsum, exp, eye,
    flatnonzero, hstack, maximum, ones, outer, sqrt, unique, vdot, vstack,
)
from scipy.linalg.lapack import dpotrf, dpotrs


def _dot(a, b):
    return einsum("ij,ij->i", a, b)


def _cluster(x, y):
    nx, d = x.shape
    Z = vstack((x, y))
    pr = Z @ np.cos(np.arange(1, d + 1) * 1.618033988749895)
    o = argsort(pr)
    ps, Zo = pr[o], Z[o]
    tol = 2e-4 * max(ps[-1] - ps[0], 1.0)
    nw = concatenate(([True], ps[1:] - ps[:-1] > tol))
    cs = cumsum(nw) - 1
    m = int(cs[-1]) + 1
    fp = flatnonzero(nw)
    df = Zo - Zo[fp[cs]]
    t2 = tol * tol * d
    sq = _dot(df, df)
    if sq.max() > t2:
        ends = np.append(fp[1:], len(Z))
        for c in unique(cs[sq > t2]):
            s = fp[c]
            ctrs, ids = [Zo[s]], [c]
            for k in range(s + 1, ends[c]):
                pt = Zo[k]
                for sc, sid in zip(ctrs, ids):
                    dv = pt - sc
                    if dv @ dv <= t2:
                        cs[k] = sid; break
                else:
                    ctrs.append(pt); ids.append(m); cs[k] = m; m += 1
        re = argsort(cs)
        o, cs = o[re], cs[re]
    mx = o < nx
    return cs[mx], cs[~mx], o[mx], o[~mx] - nx, m


def _pack(a, b):
    return hstack((a, b, ones((len(a), 2))))


def solve(inp):
    x, a, y, b, e = inp
    ia, ib, oa, ob, m = _cluster(x, y)
    x, y, a, b = x[oa], y[ob], a[oa], b[ob]

    aa, bb = (cumsum(k) - k for k in (bincount(ia, None, m), bincount(ib, None, m)))
    rd = add.reduceat
    Ac, Bc = rd(a, aa), rd(b, bb)
    W = 0.5 * (Ac + Bc)
    p, q = a / Ac[ia], b / Bc[ib]
    wa, wb = W[ia] * p, W[ib] * q

    cent = x[aa]
    ca, cb = cent[ia], cent[ib]
    dx, dy = x - ca, y - cb
    mx, my = rd(p[:, None] * dx, aa, 0), rd(q[:, None] * dy, bb, 0)
    sx, sy = _dot(dx, ca + x), _dot(dy, cb + y)
    msx, msy = rd(p * sx, aa), rd(q * sy, bb)

    ie = 1 / e
    c2 = _dot(cent, cent)
    K = exp(-ie * maximum(c2[:, None] + c2 - 2 * (cent @ cent.T), 0))
    sw = sqrt(W); isw = 1 / sw
    u = sqrt(W / maximum(K @ sw, 1e-300))
    for _ in range(18):
        u = sqrt(u * W / (K @ u))
    P = (u[:, None] * K) * u
    ps = P.sum(1)
    ch = lambda A: dpotrf(A, 1, 0, 1)[0]
    sl = lambda C, v: dpotrs(C, v, 1, 1)[0]
    es = exp(sl(ch(P + diag(ps)), W - ps))
    P *= es[:, None]; P *= es

    M = (P * isw[:, None]) * isw
    I = eye(m)
    cp, cm = ch(I + M), ch(I - M + outer(sw, sw))

    def inv(r, s, ra, sb):
        ar, bs, ars, bss = rd(p * r, aa), rd(q * s, bb), rd(p * ra, aa), rd(q * sb, bb)
        p0, p1, p2 = (sl(cp, np.array((ar + bs, ars, bss)).T * sw[:, None]) * isw[:, None]).T
        mn = sl(cm, sw * (ar - bs)) * isw
        p0 *= 0.5; mn *= 0.5
        return r + (p0 + mn - ar)[ia], s + (p0 - mn - bs)[ib], ra + (p1 - ars)[ia], sb + (p2 - bss)[ib]

    T = P / W[:, None]
    mc, mma, mmb, mmsx, mmsy = (T @ z for z in (cent, mx, my, msx, msy))
    sxe, sye = sx * ie, sy * ie
    al, be = (Ac / W - 1)[ia] + sxe, (Bc / W - 1)[ib] + sye
    ea, eb = (mmsx - 2 * _dot(cent, mma)) * ie, (mmsy - 2 * _dot(cent, mmb)) * ie
    te = 2 * ie
    ma, mb = te * (mc + mma), te * (mc + mmb)
    f, g, h, j = inv(
        al + eb[ia] - _dot(dx, mb[ia]),
        be + ea[ib] - _dot(dy, ma[ib]),
        al + ea[ia] - _dot(dx, ma[ia]),
        be + eb[ib] - _dot(dy, mb[ib]),
    )

    Lx, Rx = _pack(dx * te, ca * te), _pack(x, dx)
    Ly, Ry = _pack(dy * te, cb * te), _pack(y, dy)
    PaT, PbT = P[:, ia] * p, P[:, ib] * q

    def obj(L, R, PT, ix, px, fv, gv=None):
        sym = gv is None
        L[:, -2], R[:, -1] = fv, fv if sym else gv
        nx = len(L)

        def blk(sa, sb, P_, ns):
            z = L[sa] @ R[sb].T
            z2 = z * z
            Q = P_[ix[sa]]; Q *= px[sa, None]; Q *= z2
            r = Q.sum(1) * 0.5
            v = r.sum() + vdot(Q, z) / 6 + vdot(Q, z2) / 24
            return (r, Q.sum(0) * 0.5, v) if ns else (r, v)

        s_ = slice(None)
        if max(nx, len(R)) <= 96:
            return blk(s_, s_, PT, not sym)
        hm = nx >> 1
        lo, hi = slice(hm), slice(hm, None)
        if sym:
            r0, v0 = blk(lo, lo, PT[:, lo], 0)
            P1 = PT[:, hi]
            r1, s1, v1 = blk(lo, hi, P1, 1)
            r2, v2 = blk(hi, hi, P1, 0)
            return concatenate((r0 + r1, s1 + r2)), v0 + 2 * v1 + v2
        r0, s0, v0 = blk(lo, s_, PT, 1)
        r1, s1, v1 = blk(hi, s_, PT, 1)
        return concatenate((r0, r1)), s0 + s1, v0 + v1

    rr, ss, vab = obj(Lx, Ry, PbT, ia, p, f - sxe, g - sye)
    ar, vaa = obj(Lx, Rx, PaT, ia, p, h - sxe)
    bs, vbb = obj(Ly, Ry, PbT, ib, q, j - sye)

    df, dg, dh, dj = inv(-rr / wa, -ss / wb, -ar / wa, -bs / wb)
    v = mx - my
    return float(vdot(v, P @ v) + e * ((a - wa) @ (f - h) + (b - wb) @ (g - j) - vab + 0.5 * (vaa + vbb - rr @ df - ss @ dg + ar @ dh + bs @ dj)))
