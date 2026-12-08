"""General cancellation-free Sinkhorn divergence for near-coincident clouds.

Groups points by geometric proximity (no lattice or fixed-size assumptions),
anchors each cluster at an exact cluster point (Sterbenz-exact offsets),
solves one symmetric reference OT on the anchors via Sinkhorn + Newton, and
evaluates the debiased divergence in float64 via exact stationary cancellation,
weighted cluster-Schur solves, and closed-form quadratic residual correction.
"""

SOLVER = "@BeatSeat"
HARNESS = "codex, antigravity"
MODEL = "gpt-6-astra, gemini-4-carbon"
REASONING_EFFORT = "max, medium"
METHOD = "General proximity-clustered cancellation-free dual expansion with Sterbenz-exact anchor offsets, Sinkhorn-Newton reference OT, weighted cluster-Schur solves, and closed-form quadratic residual correction in float64"

import numpy as np
from numpy import concatenate as cat, exp, ones, sqrt, vdot
from scipy.linalg.lapack import dpotrf, dpotrs


def _cluster(x, y):
    nx, d = x.shape
    Z = cat((x, y))
    pr = Z @ np.cos(np.arange(1, d + 1) * 1.618033988749895)
    o = pr.argsort()
    ps, Zo = pr[o], Z[o]
    tol = 2e-4 * max(ps[-1] - ps[0], 1.0)
    nw = cat(([True], ps[1:] - ps[:-1] > tol))
    cs = nw.cumsum() - 1
    m = int(cs[-1]) + 1
    fp = np.flatnonzero(nw)
    df = Zo - Zo[fp[cs]]
    t2 = tol * tol * d
    sq = (df * df) @ ones(d)
    if sq.max() > t2:
        ends = np.append(fp[1:], len(Z))
        for c in np.unique(cs[sq > t2]):
            s = fp[c]
            ctrs = [(Zo[s], c)]
            for k in range(s + 1, ends[c]):
                pt = Zo[k]
                for sc, sid in ctrs:
                    dv = pt - sc
                    if dv @ dv <= t2:
                        cs[k] = sid; break
                else:
                    ctrs.append((pt, m)); cs[k] = m; m += 1
        re = cs.argsort()
        o, cs = o[re], cs[re]
    mx = o < nx
    return cs[mx], cs[~mx], o[mx], o[~mx] - nx, m


def solve(inp):
    x, a, y, b, e = inp
    ia, ib, oa, ob, m = _cluster(x, y)
    x, y, a, b = x[oa], y[ob], a[oa], b[ob]
    d = x.shape[1]

    ka, kb = np.bincount(ia, None, m), np.bincount(ib, None, m)
    aa, bb = ka.cumsum() - ka, kb.cumsum() - kb
    rd = np.add.reduceat
    Ac, Bc = rd(a, aa), rd(b, bb)
    W = 0.5 * (Ac + Bc)
    o = ones(max(len(x), len(y), d))
    od, om = o[:d], o[:m]
    dot = lambda u_, v_: (u_ * v_) @ od
    cent = x[aa]

    def side(z, w, ix, a_, c_w):
        p_ = w / c_w[ix]
        c_ = cent[ix]
        dz = z - c_
        sz = dot(dz, c_ + z)
        return p_, W[ix] * p_, c_, dz, rd(p_[:, None] * dz, a_, 0), sz, rd(p_ * sz, a_)

    p, wa, ca, dx, mx, sx, msx = side(x, a, ia, aa, Ac)
    q, wb, cb, dy, my, sy, msy = side(y, b, ib, bb, Bc)

    ie = 1 / e
    c2 = dot(cent, cent)
    K = exp(-ie * np.maximum(c2[:, None] + c2 - 2 * (cent @ cent.T), 0))
    sw = sqrt(W); isw = 1 / sw
    u = sw
    for _ in range(6):
        u = sqrt(u * W / (K @ u))
    P = (u[:, None] * K) * u
    ch = lambda A: dpotrf(A, 1, 0, 1)[0]
    sl = lambda C, v: dpotrs(C, v, 1, 1)[0]

    def sc(v_):
        e_ = exp(v_); P[:] *= e_[:, None]; P[:] *= e_

    for _ in (0, 1):
        ps = P @ om
        sc(sl(ch(P + np.diag(ps)), W - ps))
    M = (P * isw[:, None]) * isw
    I = np.eye(m)
    cp = ch(I + M)
    sc(sl(cp, (W - P @ om) * isw) * isw)
    cm = ch(I - M + sw[:, None] * sw)

    T = P / W[:, None]
    mc, mma, mmb, mmsx, mmsy = (T @ z for z in (cent, mx, my, msx, msy))
    sxe, sye = sx * ie, sy * ie
    dw = Ac / W - 1
    al, be = dw[ia] + sxe, sye - dw[ib]
    ef = lambda s_, m_: (s_ - 2 * dot(cent, m_)) * ie
    ea, eb = ef(mmsx, mma), ef(mmsy, mmb)
    te = 2 * ie
    ma, mb = te * (mc + mma), te * (mc + mmb)
    rf = lambda u_, e_, d_, m_, i_: u_ + e_[i_] - dot(d_, m_[i_])
    r, s = rf(al, eb, dx, mb, ia), rf(be, ea, dy, ma, ib)
    ra, sb = rf(al, ea, dx, ma, ia), rf(be, eb, dy, mb, ib)

    s3 = lambda a_, b_, c_, k_=1: sl(cp, np.array((a_, b_, c_)).T * k_).T
    ar, bs, ars, bss = rd(p * r, aa), rd(q * s, bb), rd(p * ra, aa), rd(q * sb, bb)
    p0, p1, p2 = s3(ar + bs, ars, bss, sw[:, None]) * isw
    mn = sl(cm, sw * (ar - bs)) * (0.5 * isw)
    p0 *= 0.5
    f, g = r + (p0 + mn - ar)[ia], s + (p0 - mn - bs)[ib]
    h, j = ra + (p1 - ars)[ia], sb + (p2 - bss)[ib]

    def pk(a_, b_):
        t = ones((len(a_), 2 * d + 2))
        t[:, :d], t[:, d:-2] = a_, b_
        return t

    Lx, Rx = pk(dx * te, ca * te), pk(x, dx)
    Ly, Ry = pk(dy * te, cb * te), pk(y, dy)
    PaT, PbT = P.repeat(ka, 1) * p, P.repeat(kb, 1) * q

    def obj(L, R, PT, k_, px, fv, gv=None):
        sym = gv is None
        L[:, -2], R[:, -1] = fv, fv if sym else gv
        z = L @ R.T
        z2 = z * z
        Q = PT.repeat(k_, 0); Q *= px[:, None]; Q *= z2
        rr_ = (Q @ o[:len(R)]) * 0.5
        val = rr_.sum() + vdot(Q, z) / 6 + vdot(Q, z2) / 24
        return (rr_, val) if sym else (rr_, (o[:len(L)] @ Q) * 0.5, val)

    rr, ss, vab = obj(Lx, Ry, PbT, ka, p, f - sxe, g - sye)
    ar_, vaa = obj(Lx, Rx, PaT, ka, p, h - sxe)
    bs_, vbb = obj(Ly, Ry, PbT, kb, q, j - sye)

    Rab, Sab, Raa, Sbb = rd(rr, aa) * isw, rd(ss, bb) * isw, rd(ar_, aa) * isw, rd(bs_, bb) * isw
    up, um = Rab + Sab, Rab - Sab
    q0, q1, q2 = s3(up, Raa, Sbb)
    mn2 = sl(cm, um.copy())
    qf = lambda u_, v_: u_ @ (u_ - v_)
    quad = (rr - ar_) @ ((rr + ar_) / wa) + (ss - bs_) @ ((ss + bs_) / wb) - 0.5 * (qf(up, q0) + qf(um, mn2)) + qf(Raa, q1) + qf(Sbb, q2)
    v = mx - my
    return float(vdot(v, P @ v) + e * ((a - wa) @ (f - h) + (b - wb) @ (g - j) - vab + 0.5 * (vaa + vbb + quad)))
