import numpy as np
from scipy.linalg.lapack import sgetrf, sgetrs

SOLVER = "@BeatSeat"
HARNESS = "codex"
MODEL = "gpt-6.2-astra"
REASONING_EFFORT = "ultra"
METHOD = "Entropy continuation followed by a joint marginal and tangent iteration. A tensor cosine projection of the mixed-grid line conditionals supplies the coarse Schur correction, with periodic residual extrapolation."


def transfer(n, size):
    # Cardinal functions for the truncated discrete cosine basis.
    m = min(size, n)
    t = (np.arange(m) + 0.5) / m
    modes = np.pi * np.arange(m)
    C = np.cos(t[:, None] * modes) * (2 / m)
    C[:, 0] = 1 / m
    U = np.cos(((np.arange(n) + 0.5) / n)[:, None] * modes) @ C.T
    return (n * t).astype(int), U


def gaussian(x, y, h):
    return np.exp(-h * (x[:, None] - y) ** 2)


def fallback(a, b, da, db, kx, ky):
    # A conservative restart for an unusually ill-conditioned coarse iteration.
    lv = np.zeros_like(b)
    for it in range(5000):
        v = np.exp(lv)
        u = a / (kx @ v @ ky.T)
        cc = v * (kx.T @ u @ ky)
        residual = np.log(b / cc)
        if np.max(np.abs(residual)) < 1.0e-9:
            break
        lv += 1.85 * residual
        lv -= lv.mean()

    root = np.sqrt(cc)
    h = v / root
    g = u * u / a
    sda = da / a
    r = db / root - h * (kx.T @ (u * sda) @ ky)
    d = r.copy()
    z = np.zeros_like(r)
    norm = (r * r).sum(axis=(1, 2), keepdims=True)
    for it in range(500):
        if np.max(np.abs(r / root)) < 8.0e-9:
            break
        ad = d - h * (kx.T @ (g * (kx @ (h * d) @ ky.T)) @ ky)
        step = norm / np.maximum((d * ad).sum(axis=(1, 2), keepdims=True), 1.0e-280)
        z += step * d
        r -= step * ad
        new = (r * r).sum(axis=(1, 2), keepdims=True)
        d = r + (new / np.maximum(norm, 1.0e-280)) * d
        norm = new
    tv = z / root
    tv -= tv.mean(axis=(1, 2), keepdims=True)
    tu = sda - (u / a) * (kx @ (v * tv) @ ky.T)
    gauge = lv.mean()
    return dict(lu=np.log(u) + gauge, lv=lv - gauge, tu=tu, tv=tv)


def solve(inp):
    a, b, da, db = (inp[k] for k in ("a", "b", "da", "db"))
    hx, hy = inp["metric"] / inp["eps"]
    x = gaussian(inp["ax"], inp["bx"], hx / 8)
    y = gaussian(inp["ay"], inp["by"], hy / 8)
    v = b
    ex = x
    ey = y
    oldv = b
    for stage, n in enumerate((2, 2, 2, 2)):
        startv = v
        if stage >= 2:
            # Extrapolate the target dual potential from the preceding two temperatures.
            v = v * (v / oldv) ** 2
        elif stage:
            v = v * (v / b)
        oldv = startv
        et = ex.T.copy()
        ft = ey.T.copy()
        for j in range(n):
            q = a / (ex @ v @ ft)
            u = q if j == 0 else q * np.sqrt(q / u)
            q = b / (et @ u @ ey)
            v = q if j + 1 == n else q * np.sqrt(q / v)
        if stage < 3:
            ex *= ex
            ey *= ey
    x = ex
    y = ey
    xt = et
    yt = ft
    kv = x @ v @ yt
    u = a / kv
    xs = xt @ u
    ku = xs @ y

    # Cutting the separable product between its two axes gives the mixed
    # grid (target x, source y). Each half of its Schur product acts on lines.
    ix, lx = transfer(len(b), 9)
    iy, ly = (ix, lx) if a.shape[1] == len(b) else transfer(a.shape[1], 9)
    rx = len(ix)
    ry = len(iy)
    rank = rx * ry
    ys = v @ yt
    R = (lx.T * (rx / len(b))).copy()
    S = R if lx is ly else (ly.T * (ry / a.shape[1])).copy()

    def smooth(K, P, first, second, den):
        return (K.T @ (first[:, :, None] * (K @ (second[:, :, None] * P)))) / den[
            :, :, None
        ]

    part = smooth(x, lx, (u / kv).T[iy], ys.T[iy], xs.T[iy])
    hf = (ly @ part.reshape(ry, -1)).reshape(a.shape[1], len(b), rx)
    vf = smooth(yt, ly, (v / ku)[ix], xs[ix], ys[ix])
    H = R @ part
    V = S @ vf
    he = hf.transpose(0, 2, 1).copy()
    ve = vf.transpose(0, 2, 1).copy()
    h = H.transpose(1, 0, 2)
    v0 = V.transpose(1, 0, 2)
    coarse = (h[:, :, :, None] * v0[None, :, :, :]).reshape(rank, rank)
    factor, pivots, info = sgetrf(
        np.eye(rank, dtype="f") + 1 / rank - coarse.astype("f")
    )
    # Mixed-grid conditional equations use the two marginal distributions
    # directly. The first channel holds a log message, and the rest its derivatives.
    xx = np.zeros((len(da) + 1,) + xs.shape)
    xx[0] = np.log(xs)
    sda, sdb = da / a, db / b
    # With 2 in the value channel, the same quotient rule updates all channels.
    aa = np.concatenate((np.full_like(a[None], 2.0), sda))
    bb = np.concatenate((np.full_like(b[None], 2.0), sdb))
    kt = ly.T.copy()
    st = S.T.copy()
    t = np.empty_like(xx)
    for it in range(60):
        mx = np.exp(xx[0])
        np.multiply(xx, mx, out=t)
        t[0] = mx
        cols = t @ y
        inv = 1 / cols[0]
        v = b * inv
        cols *= inv
        cols = bb - cols
        cols *= v
        mid = cols @ yt
        rows = x @ mid
        rinv = 1 / rows[0]
        u = a * rinv
        rows *= rinv
        rows = aa - rows
        rows *= u
        update = xt @ rows
        ratio = update[0] / mx
        if it >= 5:
            # A small mixed defect warrants an exact test in marginal coordinates.
            if np.max(abs(ratio - 1)) < 1e-7:
                chk = update @ y
                tv = cols[1:] / v
                if (
                    abs(inv * chk[0] - 1).max() < 2.8e-9
                    and abs(inv * (tv * chk[0] + chk[1:]) - sdb).max() < 1.85e-8
                ):
                    break
        update *= 1 / update[0]
        update -= xx
        update[0] = np.log(ratio)
        rc = (R @ update @ st).reshape(len(xx), rank)
        sol = sgetrs(factor, pivots, rc.T)[0].T
        coarse_sol = sol.reshape(-1, rx, ry)
        w = (coarse_sol.transpose(1, 0, 2) @ ve).transpose(2, 1, 0)
        step = update + (w @ he).transpose(1, 2, 0)
        new = xx + step
        if (it + 1) % 4 == 0:
            p = step.reshape(len(xx), -1)[:, ::17]
            d = p - old.reshape(len(xx), -1)[:, ::17]
            cf = np.einsum("ij,ij->i", d, p) / (np.einsum("ij,ij->i", d, d) + 1e-60)
            xx = new + cf[:, None, None] * (last - new)
        else:
            xx = new
        old, last = step, new
    else:
        return fallback(a, b, da, db, x, y)
    tu = rows[1:] / u
    lv = np.log(v)
    shift = tv.mean(axis=(1, 2), keepdims=True)
    gauge = lv.mean()
    return dict(lu=np.log(u) + gauge, lv=lv - gauge, tu=tu + shift, tv=tv - shift)
