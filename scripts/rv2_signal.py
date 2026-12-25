"""Causal decompositions: recompute from a complete trailing window. Never transform the entire path."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import hilbert
from scipy.sparse.csgraph import connected_components
from us500.core import require, SEED

WINDOW = 32
NETWORK = ['VXN', 'RVX', 'GVZ', 'OVX', 'VXEEM', 'VXD', 'VXTLT']


def envelope(y, ix):
    # Reflect the outermost local extrema, without extending the price series or observing tomorrow.
    p = int(ix[0])
    q = int(ix[-1])
    knots = np.r_[-p, ix, 2*(len(y)-1)-q]
    vals = np.r_[y[p], y[ix], y[q]]
    return CubicSpline(knots, vals, bc_type='natural')(np.arange(len(y)))


def emd(x, max_sifts=5):
    """Two high-frequency intrinsic mode estimates, then a remainder. A fixed endpoint convention."""
    y = np.asarray(x, dtype=float)
    require(y.ndim == 1 and len(y) >= 16 and np.isfinite(y).all(), 'EMD_WINDOW')
    modes = []
    rest = y.copy()
    for _ in range(2):
        u = rest.copy()
        for i in range(max_sifts):
            sign = np.sign(np.diff(u))
            high = np.flatnonzero(np.diff(sign) < -1)+1
            low = np.flatnonzero(np.diff(sign) > 1)+1
            if len(high) < 2 or len(low) < 2:
                if i == 0:
                    u.fill(0.)
                break
            mean = .5*(envelope(u, high)+envelope(u, low))
            amplitude = u@u
            u -= mean
            if mean@mean < .025*amplitude:
                break
        rest -= u
        modes.append(u)
    return np.stack([*modes, rest])


def vmd(windows, steps=32):
    """Penalized one-sided VMD. Mirror only the local history. Zero dual update (noise slack)."""
    x = np.asarray(windows, dtype=float)
    require(x.ndim == 2 and x.shape[1] == WINDOW and np.isfinite(x).all(), 'VMD_WINDOW')
    segment = np.pad(x, ((0, 0), (WINDOW//2, WINDOW//2)), mode='reflect')
    freq = np.fft.rfftfreq(segment.shape[1])[None, :]
    spectrum = np.fft.rfft(segment, axis=1)
    modes = np.zeros((3, *spectrum.shape), dtype=complex)
    centers = np.tile([0., .14, .35], (len(x), 1))
    for _ in range(steps):
        for m in range(3):
            residual = spectrum-sum(modes[j] for j in range(3) if j != m)
            modes[m] = residual/(1.+400.*(freq-centers[:, m:m+1])**2)
            if m:
                power = np.abs(modes[m])**2
                centers[:, m] = (power*freq).sum(1)/np.maximum(1.e-12, power.sum(1))
    modes = np.fft.irfft(modes, axis=2)[:, :, WINDOW//2:WINDOW+WINDOW//2]
    return np.column_stack([modes[:, :, -1].T, (modes**2).mean(2).T, centers[:, 1:]])


def decompositions(series):
    """Each row t is computed only from observations t-32,...,t-1. Missing windows remain missing."""
    x = np.asarray(series, dtype=float)
    require(len(x) > WINDOW, 'SIGNAL_SAMPLE')
    windows = np.lib.stride_tricks.sliding_window_view(x, WINDOW)[:-1]
    complete = np.isfinite(windows).all(1)
    locs = WINDOW+np.flatnonzero(complete)
    chosen = windows[complete]
    result = {k: np.full((len(series), n), np.nan) for k, n in [(209, 5), (210, 5), (211, 8), (213, 6)]}
    if not len(chosen):
        return result
    noisy = np.random.default_rng(SEED+210).normal(size=(2, WINDOW))
    perturb = np.vstack([noisy, -noisy])
    base = np.stack([emd(s) for s in chosen])
    ens = np.stack([np.mean([emd(s+.12*s.std()*e) for e in perturb], axis=0) for s in chosen])
    for key, modes in ((209, base), (210, ens)):
        result[key][locs] = np.column_stack([modes[:, :, -1], (modes[:, :2, :]**2).mean(2)])
    result[211][locs] = vmd(chosen)
    complex_x = hilbert(base[:, :2, :], axis=2)
    amplitude = np.abs(complex_x[:, :, -1])
    phase = np.angle(complex_x[:, :, -1]*np.conj(complex_x[:, :, -2]))
    result[213][locs] = np.column_stack([amplitude, np.sin(phase), np.cos(phase)])
    return result


def topology(ext, tr):
    """IV index graph. No book, investor behavior or network of companies is inferred."""
    a = np.log(ext[NETWORK].to_numpy(dtype=float))
    complete = a[tr][np.isfinite(a[tr]).all(1)]
    require(len(complete) >= 50, 'NETWORK_HISTORY')
    diff = np.diff(a, axis=0, prepend=np.nan)
    u = diff[tr][np.isfinite(diff[tr]).all(1)]
    require(len(u) >= 40, 'NETWORK_RETURNS')
    corr = np.corrcoef(u.T)
    require(np.isfinite(corr).all(), 'NETWORK_VARIATION')
    threshold = np.quantile(complete, .8, axis=0)
    adjacency = np.where(corr >= .25, corr, 0.)
    np.fill_diagonal(adjacency, 0.)
    lap = np.diag(adjacency.sum(1))-adjacency
    density = np.full((len(a), 4), np.nan)
    previous = {}
    for i, row in enumerate(a):
        if not np.isfinite(row).all():
            continue
        take = row > threshold
        key = tuple(take)
        if key not in previous:
            n = int(take.sum())
            if n:
                net = adjacency[take][:, take]
                groups, component = connected_components(net, directed=False)
                sizes = np.bincount(component)
                v = [n, groups, sizes.max(), np.sum(sizes*sizes)/n]
            else:
                v = [0., 0., 0., 0.]
            previous[key] = v
        density[i] = previous[key]
    return density, lap, dict(threshold=threshold, edges=int(np.count_nonzero(adjacency)//2))

