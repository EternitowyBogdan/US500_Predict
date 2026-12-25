"""48 predeclared one-market models. Inputs are through 09:25 ET, never the closing label."""
from __future__ import annotations

from dataclasses import dataclass
import warnings
import numpy as np
from scipy.special import expit, logit
from us500.core import require
from us500.models import ridge_logit
from scripts.mw_features import discrete, duration_code

GROUPS = {'M': 'Markow', 'W': 'Falki', 'X': 'Hybrydy'}
TITLES = {
    'M01': 'Dwa znaki · rząd 1',
    'M02': 'Wzrost, cisza, spadek · rząd 1',
    'M03': 'Pięć stanów siły ruchu',
    'M04': 'Znaki · rząd 2',
    'M05': 'Znaki · rząd 3',
    'M06': 'Przejścia zmienności',
    'M07': 'Kompresja i wzrost spreadu',
    'M08': 'Czas trwania serii znaków',
    'M09': 'Dwie kolejne sesje · pęd poranny',
    'M10': 'Przejścia między poziomami zmienności',
    'M11': 'Trzy poranki · proces rzędu 2',
    'M12': 'Trwałość kierunku między porankami',
    'M13': 'HMM · 2 stany kierunku',
    'M14': 'HMM · 3 stany płynności',
    'M15': 'HMM · 4 stany zmienności i trendu',
    'M16': 'HMM · 3 stany z większą trwałością',
    'W01': 'Haar · piramida z decymacją',
    'W02': 'Haar · poprzednia sesja',
    'W03': 'Daubechies 2 · cztery poziomy',
    'W04': 'Daubechies 4 · bez decymacji',
    'W05': 'Symlet 4 · wieloskalowy trend',
    'W06': 'Coiflet 1 · cztery skale',
    'W07': 'Falka biortogonalna 2.2',
    'W08': 'Pakiety db2 · energia ośmiu pasm',
    'W09': 'CWT · kapelusz meksykański',
    'W10': 'CWT · zespolona falka Morleta',
    'W11': 'CWT · pochodna funkcji Gaussa',
    'W12': 'Haar · wielkość ruchu M5',
    'W13': 'Daubechies 2 · spread',
    'W14': 'Odjęcie szumu · miękki próg db2',
    'W15': 'Iloczyny pasm ceny i spreadu',
    'W16': 'Falki db2 z 64 wcześniejszych poranków',
    'X01': 'Łańcuch znaków detalu Haara',
    'X02': 'Czterostanowy łańcuch db2',
    'X03': 'Przejścia fazy Morleta',
    'X04': 'Przejścia zgodności dwóch skal Haara',
    'X05': 'HMM kierunku × Haar z poprzedniej sesji',
    'X06': 'HMM płynności × iloczyny ceny i spreadu',
    'X07': 'HMM trendu × Morlet zespolony',
    'X08': 'Trwały HMM × Symlet 4',
    'X09': 'Eksperci db2 według przejść pędu',
    'X10': 'Eksperci Coiflet według przejść zmienności',
    'X11': 'Markow rzędu 2 i Morlet · średnia logitów',
    'X12': 'Zmienność i Haar · łączne szanse',
    'X13': 'Reguła zgodności stanów spreadu i falek',
    'X14': 'Sąsiedzi w przestrzeni HMM i pakietów',
    'X15': 'Średnia dwóch rodzin',
    'X16': 'Logit na prognozach obu rodzin z wcześniejszych okresów',
}
IDS = list(TITLES)
require(IDS == [f'{g}{j:02}' for g in GROUPS for j in range(1, 17)], 'MODEL_IDS')

# Alphabet, number of symbols, Markov order. An invalid support always breaks the chain.
CHAIN = {
    'M01': ('sign', 2, 1), 'M02': ('ternary', 3, 1), 'M03': ('size', 5, 1),
    'M04': ('sign', 2, 2), 'M05': ('sign', 2, 3), 'M06': ('vol', 3, 1),
    'M07': ('spread', 3, 1), 'M08': ('age', 6, 1),
    'X01': ('haar', 3, 1), 'X02': ('db2', 4, 2),
    'X03': ('phase', 4, 1), 'X04': ('cross', 4, 1),
}
HIDDEN = {
    'M13': ([0, 1, 2, 8], 2, 2.),
    'M14': ([4, 5, 6, 7], 3, 4.),
    'M15': ([0, 2, 3, 5, 6, 9], 4, 3.),
    'M16': ([1, 3, 4, 7, 11], 3, 38.),
}
EXPERTS = {'X05': ('M13', 'W02'), 'X06': ('M14', 'W15'), 'X07': ('M15', 'W10'),
           'X08': ('M16', 'W05'), 'X09': ('M09', 'W03'), 'X10': ('M10', 'W06')}


def counts(x, alphabet, order):
    """Rowwise sufficient statistics of observed transitions for a variable-order chain."""
    require(1 <= order < x.shape[1] and np.all((x >= -1) & (x < alphabet)), 'ALPHABET')
    n, m = x.shape
    valid = np.ones((n, m-order), bool)
    codes = np.zeros_like(valid, dtype=int)
    for lag in range(order+1):
        block = x[:, lag:lag+m-order]
        valid &= block >= 0
        codes = codes*alphabet + block
    offset = alphabet**(order+1)
    idx = np.nonzero(valid)[0]*offset+codes[valid]
    return np.bincount(idx, minlength=n*offset).reshape(n, -1, alphabet).astype(float)


def prior(y):
    return float((y.sum()+1.)/(len(y)+2.))


def chain_score(c, train, y, query):
    """Class-conditional transition likelihood, shrinkage to the pooled transition matrix."""
    a = c[train]
    pooled = a.sum(0)+1.
    shared = pooled/pooled.sum(1, keepdims=True)
    table = []
    for label in (0, 1):
        sample = a[y == label].sum(0)+25.*shared
        table.append(sample/sample.sum(1, keepdims=True))
    evidence = np.log(table[1])-np.log(table[0])
    score = np.sum(c[query]*evidence, axis=(1, 2))
    ans = expit(logit(prior(y))+.50*score)
    return np.where(c[query].sum((1, 2)) >= 8, ans, np.nan)


def transform(x, cut):
    """Standardize features, never prices, using just the pre-embargo training portion."""
    require(1 < cut <= len(x), 'CUT')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        med = np.nanmedian(x[:cut], axis=0)
        sigma = np.nanstd(x[:cut], axis=0)
    good = np.isfinite(med) & (sigma > 1e-8)
    # A missing aggregate becomes the old median in feature space. Missing prices remain missing.
    u = (x[:, good]-med[good])/sigma[good]
    return np.clip(np.where(np.isfinite(u), u, 0.), -5., 5.)


def segmented(x, cut, columns, q=(.33, .67)):
    vals = np.column_stack([discrete(x[:, col], np.nanquantile(x[:cut, col], q)) for col in columns])
    base = len(q)+1
    code = np.zeros(len(x), int)
    for v in vals.T:
        code = code*base+v
    return np.where((vals >= 0).all(1), code, -1)


def lag_codes(states, base, order=1):
    """Categorical sequence ending today, with actual gaps instead of roll-around."""
    block = np.lib.stride_tricks.sliding_window_view(
        np.r_[np.full(order, -1, dtype=int), states], order+1)
    code = block @ (base**np.arange(order, -1, -1))
    return np.where((block >= 0).all(1), code, -1)


def membership(labels, levels):
    return (labels[:, None] == np.arange(levels)).astype(float)


def posterior(block, train, y, query, strength=16.):
    """Outcome emission with shrinkage for rare paths or uncertain state membership."""
    a = block[train]
    emission = (a.T@y+strength*prior(y))/(a.sum(0)+strength)
    q = block[query]
    return np.where(q.sum(1) > 0, q@emission, np.nan)



def likelihood(x, centers, variance):
    delta = x[:, None, :]-centers[None, :, :]
    val = -.5*np.sum(np.log(variance) + delta**2/variance, axis=-1)
    return np.exp(np.maximum(val-val.max(axis=1, keepdims=True), -500.))


def forward(emissions, transition, initial):
    """Row i is conditioned exclusively on observations 0..i, given fixed parameters."""
    result = np.empty_like(emissions, dtype=float)
    a = initial
    for i, density in enumerate(emissions):
        v = density*a
        result[i] = v/v.sum()
        a = result[i]@transition
    return result


def hidden(x, cut, states, persistence, steps=14):
    """Diagonal Gaussian HMM. Baum-Welch on training rows only. State filtering through time."""
    require(cut > states*5 and np.isfinite(x).all() and cut <= len(x), 'HMM_DATA')
    train = x[:cut]
    # Deterministic initialization using quantile groups on the leading training component.
    basis = np.linalg.eigh(train.T@train)[1][:, -1]
    if basis[np.argmax(abs(basis))] < 0:
        basis = -basis
    buckets = np.array_split(np.argsort(train@basis, kind='stable'), states)
    mu = np.stack([train[b].mean(0) for b in buckets])
    var = np.stack([train[b].var(0) for b in buckets])+.20
    initial = np.full(states, 1/states)
    mat = .68*np.eye(states)+.32/states
    for _ in range(steps):
        emission = likelihood(train, mu, var)
        alpha = forward(emission, mat, initial)
        backward = np.ones_like(alpha)
        for i in range(len(train)-2, -1, -1):
            v = mat@(emission[i+1]*backward[i+1])
            backward[i] = v/v.sum()
        weights = alpha*backward
        weights /= weights.sum(1, keepdims=True)
        pair = alpha[:-1, :, None]*mat[None, :, :]*(emission[1:]*backward[1:])[:, None, :]
        pair /= pair.sum((1, 2), keepdims=True)
        counts_ = pair.sum(0)+.5+np.eye(states)*persistence
        mat = counts_/counts_.sum(1, keepdims=True)
        mass = weights.sum(0)[:, None]+1.e-9
        mu = (weights.T@train)/mass
        var = np.maximum(.09, (weights.T@(train**2))/mass-mu**2)
    require(np.isfinite(mat).all() and np.allclose(mat.sum(1), 1.), 'HMM_MATRIX')
    # No smoothing over query rows. Only the posterior state changes as observations arrive.
    result = forward(likelihood(x, mu, var), mat, initial)
    return result, mat


@dataclass
class Fold:
    transitions: dict
    waves: dict
    available: dict
    regimes: dict
    apps: dict
    cut: int
    end: int


def statistics(data):
    return {k: counts(data.symbols[name], m, order) for k, (name, m, order) in CHAIN.items()}


def build(data, chain_stats, cut, end):
    """All four target definitions share these transformations of the same training prefix."""
    require(cut+1 < end <= len(data.index), 'FOLD_TIME')
    x = data.context[:end]
    waves = {k: transform(v[:end], cut) for k, v in data.waves.items()}
    active = {k: np.isfinite(v[:end]).any(1) for k, v in data.waves.items()}
    trend = segmented(x, cut, [0])
    vol = segmented(x, cut, [5], q=(.25, .50, .75))
    run = duration_code(discrete(x[:, 1], [0.])[None, :])[0]
    regimes = {
        'M09': membership(lag_codes(trend, 3), 9),
        'M10': membership(lag_codes(vol, 4), 16),
        'M11': membership(lag_codes(segmented(x, cut, [1]), 3, 2), 27),
        'M12': membership(lag_codes(run, 6), 36)
    }
    matrices = {}
    for key, (cols, size, persistence) in HIDDEN.items():
        a, t = hidden(transform(x[:, cols], cut), cut, size, persistence)
        regimes[key] = a
        matrices[key] = t
    return Fold(chain_stats, waves, active, regimes, matrices, cut, end)



def experts(state, values, active, train, y, query, fallback):
    """Fixed local classifiers, pooled toward a global model when regime mass is low."""
    scores = fallback.copy()
    valid = active[train]
    q = state[query]
    pieces = np.zeros(len(query))
    for j in range(q.shape[1]):
        weight = state[train, j]*valid.astype(float)
        mass = weight.sum()
        if mass >= 20 and min(weight@y, weight@(1.-y)) >= 5:
            pred = ridge_logit(values[train], y, values[query], penalty=.20, wt=weight)
            share = mass/(mass+75.)
            pieces += q[:, j]*share*(pred-fallback)
    return scores+pieces


def logits(p):
    return logit(np.clip(p, .005, .995))


def neighbors(x, tr, y, q):
    """Gaussian similarities on 55 close wavelet-packet neighbors with HMM context."""
    a, b = x[tr], x[q]
    distances = np.sum(a*a, axis=1)[None, :]+np.sum(b*b, axis=1)[:, None]-2*b@a.T
    nearest = np.argsort(distances, axis=1, kind='stable')[:, :55]
    v = np.maximum(0., np.take_along_axis(distances, nearest, axis=1))
    w = np.exp(-v/(v[:, -1:]+1.e-8))
    return (np.sum(w*y[nearest], axis=1)+8.*prior(y))/(w.sum(1)+8.)


def second_stage(base, history, truth, cut):
    """Pool only cross-fitted earlier predictions. No in-sample fitted predictions or test labels."""
    n = len(base)
    require(history.shape == (cut, 32) and len(truth) == cut, 'META_CUTOFF')
    h = (np.isfinite(history).sum(axis=1) >= 24) & np.isin(truth, [-1., 1.])
    if h.sum() < 140:
        return np.nanmean(base, axis=1)
    inp = np.vstack([history[h], base])
    z = transform(logits(inp), int(h.sum()))
    require(len(z) == h.sum()+n, 'STACK_AXES')
    return ridge_logit(z[:-n], (truth[h] > 0).astype(float), z[-n:], penalty=.45)


def issue(fold, truth, history):
    cut = fold.cut
    # The embargo session is present as a past feature row, but has no training label.
    query = np.arange(cut+1, fold.end)
    require(truth.shape == (cut,), 'TRAIN_TARGETS_ONLY')
    tr = np.flatnonzero(np.isin(truth, [-1., 1.]))
    y = (truth[tr] > 0).astype(float)
    require(len(tr) > 250 and .05 < y.mean() < .95, 'TRAIN_LABELS')
    p = {}
    for key, c in fold.transitions.items():
        p[key] = chain_score(c, tr, y, query)
    for key, states in fold.regimes.items():
        p[key] = posterior(states, tr, y, query)
    for key, x in fold.waves.items():
        keep = fold.available[key][tr]
        require(keep.sum() >= 180 and x.shape[1] > 0, 'WAVELET_SUPPORT')
        score = ridge_logit(x[tr[keep]], y[keep], x[query], penalty=.16)
        p[key] = np.where(fold.available[key][query], score, np.nan)
    for model, (key, wave) in EXPERTS.items():
        p[model] = experts(fold.regimes[key], fold.waves[wave], fold.available[wave],
                           tr, y, query, p[wave])
    p['X11'] = expit(.5*(logits(p['M04'])+logits(p['W10'])))
    p['X12'] = expit(logits(p['M06'])+logits(p['W12'])-logit(prior(y)))
    agree = (p['M07'] >= .5) == (p['W13'] >= .5)
    p['X13'] = np.where(agree, (p['M07']+p['W13'])*.5, p['W15'])
    packet = fold.waves['W08']
    z = np.c_[packet/np.sqrt(packet.shape[1]), 1.4*fold.regimes['M15']]
    keep = fold.available['W08'][tr]
    local = neighbors(z, tr[keep], y[keep], query)
    p['X14'] = np.where(fold.available['W08'][query], local, np.nan)
    bases = np.column_stack([p[k] for k in IDS[:32]])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        p['X15'] = .5*(np.nanmean(bases[:, :16], axis=1)+np.nanmean(bases[:, 16:], axis=1))
        p['X16'] = second_stage(bases, history, truth, cut)
    ok = np.isfinite(bases).sum(1) >= 24
    p['X16'] = np.where(ok, p['X16'], np.nan)
    values = np.column_stack([p[k] for k in IDS])
    valid = values[np.isfinite(values)]
    require(values.shape == (len(query), len(IDS)) and np.all((valid >= 0.) & (valid <= 1.)),
            'PREDICTION_RANGE')
    return values, len(y)

