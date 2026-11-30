"""Tiny numpy-only k-means and PCA (no scikit-learn needed)."""
import numpy as np


def zscore(X):
    X = np.asarray(X, dtype=float)
    sd = X.std(axis=0)
    sd[sd == 0] = 1
    return (X - X.mean(axis=0)) / sd


def kmeans(X, k, seed=11, n_init=20, iters=100):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        # k-means++ initialisation
        c = [X[rng.integers(len(X))]]
        for _ in range(k - 1):
            d2 = np.min(((X[:, None, :] - np.array(c)[None]) ** 2).sum(axis=2), axis=1)
            p = d2 / d2.sum() if d2.sum() > 0 else np.ones(len(X)) / len(X)
            c.append(X[rng.choice(len(X), p=p)])
        c = np.array(c)
        for _ in range(iters):
            lab = np.argmin(((X[:, None, :] - c[None]) ** 2).sum(axis=2), axis=1)
            new = np.array([X[lab == j].mean(axis=0) if (lab == j).any() else c[j] for j in range(k)])
            if np.allclose(new, c):
                break
            c = new
        inertia = ((X - c[lab]) ** 2).sum()
        if best is None or inertia < best[0]:
            best = (inertia, lab.copy(), c.copy())
    return best[1], best[2]


def pca2(X):
    Xc = X - X.mean(axis=0)
    u, s, vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ vt[:2].T, (s ** 2 / (s ** 2).sum())[:2]
