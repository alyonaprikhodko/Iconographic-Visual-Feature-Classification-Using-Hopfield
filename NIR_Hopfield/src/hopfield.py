import numpy as np

class HopfieldMemory:
    def __init__(self, max_sweeps=50, seed=42):
        self.max_sweeps = max_sweeps
        self.seed = seed

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        assert X.ndim == 2 and len(X) > 0
        assert np.isin(X, [-1, 1]).all()
        self.n_features = X.shape[1]
        self.n_patterns = len(X)
        self.W = X.T @ X / self.n_features
        np.fill_diagonal(self.W, 0)
        return self

    def energy(self, state):
        return -0.5 * state @ self.W @ state

    def recall(self, x, seed=None):
        rng = np.random.default_rng(self.seed if seed is None else seed)
        state = np.asarray(x, dtype=np.float64).copy()
        assert state.shape == (self.n_features,)
        assert np.isin(state, [-1, 1]).all()
        field = self.W @ state
        for sweep in range(self.max_sweeps):
            changes = 0
            for i in rng.permutation(self.n_features):
                old = state[i]

                if field[i] > 1e-10:
                    new = 1
                elif field[i] < -1e-10:
                    new = -1
                else:
                    new = old

                if new != old:
                    delta = new - old
                    state[i] = new
                    field += self.W[:, i] * delta
                    changes += 1

            if changes == 0:
                return state.astype(np.int8), True, sweep + 1

        return state.astype(np.int8), False, self.max_sweeps

class CenteredHopfieldMemory(HopfieldMemory):
    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        assert X.ndim == 2 and len(X) > 0
        assert np.isin(X, [-1, 1]).all()

        self.n_patterns, self.n_features = X.shape
        self.mean = X.mean(axis=0)
        Z = X - self.mean
        self.W = Z.T @ Z / self.n_features
        np.fill_diagonal(self.W, 0)

        return self
