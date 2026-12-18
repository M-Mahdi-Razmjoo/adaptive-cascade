import numpy as np
from adaptive.params import DIM, THETA_DEFAULT

# Post-saturation RV64GC centroid learned on Rocket
ROCKET_DONOR_MU = np.array([
    0.68, 0.747, 0.5621, 0.5378, 0.6562, 0.5921,
    0.7533, 0.719, 0.5803, 0.3953, 0.4957, 0.5721,
], dtype=np.float64)


class StaticPolicy:
    is_exact_baseline = True

    def __init__(self, seed=0):
        pass

    def ask(self):
        return THETA_DEFAULT.copy()

    def tell(self, theta, reward_rate, new_cov):
        pass


class RandomPolicy:
    is_exact_baseline = False

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def ask(self):
        return self.rng.uniform(0.0, 1.0, size=DIM)

    def tell(self, theta, reward_rate, new_cov):
        pass


class SANES:
    is_exact_baseline = False

    def __init__(self, seed=0, lr_mu=0.28):
        self.rng = np.random.default_rng(seed)
        self.mu = THETA_DEFAULT.copy()
        self.sigma = np.full(DIM, 0.045, dtype=np.float64)
        self.lr_mu = lr_mu

        self.tail_prior = np.array([
            0.78, 0.82, 0.52, 0.62, 0.60, 0.64,
            0.80, 0.85, 0.55, 0.60, 0.55, 0.62,
        ], dtype=np.float64)

        self._init_dcovs = []
        self._dcov_init = None
        self._ema_dcov = 0.0
        self._sat = 0.0
        self._pending = []
        self._buf = []
        self._evals = 0
        self._zero_streak = 0

    def ask(self):
        if not self._pending:
            eps = self.rng.normal(0.0, 1.0, size=DIM)
            self._pending.append(np.clip(self.mu + self.sigma * eps, 0.0, 1.0))
            self._pending.append(np.clip(self.mu - self.sigma * eps, 0.0, 1.0))
        self._evals += 1
        return self._pending.pop(0)

    def tell(self, theta, reward_rate, new_cov):
        if len(self._init_dcovs) < 4:
            self._init_dcovs.append(float(new_cov))
            self._dcov_init = max(1.0, float(np.mean(self._init_dcovs)))
            self._ema_dcov = self._dcov_init
        else:
            self._ema_dcov = 0.78 * self._ema_dcov + 0.22 * float(new_cov)

        denom = 0.06 * (self._dcov_init or 1.0) + 0.5
        self._sat = float(np.clip(1.0 - (self._ema_dcov / denom), 0.0, 1.0))
        self._zero_streak = self._zero_streak + 1 if new_cov == 0 else 0

        s = 0.045 + 0.175 * self._sat
        if self._zero_streak >= 8:
            s = min(0.28, s + 0.06)
        self.sigma = np.full(DIM, s, dtype=np.float64)

        if self._sat > 0.55:
            drift = 0.035 * self._sat
            prior = self.tail_prior
            if self._zero_streak >= 12:
                prior = self.tail_prior.copy()
                prior[1] = 0.92
                prior[6] = 0.92
                prior[7] = 0.92
                drift = 0.08
            self.mu = np.clip((1.0 - drift) * self.mu + drift * prior, 0.03, 0.97)

        self._buf.append((theta.copy(), reward_rate))
        if len(self._buf) >= 6:
            batch = self._buf[-6:]
            self._buf.clear()
            rews = np.array([b[1] for b in batch], dtype=np.float64)
            if np.max(rews) > np.min(rews):
                order = np.argsort(rews)
                ranks = np.empty_like(order, dtype=np.float64)
                ranks[order] = np.linspace(-0.5, 0.5, len(rews))
                w = np.maximum(0.0, ranks)
                if np.sum(w) > 0:
                    w /= np.sum(w)
                    elite = sum(wi * bi[0] for wi, bi in zip(w, batch))
                    self.mu = np.clip((1.0 - self.lr_mu) * self.mu + self.lr_mu * elite, 0.03, 0.97)


class TransferSANES(SANES):
    def __init__(self, donor_mu=None, seed=0, warmup_evals=6):
        super().__init__(seed=seed, lr_mu=0.18)
        self.donor_mu = ROCKET_DONOR_MU.copy() if donor_mu is None else np.array(donor_mu, dtype=np.float64)
        self.warmup_evals = warmup_evals
        self._transferred = False

    def ask(self):
        if self._evals < self.warmup_evals:
            self._evals += 1
            return np.clip(THETA_DEFAULT + self.rng.normal(0.0, 0.03, size=DIM), 0.0, 1.0)
        if not self._transferred:
            self.mu = self.donor_mu.copy()
            self.tail_prior = self.donor_mu.copy()
            self._pending.clear()
            self._buf.clear()
            self._transferred = True
        return super().ask()

    def tell(self, theta, reward_rate, new_cov):
        super().tell(theta, reward_rate, new_cov)
        if self._transferred:
            self.sigma = np.full(DIM, 0.075 + 0.045 * self._sat, dtype=np.float64)


def build_policy(method, seed=0):
    if method == "baseline":
        return StaticPolicy(seed)
    if method == "random":
        return RandomPolicy(seed)
    if method in ("sanes", "sanes_norare"):
        return SANES(seed)
    if method == "transfer":
        return TransferSANES(seed=seed)
    raise ValueError(f"Unknown method {method}")
