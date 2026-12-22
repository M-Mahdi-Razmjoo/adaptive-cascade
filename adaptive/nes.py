import numpy as np
from adaptive.params import DIM, THETA_DEFAULT

# Post-saturation RV64GC centroid learned on Rocket
ROCKET_DONOR_MU = np.array([
    0.68, 0.747, 0.5621, 0.5378, 0.6562, 0.5921,
    0.7533, 0.719, 0.5803, 0.3953, 0.4957, 0.5721,
], dtype=np.float64)


class StaticPolicy:
    is_exact_baseline = True
    uses_corpus = False

    def __init__(self, seed=0):
        pass

    def ask(self):
        return THETA_DEFAULT.copy()

    def tell(self, theta, reward_rate, new_cov):
        pass


class RandomPolicy:
    is_exact_baseline = False
    uses_corpus = False

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def ask(self):
        return self.rng.uniform(0.0, 1.0, size=DIM)

    def tell(self, theta, reward_rate, new_cov):
        pass


class SANES:
    is_exact_baseline = False
    uses_corpus = False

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
            self.sigma = np.full(DIM, 0.12, dtype=np.float64)
            self._pending.clear()
            self._buf.clear()
            self._transferred = True
        return super().ask()

    def tell(self, theta, reward_rate, new_cov):
        super().tell(theta, reward_rate, new_cov)
        if self._transferred:
            self.sigma = np.full(DIM, 0.075 + 0.045 * self._sat, dtype=np.float64)


class MutationalPolicy:
    is_exact_baseline = False
    uses_corpus = True

    def __init__(
        self,
        seed=0,
        allowed_ops=("fork", "splice", "hazard", "combo"),
        use_transfer_donor=False,
        max_corpus=26,
        max_chain_depth=1,
    ):
        self.rng = np.random.default_rng(seed)
        self.use_transfer_donor = bool(use_transfer_donor)
        self.base_opt = TransferSANES(seed=seed) if use_transfer_donor else SANES(seed=seed)
        self.allowed_ops = tuple(allowed_ops)
        self.max_corpus = max_corpus
        self.max_chain_depth = max_chain_depth

        self.corpus = []
        self.op_ema = {op: 1.0 for op in self.allowed_ops}
        self.op_counts = {op: 0 for op in self.allowed_ops}
        self._mut_seq = int(seed) * 10_000_000 + 500_000
        self.total_evals = 0
        self.fresh_evals = 0
        self.mut_evals = 0

    def _pick_seed(self, global_hits):
        if not self.corpus:
            return None
        energies = np.zeros(len(self.corpus), dtype=np.float64)
        dur_exp = 0.15 if self.use_transfer_donor else 0.35
        for i, entry in enumerate(self.corpus):
            ridx = entry["rare_idx"]
            if len(ridx) > 0:
                cnts = global_hits[ridx]
                live = (cnts >= 1) & (cnts <= 14)
                rare_mass = float(np.sum(0.5 ** ((cnts[live] - 1) / 2.0))) if np.any(live) else 0.04
            else:
                rare_mass = 0.04
            priv_bonus = 1.35 if entry["auth_priv"] else 1.0
            if self.use_transfer_donor and entry["dur"] > 5.0:
                priv_bonus *= 0.25
            bonus = 2.0 * entry["child_gains"] + 0.35 * min(entry["init_dcov"], 15)
            denom = (1.0 + 0.55 * entry["mut_count"]) * ((entry["dur"] + 0.15) ** dur_exp)
            energies[i] = max(1e-4, priv_bonus * (rare_mass + bonus) / denom)

        probs = energies / np.sum(energies)
        return self.corpus[int(self.rng.choice(len(self.corpus), p=probs))]

    def _pick_operator(self, parent):
        avail = list(self.allowed_ops)
        if len(avail) > 1 and any(st["kind"] in ("splice", "combo") for st in parent["steps"]):
            avail = [op for op in avail if op not in ("splice", "combo")]
        if not parent["auth_priv"] and self.base_opt._sat > 0.45:
            priv_ops = [op for op in avail if op in ("fork", "combo")]
            if priv_ops and self.rng.random() < 0.80:
                avail = priv_ops
        if len(avail) == 1:
            return avail[0]
        vals = np.array([self.op_ema[op] for op in avail], dtype=np.float64)
        vals = vals / (np.max(vals) + 1e-8)
        weights = np.exp(1.4 * vals) + 0.25
        weights /= np.sum(weights)
        return str(self.rng.choice(avail, p=weights))

    def _advance_saturation_on_mutation(self, new_cov):
        if self.use_transfer_donor:
            return
        bo = self.base_opt
        if bo._dcov_init is not None:
            bo._ema_dcov = 0.78 * bo._ema_dcov + 0.22 * float(new_cov)
            denom = 0.06 * bo._dcov_init + 0.5
            bo._sat = float(np.clip(1.0 - (bo._ema_dcov / denom), 0.0, 1.0))
            bo._zero_streak = bo._zero_streak + 1 if new_cov == 0 else 0
            s = 0.045 + 0.175 * bo._sat
            if bo._zero_streak >= 8:
                s = min(0.28, s + 0.06)
            bo.sigma = np.full(DIM, s, dtype=np.float64)
            if bo._sat > 0.55:
                drift = 0.035 * bo._sat
                prior = bo.tail_prior
                if bo._zero_streak >= 12:
                    prior = bo.tail_prior.copy()
                    prior[1] = 0.92
                    prior[6] = 0.92
                    prior[7] = 0.92
                    drift = 0.08
                bo.mu = np.clip((1.0 - drift) * bo.mu + drift * prior, 0.03, 0.97)

    def ask_task(self, global_hits):
        self.total_evals += 1

        if len(self.base_opt._pending) > 0:
            self.fresh_evals += 1
            return {
                "is_mutation": False,
                "op": "fresh",
                "parent_id": -1,
                "base_desc": None,
                "steps": [],
                "theta": self.base_opt.ask(),
            }

        sat = self.base_opt._sat
        zstreak = self.base_opt._zero_streak
        min_fresh = 44 if self.use_transfer_donor else 22

        if self.fresh_evals < min_fresh or sat < 0.42 or not self.corpus or not self.allowed_ops:
            p_mut = 0.0
        elif self.use_transfer_donor:
            p_mut = 0.55 if self.mut_evals < 4 else 0.0
        else:
            tau_curr = float(np.clip((self.fresh_evals - 22.0) / 95.0, 0.0, 1.0))
            p_mut = float(sat * (0.17 + 0.31 * tau_curr))
            if zstreak >= 9:
                p_mut = min(0.54, p_mut + 0.08)

        if p_mut > 0.0 and self.rng.random() < p_mut:
            parent = self._pick_seed(global_hits)
            if parent is not None and len(parent["steps"]) < self.max_chain_depth:
                self.mut_evals += 1
                parent["mut_count"] += 1
                op = self._pick_operator(parent)
                self.op_counts[op] += 1
                self._mut_seq += 1

                blend_theta = np.clip(
                    0.25 * np.asarray(parent["theta"], dtype=np.float64)
                    + 0.75 * self.base_opt.mu
                    + self.rng.normal(0.0, 0.08, size=DIM),
                    0.0,
                    1.0,
                )
                blend_theta[5] = max(float(blend_theta[5]), 0.65)
                blend_theta[6] = max(float(blend_theta[6]), float(self.base_opt.mu[6]))
                blend_theta[7] = max(float(blend_theta[7]), float(self.base_opt.mu[7]))

                lo_suf = 28 if self.use_transfer_donor else 18
                hi_suf = 64 if self.use_transfer_donor else (56 if sat > 0.70 else 36)
                step = {
                    "kind": op,
                    "seed": self._mut_seq,
                    "theta": [round(float(x), 4) for x in blend_theta],
                    "cut_ratio": round(float(self.rng.uniform(0.55, 0.85)), 3),
                    "suffix_bbs": int(self.rng.integers(lo_suf, hi_suf)),
                    "unlock_priv": bool(parent["auth_priv"] or sat > 0.45 or self.rng.random() < 0.80),
                    "intensity": round(float(self.rng.uniform(0.36, 0.55)), 3),
                }
                return {
                    "is_mutation": True,
                    "op": op,
                    "parent_id": parent["id"],
                    "base_desc": parent["base_desc"],
                    "steps": list(parent["steps"]) + [step],
                    "theta": blend_theta,
                }

        self.fresh_evals += 1
        return {
            "is_mutation": False,
            "op": "fresh",
            "parent_id": -1,
            "base_desc": None,
            "steps": [],
            "theta": self.base_opt.ask(),
        }

    def tell_task(self, task, base_desc_used, active_bool, global_hits, reward_rate, new_cov, rare_score, dur):
        th = np.asarray(task["theta"], dtype=np.float64)
        if not task["is_mutation"]:
            self.base_opt.tell(th, reward_rate, new_cov)
        else:
            self._advance_saturation_on_mutation(new_cov)
            op = task["op"]
            if op in self.op_ema:
                self.op_ema[op] = 0.78 * self.op_ema[op] + 0.22 * float(reward_rate)
            if new_cov > 0 and task["parent_id"] >= 0:
                for ent in self.corpus:
                    if ent["id"] == task["parent_id"]:
                        ent["child_gains"] = min(10.0, ent["child_gains"] + float(new_cov))
                        break

        min_admit = 8 if self.use_transfer_donor else 10
        if active_bool is not None and self.total_evals >= min_admit and len(task["steps"]) < self.max_chain_depth:
            admit = (new_cov > 0) or (rare_score >= 1.35 and len(self.corpus) < self.max_corpus // 2)
            if admit:
                rare_idx = np.flatnonzero(active_bool & (global_hits >= 1) & (global_hits <= 12)).astype(np.int32)
                if len(rare_idx) > 128:
                    cnts = global_hits[rare_idx]
                    rare_idx = rare_idx[np.argsort(cnts)[:128]]
                auth_p = bool(base_desc_used[3]) if base_desc_used is not None else False
                self.corpus.append({
                    "id": self.total_evals,
                    "base_desc": base_desc_used,
                    "steps": list(task["steps"]),
                    "theta": th.tolist(),
                    "auth_priv": auth_p,
                    "rare_idx": rare_idx,
                    "init_dcov": int(new_cov),
                    "child_gains": 0.0,
                    "mut_count": 0,
                    "dur": float(dur),
                })
                if len(self.corpus) > self.max_corpus:
                    worst_i, worst_e = 0, 1e18
                    for i, ent in enumerate(self.corpus[:-1]):
                        ri = ent["rare_idx"]
                        live = (global_hits[ri] <= 12) if len(ri) > 0 else np.array([], dtype=bool)
                        rm = float(np.count_nonzero(live)) + 1.5 * ent["child_gains"]
                        e = rm / ((1.0 + 0.5 * ent["mut_count"]) * ((ent["dur"] + 0.15) ** 0.35))
                        if e < worst_e:
                            worst_e, worst_i = e, i
                    self.corpus.pop(worst_i)


def build_policy(method, seed=0):
    if method == "baseline":
        return StaticPolicy(seed)
    if method == "random":
        return RandomPolicy(seed)
    if method in ("sanes", "sanes_norare"):
        return SANES(seed)
    if method == "transfer":
        return TransferSANES(seed=seed)
    if method == "mutate":
        return MutationalPolicy(seed=seed, allowed_ops=("fork", "splice", "hazard", "combo"), use_transfer_donor=False)
    if method in ("transfer_mutate", "transfermutate"):
        return MutationalPolicy(seed=seed, allowed_ops=("splice",), use_transfer_donor=True)
    if method == "fork":
        return MutationalPolicy(seed=seed, allowed_ops=("fork",), use_transfer_donor=False)
    if method == "splice":
        return MutationalPolicy(seed=seed, allowed_ops=("splice",), use_transfer_donor=False)
    if method == "hazard":
        return MutationalPolicy(seed=seed, allowed_ops=("hazard",), use_transfer_donor=False)
    raise ValueError(f"Unknown method {method}")
