import json
import multiprocessing as mp
import os
from pathlib import Path
import time
import numpy as np

from common.spike import calibrate_spikespeed
from common.profiledesign import profile_get_medeleg_mask
from cascade.fuzzfromdescriptor import gen_fuzzerstate_elf_expectedvals
from cascade.fuzzsim import runtest_verilator_forrfuzz

from adaptive.params import apply_theta, sample_descriptor
from adaptive.nes import build_policy

RARE_CAP = 8
RARE_LUT = np.zeros(RARE_CAP + 2, dtype=np.float64)
for _c in range(1, RARE_CAP + 1):
    RARE_LUT[_c] = 0.5 ** ((_c - 1) / 2.0)


def _worker_init():
    try:
        os.nice(10)
    except OSError:
        pass


def _run_one(args):
    design_name, randseed, theta_list, exact_baseline = args
    theta = np.asarray(theta_list, dtype=np.float64)
    cfg = apply_theta(theta, exact_baseline=exact_baseline)
    memsize, _, _, num_bbs, auth_priv = sample_descriptor(design_name, randseed, cfg, exact_baseline)

    elfpath = None
    t0 = time.perf_counter()
    try:
        fstate, elfpath, _, _, _, _ = gen_fuzzerstate_elf_expectedvals(
            memsize, design_name, randseed, num_bbs, auth_priv, True
        )
        t_gen = time.perf_counter() - t0
        ts0 = time.perf_counter()
        mask = runtest_verilator_forrfuzz(fstate, elfpath)
        t_sim = time.perf_counter() - ts0
        ninstrs = sum(len(bb) for bb in fstate.instr_objs_seq)
        return True, int(mask), t_gen, t_sim, int(ninstrs), int(cfg["nmax_bbs"]), bool(auth_priv)
    except Exception:
        return False, 0, time.perf_counter() - t0, 0.0, 0, int(cfg["nmax_bbs"]), bool(auth_priv)
    finally:
        if elfpath and os.path.exists(elfpath):
            try:
                os.remove(elfpath)
            except OSError:
                pass


def _unpack_mask(mask, nbytes):
    raw = mask.to_bytes(nbytes, byteorder="little")
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little").astype(bool)


def run_fuzzing(design_name, method, duration_sec, seed, num_workers, out_jsonl):
    out_jsonl = Path(out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    rarity_w = 0.0 if method == "sanes_norare" else 0.20

    calibrate_spikespeed()
    profile_get_medeleg_mask(design_name)

    policy = build_policy(method, seed=seed)
    exact_base = policy.is_exact_baseline

    max_bits = 16384
    nbytes = max_bits // 8
    hits = np.zeros(max_bits, dtype=np.int32)
    total_cov = 0
    valid_evals = 0
    base_seed = int(seed) * 1_000_000 + 10_000
    idx = 0
    pending = {}

    pool = mp.Pool(processes=num_workers, initializer=_worker_init)
    t_start = time.perf_counter()

    def submit():
        nonlocal idx
        th = policy.ask()
        pseed = base_seed + idx
        idx += 1
        ar = pool.apply_async(_run_one, args=((design_name, pseed, th.tolist(), exact_base),))
        pending[ar] = th

    try:
        for _ in range(num_workers):
            submit()

        with open(out_jsonl, "w") as f:
            while time.perf_counter() - t_start < duration_sec:
                ready = [ar for ar in list(pending.keys()) if ar.ready()]
                if not ready:
                    time.sleep(0.01)
                    continue
                for ar in ready:
                    th = pending.pop(ar)
                    now = time.perf_counter() - t_start
                    if now > duration_sec:
                        break
                    ok, mask, tg, ts, ninstrs, nmax_bbs, auth_priv = ar.get()
                    dur = tg + ts
                    if ok and mask > 0:
                        valid_evals += 1
                        act = _unpack_mask(mask, nbytes)
                        prev = hits[act]
                        new_cov = int(np.count_nonzero(prev == 0))
                        rsel = (prev >= 1) & (prev <= RARE_CAP)
                        rare = float(np.sum(RARE_LUT[prev[rsel]])) if np.any(rsel) else 0.0
                        hits[act] += 1
                        total_cov += new_cov
                        rew = (float(new_cov) + rarity_w * rare) / (dur + 0.05)
                        policy.tell(th, rew, new_cov)
                    else:
                        new_cov = 0
                        rew = 0.0
                        policy.tell(th, 0.0, 0)

                    rec = {
                        "wall_sec": round(now, 4),
                        "total_cov": total_cov,
                        "delta_cov": new_cov,
                        "t_gen": round(tg, 4),
                        "t_sim": round(ts, 4),
                        "num_instrs": ninstrs,
                        "nmax_bbs_cfg": nmax_bbs,
                        "auth_priv": auth_priv,
                        "theta": [round(float(x), 4) for x in th],
                    }
                    f.write(json.dumps(rec) + "\n")
                    if time.perf_counter() - t_start < duration_sec:
                        submit()
                f.flush()
    finally:
        pool.terminate()
        pool.join()

    return {"design": design_name, "method": method, "seed": seed, "final_cov": total_cov, "evals": valid_evals}
