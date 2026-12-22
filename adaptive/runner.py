import contextlib
import io
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import time
import numpy as np

from common import designcfgs
from common.sim.commonsim import setup_sim_env
from common.spike import calibrate_spikespeed
from common.profiledesign import profile_get_medeleg_mask
from cascade.fuzzfromdescriptor import gen_fuzzerstate_elf_expectedvals
from cascade.fuzzsim import runtest_verilator_forrfuzz, MAX_CYCLES_PER_INSTR, SETUP_CYCLES
from cascade.toleratebugs import tolerate_bug_for_bug_timing
from cascade.util import IntRegIndivState

from adaptive.params import apply_theta, sample_descriptor
from adaptive.nes import build_policy
from adaptive.mutate import build_and_resolve_mutated_program

RARE_CAP = 8
RARE_LUT = np.zeros(RARE_CAP + 2, dtype=np.float64)
for _c in range(1, RARE_CAP + 1):
    RARE_LUT[_c] = 0.5 ** ((_c - 1) / 2.0)


def _worker_init():
    try:
        os.nice(12)
    except OSError:
        pass


def _unpack_mask(mask, nbytes):
    raw = mask.to_bytes(nbytes, byteorder="little")
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little").astype(bool)


def _run_one(args):
    design_name, eval_seed, is_mut, base_desc, steps, theta_list, exact_baseline = args
    elfpath = None
    t0 = time.perf_counter()
    try:
        if not is_mut:
            th = np.asarray(theta_list, dtype=np.float64)
            cfg = apply_theta(th, exact_baseline=exact_baseline)
            memsize, _, _, num_bbs, auth_priv = sample_descriptor(design_name, eval_seed, cfg, exact_baseline)
            used_base = (memsize, eval_seed, num_bbs, auth_priv, theta_list, exact_baseline)
            fstate, elfpath, _, _, _, _ = gen_fuzzerstate_elf_expectedvals(
                memsize, design_name, eval_seed, num_bbs, auth_priv, True
            )
            nmax_cfg = int(cfg["nmax_bbs"])
        else:
            used_base = base_desc
            fstate, elfpath, _ = build_and_resolve_mutated_program(
                design_name=design_name,
                base_desc=base_desc,
                mut_steps=steps,
                unique_eval_seed=eval_seed,
                apply_theta_fn=apply_theta,
                check_pc_spike_again=True,
            )
            nmax_cfg = int(fstate.nmax_bbs)
            auth_priv = bool(fstate.authorize_privileges)

        t_gen = time.perf_counter() - t0
        ts0 = time.perf_counter()
        mask = runtest_verilator_forrfuzz(fstate, elfpath)
        t_sim = time.perf_counter() - ts0
        ninstrs = sum(len(bb) for bb in fstate.instr_objs_seq)
        return True, int(mask), t_gen, t_sim, int(ninstrs), nmax_cfg, bool(auth_priv), used_base
    except Exception:
        return False, 0, time.perf_counter() - t0, 0.0, 0, 0, False, base_desc
    finally:
        if elfpath and os.path.exists(elfpath):
            try:
                os.remove(elfpath)
            except OSError:
                pass


def run_fuzzing(design_name, method, duration_sec, seed, num_workers, out_jsonl):
    out_jsonl = Path(out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    rarity_w = 0.0 if method == "sanes_norare" else 0.20

    calibrate_spikespeed()
    profile_get_medeleg_mask(design_name)

    policy = build_policy(method, seed=seed)
    exact_base = policy.is_exact_baseline
    uses_corpus = getattr(policy, "uses_corpus", False)

    max_bits = 16384
    nbytes = max_bits // 8
    hits = np.zeros(max_bits, dtype=np.int32)
    total_cov = 0
    valid_evals = 0
    invalid_evals = 0
    mut_evals = 0
    mut_discoveries = 0

    base_seed = int(seed) * 1_000_000 + 10_000
    fresh_idx = 0
    mut_idx = 0
    pending = {}

    pool = mp.Pool(processes=num_workers, initializer=_worker_init)
    t_start = time.perf_counter()

    def submit():
        nonlocal fresh_idx, mut_idx
        if uses_corpus:
            task = policy.ask_task(hits)
            if task["is_mutation"]:
                pseed = base_seed + 500_000 + mut_idx
                mut_idx += 1
            else:
                pseed = base_seed + fresh_idx
                fresh_idx += 1
            th = np.asarray(task["theta"], dtype=np.float64)
            ar = pool.apply_async(
                _run_one,
                args=((design_name, pseed, task["is_mutation"], task["base_desc"], task["steps"], th.tolist(), False),),
            )
            pending[ar] = task
        else:
            pseed = base_seed + fresh_idx
            fresh_idx += 1
            th = policy.ask()
            task = {"is_mutation": False, "op": "fresh", "steps": [], "theta": th}
            ar = pool.apply_async(_run_one, args=((design_name, pseed, False, None, [], th.tolist(), exact_base),))
            pending[ar] = task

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
                    task = pending.pop(ar)
                    now = time.perf_counter() - t_start
                    if now > duration_sec:
                        break
                    ok, mask, tg, ts, ninstrs, nmax_bbs, auth_priv, used_base = ar.get()
                    dur = tg + ts
                    th = np.asarray(task["theta"], dtype=np.float64)
                    if task["is_mutation"]:
                        mut_evals += 1

                    if ok and mask > 0:
                        valid_evals += 1
                        act = _unpack_mask(mask, nbytes)
                        prev = hits[act]
                        new_cov = int(np.count_nonzero(prev == 0))
                        rsel = (prev >= 1) & (prev <= RARE_CAP)
                        rare = float(np.sum(RARE_LUT[prev[rsel]])) if np.any(rsel) else 0.0
                        hits[act] += 1
                        total_cov += new_cov
                        if task["is_mutation"] and new_cov > 0:
                            mut_discoveries += new_cov
                        rew = (float(new_cov) + rarity_w * rare) / (dur + 0.05)
                        if uses_corpus:
                            policy.tell_task(task, used_base, act, hits, rew, new_cov, rare, dur)
                        else:
                            policy.tell(th, rew, new_cov)
                    else:
                        invalid_evals += 1
                        new_cov = 0
                        rare = 0.0
                        if uses_corpus:
                            policy.tell_task(task, used_base, None, hits, 0.0, 0, 0.0, max(dur, 0.1))
                        else:
                            policy.tell(th, 0.0, 0)

                    rec = {
                        "wall_sec": round(now, 4),
                        "total_cov": total_cov,
                        "delta_cov": new_cov,
                        "rare_score": round(rare, 4),
                        "t_gen": round(tg, 4),
                        "t_sim": round(ts, 4),
                        "num_instrs": ninstrs,
                        "nmax_bbs_cfg": nmax_bbs,
                        "auth_priv": auth_priv,
                        "is_mutation": bool(task["is_mutation"]),
                        "op": task["op"],
                        "theta": [round(float(x), 4) for x in th],
                    }
                    f.write(json.dumps(rec) + "\n")
                    if time.perf_counter() - t_start < duration_sec:
                        submit()
                f.flush()
    finally:
        pool.terminate()
        pool.join()

    return {
        "design": design_name,
        "method": method,
        "seed": seed,
        "final_cov": total_cov,
        "evals": valid_evals,
        "invalid_evals": invalid_evals,
        "mut_evals": mut_evals,
        "mut_discoveries": mut_discoveries,
    }


def _check_rtl_bug(fuzzerstate, elfpath, expected_regvals):
    expected_int, expected_float = expected_regvals
    design_name = fuzzerstate.design_name
    num_instrs = len(list(itertools.chain.from_iterable(fuzzerstate.instr_objs_seq)))
    simlen = num_instrs * MAX_CYCLES_PER_INSTR + SETUP_CYCLES
    num_int_regs = fuzzerstate.num_pickable_regs - 1
    num_float_regs = fuzzerstate.num_pickable_floating_regs

    design_cfg = designcfgs.get_design_cfg(design_name)
    cascadedir = designcfgs.get_design_cascade_path(design_name)
    my_env = setup_sim_env(elfpath, "/dev/null", "/dev/null", simlen, cascadedir, None, False)
    sim_exe = os.path.abspath(
        os.path.join(cascadedir, "build", "run_rfuzz_notrace_0.1", "default-verilator", f"V{design_cfg['toplevel']}")
    )

    exec_out = subprocess.run([sim_exe], check=True, text=True, capture_output=True, env=my_env)
    if "Found a stop request." not in exec_out.stdout:
        return True, "Timeout", 0

    outlines = [l for l in exec_out.stdout.split("\n") if "Writing ELF word to" not in l]
    ret_int, ret_float = [], []
    curr_idx = 0
    for reg_id in range(1, num_int_regs + 1):
        prefix = f"Dump of reg x{reg_id:02}: 0x"
        for row_id in range(curr_idx, len(outlines)):
            if outlines[row_id].startswith(prefix):
                ret_int.append(int(outlines[row_id][19:35], 16))
                curr_idx = row_id + 1
                break

    if designcfgs.design_has_float_support(design_name):
        for fp_id in range(num_float_regs):
            prefix = f"Dump of reg f{fp_id:02}: 0x"
            found = False
            for row_id in range(curr_idx, len(outlines)):
                if outlines[row_id].startswith(prefix):
                    ret_float.append(int(outlines[row_id][19:35], 16))
                    curr_idx = row_id + 1
                    found = True
                    break
            if not found:
                ret_float.append(None)

    cov_mask = 0
    for row_id in range(curr_idx, len(outlines)):
        if outlines[row_id].startswith("RFUZZ coverage mask: "):
            cov_mask = int(outlines[row_id][22:], 16)
            break

    for reg_id in range(min(len(ret_int), num_int_regs)):
        if expected_int[reg_id] != ret_int[reg_id] and fuzzerstate.intregpickstate.get_regstate(reg_id + 1) in (
            IntRegIndivState.FREE,
            IntRegIndivState.CONSUMED,
        ):
            return True, f"Mismatch x{reg_id+1}", cov_mask

    if fuzzerstate.design_has_fpu:
        for fp_id in range(min(len(ret_float), num_float_regs)):
            if ret_float[fp_id] is not None and expected_float[fp_id] != ret_float[fp_id]:
                return True, f"Mismatch f{fp_id}", cov_mask

    return False, "", cov_mask


def _bug_worker(args):
    design_name, bug_name, eval_seed, is_mut, base_desc, steps, theta_list, exact_baseline = args
    with contextlib.redirect_stdout(io.StringIO()):
        tolerate_bug_for_bug_timing(design_name, bug_name, True)
    elfpath = None
    t0 = time.perf_counter()
    try:
        if not is_mut:
            th = np.asarray(theta_list, dtype=np.float64)
            cfg = apply_theta(th, exact_baseline=exact_baseline)
            memsize, _, _, num_bbs, auth_priv = sample_descriptor(design_name, eval_seed, cfg, exact_baseline)
            used_base = (memsize, eval_seed, num_bbs, auth_priv, theta_list, exact_baseline)
            fstate, elfpath, expected_vals, _, _, _ = gen_fuzzerstate_elf_expectedvals(
                memsize, design_name, eval_seed, num_bbs, auth_priv, False
            )
        else:
            used_base = base_desc
            fstate, elfpath, expected_vals = build_and_resolve_mutated_program(
                design_name=design_name,
                base_desc=base_desc,
                mut_steps=steps,
                unique_eval_seed=eval_seed,
                apply_theta_fn=apply_theta,
                check_pc_spike_again=False,
            )
        t_gen = time.perf_counter() - t0
        ts0 = time.perf_counter()
        bug_hit, bug_msg, cov_mask = _check_rtl_bug(fstate, elfpath, expected_vals)
        t_sim = time.perf_counter() - ts0
        return {"ok": True, "bug": bug_hit, "msg": bug_msg, "mask": cov_mask, "dur": t_gen + t_sim, "base": used_base}
    except Exception as e:
        emsg = str(e)
        is_bug = ("Spike timeout" not in emsg) and ("Mismatch" in emsg or "Timeout" in emsg)
        return {"ok": False, "bug": is_bug, "msg": emsg[:120], "mask": 0, "dur": time.perf_counter() - t0, "base": base_desc}
    finally:
        with contextlib.redirect_stdout(io.StringIO()):
            tolerate_bug_for_bug_timing(design_name, bug_name, False)
        if elfpath and os.path.exists(elfpath):
            try:
                os.remove(elfpath)
            except OSError:
                pass


def measure_bug_ttb(design_name, bug_name, method, seed, num_workers, cap_sec):
    calibrate_spikespeed()
    profile_get_medeleg_mask(design_name)

    policy = build_policy(method, seed=seed)
    exact_base = policy.is_exact_baseline
    uses_corpus = getattr(policy, "uses_corpus", False)

    max_bits = 16384
    nbytes = max_bits // 8
    hits = np.zeros(max_bits, dtype=np.int32)

    base_seed = int(seed) * 100_000 + 700
    idx = 0
    evals = 0
    pending = {}

    pool = mp.Pool(processes=num_workers, initializer=_worker_init)
    t_start = time.perf_counter()
    detected_sec = None
    detect_msg = ""

    def submit():
        nonlocal idx
        pseed = base_seed + idx
        idx += 1
        if uses_corpus:
            task = policy.ask_task(hits)
            th = np.asarray(task["theta"], dtype=np.float64)
            ar = pool.apply_async(
                _bug_worker,
                args=((design_name, bug_name, pseed, task["is_mutation"], task["base_desc"], task["steps"], th.tolist(), False),),
            )
            pending[ar] = task
        else:
            th = policy.ask()
            task = {"is_mutation": False, "op": "fresh", "steps": [], "theta": th}
            ar = pool.apply_async(
                _bug_worker,
                args=((design_name, bug_name, pseed, False, None, [], th.tolist(), exact_base),),
            )
            pending[ar] = task

    try:
        for _ in range(num_workers):
            submit()
        while (time.perf_counter() - t_start) < cap_sec and detected_sec is None:
            ready = [ar for ar in list(pending.keys()) if ar.ready()]
            if not ready:
                time.sleep(0.01)
                continue
            for ar in ready:
                task = pending.pop(ar)
                res = ar.get()
                evals += 1
                now = time.perf_counter() - t_start
                th = np.asarray(task["theta"], dtype=np.float64)
                if res["bug"]:
                    detected_sec = round(now, 3)
                    detect_msg = res["msg"]
                    break
                if res["ok"] and res["mask"] > 0:
                    act = _unpack_mask(res["mask"], nbytes)
                    prev = hits[act]
                    new_cov = int(np.count_nonzero(prev == 0))
                    rsel = (prev >= 1) & (prev <= RARE_CAP)
                    rare = float(np.sum(RARE_LUT[prev[rsel]])) if np.any(rsel) else 0.0
                    hits[act] += 1
                    rew = (float(new_cov) + 0.20 * rare) / (res["dur"] + 0.05)
                    if uses_corpus:
                        policy.tell_task(task, res["base"], act, hits, rew, new_cov, rare, res["dur"])
                    else:
                        policy.tell(th, rew, new_cov)
                else:
                    if uses_corpus:
                        policy.tell_task(task, res["base"], None, hits, 0.0, 0, 0.0, max(res["dur"], 0.1))
                    else:
                        policy.tell(th, 0.0, 0)
                if (time.perf_counter() - t_start) < cap_sec:
                    submit()
    finally:
        pool.terminate()
        pool.join()

    return {
        "bug_name": bug_name,
        "design": design_name,
        "method": method,
        "seed": seed,
        "detected": detected_sec is not None,
        "time_to_bug_sec": detected_sec if detected_sec is not None else cap_sec,
        "evals": evals,
        "msg": detect_msg,
    }
