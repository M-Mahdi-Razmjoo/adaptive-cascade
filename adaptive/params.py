from copy import deepcopy
import math
import random
import numpy as np

from cascade.util import ISAInstrClass
import params.fuzzparams as fuzzparams
import cascade.basicblock as basicblock
import cascade.fuzzerstate as fuzzerstate
import cascade.fuzzfromdescriptor as ffd
import cascade.randomize.pickisainstrclass as pickisa
import cascade.randomize.pickreg as pickreg

ORIG_BOOSTERS = deepcopy(pickisa.ISAINSTRCLASS_INITIAL_BOOSTERS)
DIM = 12


def _inv_log(val, lo, hi):
    return float(np.clip(math.log(val / lo) / math.log(hi / lo), 0.0, 1.0))


def _inv_lin(val, lo, hi):
    return float(np.clip((val - lo) / (hi - lo), 0.0, 1.0))


THETA_DEFAULT = np.array([
    _inv_log(100.0, 14.0, 220.0),
    _inv_log(0.05, 0.01, 0.85),
    0.5,
    0.5,
    0.5,
    0.5,
    0.5,
    0.5,
    0.5,
    _inv_lin(0.20, 0.05, 0.85),
    _inv_lin(0.20, 0.05, 0.75),
    1.0 - _inv_log(30.0, 4.0, 60.0),
], dtype=np.float64)


def decode_theta(theta):
    t = np.clip(np.asarray(theta, dtype=np.float64), 0.0, 1.0)
    nmax_bbs = max(14, min(220, int(round(14.0 * ((220.0 / 14.0) ** float(t[0]))))))
    nmin_bbs = 20 if nmax_bbs == 100 else max(5, min(20, int(round(0.2 * nmax_bbs))))
    if nmin_bbs >= nmax_bbs:
        nmin_bbs = max(4, nmax_bbs - 2)

    m_csr = float(10.0 ** (3.0 * (t[7] - 0.5)))
    max_store_locs = max(4, min(60, int(round(4.0 * ((60.0 / 4.0) ** float(1.0 - t[11]))))))
    load_storeloc_w = float(10.0 ** (1.5 * float(t[11] - THETA_DEFAULT[11])))

    return {
        "nmin_bbs": nmin_bbs,
        "nmax_bbs": nmax_bbs,
        "proba_priv": float(0.01 * ((0.85 / 0.01) ** float(t[1]))),
        "m_alu": float(10.0 ** (2.0 * (t[2] - 0.5))),
        "m_cf": float(10.0 ** (2.0 * (t[3] - 0.5))),
        "m_mem": float(10.0 ** (2.0 * (t[4] - 0.5))),
        "m_fpu": float(10.0 ** (2.4 * (t[5] - 0.5))),
        "m_priv": float(10.0 ** (2.6 * (t[6] - 0.5))),
        "m_csr": m_csr,
        "m_rfsm": float(10.0 ** (1.4 * (t[8] - 0.5))),
        "branch_taken": float(0.05 + 0.80 * t[9]),
        "reg_protub": float(0.05 + 0.70 * t[10]),
        "max_store_locs": max_store_locs,
        "load_storeloc_w": load_storeloc_w,
        "max_fences": max(10, int(round(10.0 * (m_csr ** 0.4)))),
    }


def apply_theta(theta, exact_baseline=False):
    B = pickisa.ISAINSTRCLASS_INITIAL_BOOSTERS
    if exact_baseline:
        for k, v in ORIG_BOOSTERS.items():
            B[k] = v
        fuzzparams.PROBA_AUTHORIZE_PRIVILEGES = 0.05
        ffd.PROBA_AUTHORIZE_PRIVILEGES = 0.05
        ffd.NUM_MAX_BBS_UPPERBOUND = 100
        fuzzparams.BRANCH_TAKEN_PROBA = 0.2
        basicblock.BRANCH_TAKEN_PROBA = 0.2
        fuzzparams.REGPICK_PROTUBERANCE_RATIO = 0.2
        pickreg.REGPICK_PROTUBERANCE_RATIO = 0.2
        fuzzparams.MAX_NUM_STORE_LOCATIONS = 30
        fuzzerstate.MAX_NUM_STORE_LOCATIONS = 30
        fuzzparams.MAX_NUM_FENCES_PER_EXECUTION = 10
        pickisa.MAX_NUM_FENCES_PER_EXECUTION = 10
        fuzzparams.MEMADDR_PICK_POLICY_WEIGTHS[True][fuzzparams.MemaddrPickPolicy.MEM_ANY_STORELOC] = 1
        fuzzparams.MEMADDR_PICK_POLICY_WEIGTHS[True][fuzzparams.MemaddrPickPolicy.MEM_ANY] = 1
        return decode_theta(THETA_DEFAULT)

    cfg = decode_theta(theta)

    def sc(cls, mult):
        base = ORIG_BOOSTERS[cls]
        return 0.0 if base == 0 else max(1e-5, base * mult)

    # Keep REGFSM strictly positive so dependent instructions are never starved
    B[ISAInstrClass.REGFSM] = max(0.08, sc(ISAInstrClass.REGFSM, cfg["m_rfsm"]))
    for cls in (ISAInstrClass.ALU, ISAInstrClass.ALU64, ISAInstrClass.MULDIV, ISAInstrClass.MULDIV64):
        B[cls] = sc(cls, cfg["m_alu"])
    for cls in (ISAInstrClass.JAL, ISAInstrClass.JALR, ISAInstrClass.BRANCH):
        B[cls] = sc(cls, cfg["m_cf"])
    for cls in (ISAInstrClass.MEM, ISAInstrClass.MEM64):
        B[cls] = sc(cls, cfg["m_mem"])
    for cls in (
        ISAInstrClass.FPUFSM, ISAInstrClass.FPU, ISAInstrClass.FPU64,
        ISAInstrClass.FPUD, ISAInstrClass.FPUD64, ISAInstrClass.MEMFPU, ISAInstrClass.MEMFPUD,
    ):
        B[cls] = sc(cls, cfg["m_fpu"])
    for cls in (
        ISAInstrClass.TVECFSM, ISAInstrClass.PPFSM, ISAInstrClass.EPCFSM,
        ISAInstrClass.MEDELEG, ISAInstrClass.EXCEPTION, ISAInstrClass.DESCEND_PRV,
    ):
        B[cls] = sc(cls, cfg["m_priv"])
    for cls in (ISAInstrClass.RANDOM_CSR, ISAInstrClass.SPECIAL):
        B[cls] = sc(cls, cfg["m_csr"])

    fuzzparams.PROBA_AUTHORIZE_PRIVILEGES = cfg["proba_priv"]
    ffd.PROBA_AUTHORIZE_PRIVILEGES = cfg["proba_priv"]
    ffd.NUM_MAX_BBS_UPPERBOUND = cfg["nmax_bbs"]
    fuzzparams.BRANCH_TAKEN_PROBA = cfg["branch_taken"]
    basicblock.BRANCH_TAKEN_PROBA = cfg["branch_taken"]
    fuzzparams.REGPICK_PROTUBERANCE_RATIO = cfg["reg_protub"]
    pickreg.REGPICK_PROTUBERANCE_RATIO = cfg["reg_protub"]
    fuzzparams.MAX_NUM_STORE_LOCATIONS = cfg["max_store_locs"]
    fuzzerstate.MAX_NUM_STORE_LOCATIONS = cfg["max_store_locs"]
    fuzzparams.MAX_NUM_FENCES_PER_EXECUTION = cfg["max_fences"]
    pickisa.MAX_NUM_FENCES_PER_EXECUTION = cfg["max_fences"]
    fuzzparams.MEMADDR_PICK_POLICY_WEIGTHS[True][fuzzparams.MemaddrPickPolicy.MEM_ANY_STORELOC] = cfg["load_storeloc_w"]
    fuzzparams.MEMADDR_PICK_POLICY_WEIGTHS[True][fuzzparams.MemaddrPickPolicy.MEM_ANY] = 1.0
    fuzzparams.MEMADDR_PICK_POLICY_WEIGTHS[False][fuzzparams.MemaddrPickPolicy.MEM_ANY] = 0
    return cfg


def sample_descriptor(design_name, randseed, cfg, exact_baseline=False):
    rng = random.Random(randseed ^ 0x9E3779B9)
    memsize = rng.randrange(1 << 14, 1 << ffd.LOG2_MEMSIZE_UPPERBOUND)
    if exact_baseline:
        num_bbs = rng.randrange(20, 100)
        auth_priv = rng.random() < 0.05
    else:
        num_bbs = rng.randrange(cfg["nmin_bbs"], cfg["nmax_bbs"])
        auth_priv = rng.random() < cfg["proba_priv"]
    return memsize, design_name, randseed, num_bbs, auth_priv
