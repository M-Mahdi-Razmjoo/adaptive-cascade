import os
from pathlib import Path
import sys


def _ensure_cascade_env():
    if "CASCADE_ENV_SOURCED" in os.environ:
        return
    prefix = "/root/prefix-cascade" if (Path("/root/prefix-cascade") / "riscv").exists() else "/prefix-cascade"
    os.environ.setdefault("HOME", "/root")
    os.environ["CASCADE_META_ROOT"] = "/cascade-meta"
    os.environ["CASCADE_DESIGN_PROCESSING_ROOT"] = "/cascade-meta/design-processing"
    os.environ["PREFIX_CASCADE"] = prefix
    os.environ.setdefault("CASCADE_JOBS", "4")
    os.environ.setdefault("CASCADE_DATADIR", "/dev/shm/cascade_tmp")
    os.makedirs(os.environ["CASCADE_DATADIR"], exist_ok=True)
    os.environ["CASCADE_PYTHON_COMMON"] = "/cascade-meta/design-processing/common/python_scripts"
    os.environ["CASCADE_RISCV_BITWIDTH"] = "64"
    os.environ["CASCADE_ENV_SOURCED"] = "yes"
    os.environ["CASCADE_ENV_VERSION"] = "1"
    os.environ.setdefault("CASCADE_PATH_TO_FIGURES", str(Path(__file__).resolve().parent / "figures"))
    os.makedirs(os.environ["CASCADE_PATH_TO_FIGURES"], exist_ok=True)
    os.environ["RISCV"] = f"{prefix}/riscv"
    os.environ["LD_LIBRARY_PATH"] = f"{prefix}/lib64:" + os.environ.get("LD_LIBRARY_PATH", "")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    paths = [
        f"{prefix}/bin",
        f"{prefix}/python-venv/bin",
        f"{prefix}/riscv/bin",
        "/opt/riscv/bin",
        "/verilator/bin",
        "/usr/local/bin",
    ]
    os.environ["PATH"] = ":".join(paths) + ":" + os.environ.get("PATH", "")


def main():
    _ensure_cascade_env()
    meta_fuzzer = os.path.join(os.environ["CASCADE_META_ROOT"], "fuzzer")
    if meta_fuzzer not in sys.path:
        sys.path.insert(0, meta_fuzzer)

    from adaptive.runner import run_fuzzing

    design = sys.argv[1] if len(sys.argv) > 1 else "vexriscv"
    duration = float(sys.argv[2]) if len(sys.argv) > 2 else 45.0
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    adaptive_method = sys.argv[4] if len(sys.argv) > 4 else "mutate"
    seeds = [int(s) for s in sys.argv[5:]] if len(sys.argv) > 5 else [101, 202, 303]

    log_root = Path(__file__).resolve().parent / "logs"
    for seed in seeds:
        for method in ("baseline", adaptive_method):
            out_p = log_root / f"{design}_{method}_seed{seed}.jsonl"
            res = run_fuzzing(design, method, duration, seed, workers, out_p)
            print(
                f"{design} {method} seed={seed} cov={res['final_cov']} "
                f"evals={res['evals']} mut_disc={res['mut_discoveries']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
