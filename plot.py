import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

LOG_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else (HERE / "logs")
ALT_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else LOG_DIR
BOOM_DIR = Path(sys.argv[3]) if len(sys.argv) > 3 else LOG_DIR
SEEDS = [101, 202, 303]

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.6,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
})


def find_log(design, method, seed):
    aliases = {
        "sanes": ["sanes", "adaptive_nes"],
        "transfer": ["transfer", "transfer_sanes"],
        "transfer_mutate": ["transfer_mutate", "transfermutate"],
        "mutate": ["mutate"],
        "fork": ["fork"],
        "splice": ["splice"],
        "hazard": ["hazard"],
        "baseline": ["baseline"],
    }
    folders = [LOG_DIR, ALT_DIR, BOOM_DIR]
    prefixes = [design]
    if design == "boom":
        prefixes = ["boom", "boom140"]
    for folder in folders:
        for pref in prefixes:
            for m_name in aliases.get(method, [method]):
                cand = folder / f"{pref}_{m_name}_seed{seed}.jsonl"
                if cand.exists():
                    return cand
    raise FileNotFoundError(f"Missing log for {design} {method} {seed}")


def load_series(design, method, grid):
    mat, runs = [], []
    for s in SEEDS:
        fp = find_log(design, method, s)
        rows = [json.loads(l) for l in fp.read_text().splitlines() if l.strip()]
        runs.append(rows)
        ts = np.array([0.0] + [r["wall_sec"] for r in rows])
        cs = np.array([0] + [r["total_cov"] for r in rows])
        mat.append(cs[np.searchsorted(ts, grid, side="right") - 1])
    return np.array(mat, dtype=np.float64), runs


fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.6), dpi=300)
specs = [
    ("vexriscv", "VexRiscv", 45.0),
    ("rocket", "Rocket", 65.0),
    ("boom", "BOOM", 140.0),
]

for idx, (ax, (design, title, dur)) in enumerate(zip(axes, specs)):
    grid = np.linspace(0.5, dur, int(dur * 4))
    b_mat, _ = load_series(design, "baseline", grid)
    s_mat, _ = load_series(design, "sanes", grid)
    bm, bs = b_mat.mean(0), b_mat.std(0)
    sm, _ = s_mat.mean(0), s_mat.std(0)

    ax.plot(grid, bm, color="#5C677D", lw=1.7, linestyle="--", label="Cascade")
    ax.fill_between(grid, bm - bs, bm + bs, color="#5C677D", alpha=0.10)

    if design != "boom":
        r_mat, _ = load_series(design, "mutate", grid)
        rm, rsd = r_mat.mean(0), r_mat.std(0)
        ax.plot(grid, sm, color="#E67700", lw=1.7, linestyle="-.", label="SANES")
        ax.plot(grid, rm, color="#C92A2A", lw=2.1, label="IR mutation")
        ax.fill_between(grid, rm - rsd, rm + rsd, color="#C92A2A", alpha=0.14)
        top_m, top_s = rm, rsd
    else:
        tr_mat, _ = load_series(design, "transfer", grid)
        trm_mat, _ = load_series(design, "transfer_mutate", grid)
        tm = tr_mat.mean(0)
        trmm, trms = trm_mat.mean(0), trm_mat.std(0)
        ax.plot(grid, tm, color="#E67700", lw=1.7, linestyle="-.", label="Transfer")
        ax.plot(grid, trmm, color="#C92A2A", lw=2.1, label="Transfer + mutation")
        ax.fill_between(grid, trmm - trms, trmm + trms, color="#C92A2A", alpha=0.14)
        top_m, top_s = trmm, trms

    i0 = int(np.searchsorted(grid, 14.0 if design == "boom" else 3.5))
    ylo = min(float((bm[i0:] - bs[i0:]).min()), float((top_m[i0:] - top_s[i0:]).min()), float(sm[i0:].min()))
    yhi = max(float((bm[i0:] + bs[i0:]).max()), float((top_m[i0:] + top_s[i0:]).max()))
    pad = max(8.0, yhi - ylo)
    ylo_plot = ylo - 0.08 * pad
    yhi_plot = yhi + 0.19 * pad
    ax.set_ylim(ylo_plot, yhi_plot)
    ax.set_xlim(0, dur)
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    if idx == 0:
        ax.set_ylabel("Mux coverage")

    bf = float(bm[-1])
    hit = np.where(top_m >= bf)[0]
    if len(hit) > 0:
        t_r = float(grid[hit[0]])
        sp = dur / t_r
        clr = "#C92A2A"
        ax.axhline(bf, color="#5C677D", lw=0.9, linestyle=":")
        tx = max(dur * 0.10, min(dur * 0.56, t_r - dur * 0.18))
        ty = ylo_plot + 0.82 * (yhi_plot - ylo_plot)
        ax.annotate(
            f"{sp:.2f}x",
            xy=(t_r, bf),
            xytext=(tx, ty),
            arrowprops=dict(arrowstyle="->", color=clr, lw=1.2),
            fontsize=9,
            color=clr,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=clr, lw=0.9, alpha=0.92),
        )

    ax.legend(loc="lower right", frameon=False)

plt.tight_layout()
fig.savefig(FIG_DIR / "coverage.png", dpi=300)
plt.close(fig)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.4), dpi=300)

xv = np.arange(2)
wv = 0.24
v_post_mod = [6.7, 3.3]
v_post_ins = [8.0, 0.0]
v_mut = [100.0, 100.0]

b_m = ax1.bar(xv - wv, v_post_mod, width=wv, color="#868E96", label="Post edit")
b_i = ax1.bar(xv, v_post_ins, width=wv, color="#ADB5BD", label="Post insert")
b_r = ax1.bar(xv + wv, v_mut, width=wv, color="#C92A2A", label="IR mutation")

for bars, clr in [(b_m, "#495057"), (b_i, "#495057"), (b_r, "#C92A2A")]:
    for b in bars:
        h = b.get_height()
        lbl = "100%" if h >= 99.9 else f"{h:.1f}%"
        ax1.text(b.get_x() + b.get_width() / 2, h + 2.2, lbl, ha="center", fontsize=8.2, color=clr)

ax1.set_xticks(xv)
ax1.set_xticklabels(["VexRiscv", "Rocket"])
ax1.set_ylim(0, 118)
ax1.set_title("Validity")
ax1.set_ylabel("Valid (%)")
ax1.legend(loc="upper left", frameon=False)

bins_r = np.linspace(0, 65.0, 9)
centers_r = 0.5 * (bins_r[:-1] + bins_r[1:])
_, r_runs = load_series("rocket", "mutate", np.array([1.0]))
priv_v, mut_v = [], []
for rows in r_runs:
    p_row, m_row = [], []
    for b0, b1 in zip(bins_r[:-1], bins_r[1:]):
        seg = [r for r in rows if b0 <= r["wall_sec"] < b1] or rows[-4:]
        p_row.append(np.mean([1.0 if r.get("auth_priv") else 0.0 for r in seg]))
        m_row.append(np.mean([1.0 if r.get("is_mutation") else 0.0 for r in seg]))
    priv_v.append(p_row)
    mut_v.append(m_row)

ax2.plot(centers_r, np.mean(priv_v, axis=0), "o-", color="#1971C2", lw=1.9, markersize=4, label="Privilege")
ax2.plot(centers_r, np.mean(mut_v, axis=0), "s-", color="#C92A2A", lw=1.9, markersize=4, label="Mutation")
ax2.axhline(0.05, color="#868E96", lw=1.0, linestyle=":")
ax2.set_title("Rocket schedule")
ax2.set_xlabel("Time (s)")
ax2.set_ylabel("Rate")
ax2.set_ylim(0, 0.72)
ax2.legend(loc="upper left", frameon=False)

plt.tight_layout()
fig.savefig(FIG_DIR / "curriculum.png", dpi=300)
plt.close(fig)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.4), dpi=300)

ab_methods = ["baseline", "splice", "hazard", "sanes", "mutate"]
ab_names = ["Cascade", "Splice", "Hazard", "SANES", "Mutation"]
ab_means, ab_stds = [], []
for m in ab_methods:
    mat, runs = load_series("rocket", m, np.array([65.0]))
    finals = np.array([r[-1]["total_cov"] for r in runs], dtype=np.float64)
    ab_means.append(float(finals.mean()))
    ab_stds.append(float(finals.std()))

x = np.arange(len(ab_names))
ax1.bar(x, ab_means, yerr=ab_stds, capsize=4, width=0.50, color=["#868E96", "#74C0FC", "#4DABF7", "#FFA94D", "#C92A2A"])
ax1.set_xticks(x)
ax1.set_xticklabels(ab_names)
ax1.set_ylim(968, 987)
ax1.set_title("Rocket ablation")
ax1.set_ylabel("Mux coverage")

xb = np.arange(2)
wb = 0.24
ax2.bar(xb - wb, [59.63, 45.0], width=wb, color="#5C677D", label="Cascade")
ax2.bar(xb, [32.40, 45.0], width=wb, color="#FFA94D", label="SANES")
bars_rm = ax2.bar(xb + wb, [29.24, 26.09], width=wb, color="#C92A2A", label="IR mutation")
for b, txt in zip(bars_rm, ["2.04x", "1.72x"]):
    ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.6, txt, ha="center", fontsize=8.6, color="#C92A2A")
ax2.set_xticks(xb)
ax2.set_xticklabels(["Rocket R1", "Kronos K3"])
ax2.set_ylim(0, 68)
ax2.set_title("Bug discovery")
ax2.set_ylabel("Time (s)")
ax2.legend(loc="upper right", frameon=False)

plt.tight_layout()
fig.savefig(FIG_DIR / "ablation.png", dpi=300)
plt.close(fig)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.4), dpi=300)

cpus = ["VexRiscv", "Rocket", "BOOM"]
gen_s, sim_s = [], []
for d_key, m_key in [("vexriscv", "mutate"), ("rocket", "mutate"), ("boom", "transfer_mutate")]:
    _, runs = load_series(d_key, m_key, np.array([1.0]))
    all_r = [r for rows in runs for r in rows if r.get("num_instrs", 0) > 0]
    gen_s.append(float(np.mean([r["t_gen"] for r in all_r])))
    sim_s.append(float(np.mean([r["t_sim"] for r in all_r])))

xc = np.arange(len(cpus))
ax1.bar(xc, gen_s, width=0.45, color="#74C0FC", label="Gen")
ax1.bar(xc, sim_s, width=0.45, bottom=gen_s, color="#FFA94D", label="RTL sim")
ax1.set_xticks(xc)
ax1.set_xticklabels(cpus)
ax1.set_title("Time per test")
ax1.set_ylabel("Time (s)")
ax1.legend(loc="upper left", frameon=False)

sp_cpus = ["Kronos", "VexRiscv", "Rocket", "BOOM"]
sp_sanes = [3.44, 2.48, 1.43, 1.07]
sp_mut = [3.61, 3.29, 2.49, 1.08]
xs = np.arange(len(sp_cpus))
ws = 0.32
ax2.bar(xs - ws / 2, sp_sanes, width=ws, color="#FFA94D", label="SANES")
bars_sp = ax2.bar(xs + ws / 2, sp_mut, width=ws, color="#C92A2A", label="IR mutation")
for b, v in zip(bars_sp, sp_mut):
    ax2.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}x", ha="center", fontsize=8.4, color="#C92A2A")
ax2.axhline(1.0, color="#5C677D", lw=1.1, linestyle="--")
ax2.set_xticks(xs)
ax2.set_xticklabels(sp_cpus)
ax2.set_ylim(0, 4.25)
ax2.set_title("Speedup")
ax2.set_ylabel("Speedup (x)")
ax2.legend(loc="upper right", frameon=False)

plt.tight_layout()
fig.savefig(FIG_DIR / "runtime.png", dpi=300)
plt.close(fig)
