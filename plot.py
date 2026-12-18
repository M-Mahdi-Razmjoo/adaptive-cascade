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
BOOM_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else LOG_DIR
SEEDS = [101, 202, 303]

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
})


def load_series(folder, prefix, method, grid):
    aliases = {
        "sanes": ["sanes", "adaptive_nes"],
        "transfer": ["transfer", "transfer_sanes"],
        "random": ["random", "random_theta"],
        "sanes_norare": ["sanes_norare"],
        "baseline": ["baseline"],
    }
    mat, runs = [], []
    for s in SEEDS:
        fp = None
        for m_name in aliases.get(method, [method]):
            cand = folder / f"{prefix}_{m_name}_seed{s}.jsonl"
            if cand.exists():
                fp = cand
                break
        rows = [json.loads(l) for l in fp.read_text().splitlines() if l.strip()]
        runs.append(rows)
        ts = np.array([0.0] + [r["wall_sec"] for r in rows])
        cs = np.array([0] + [r["total_cov"] for r in rows])
        mat.append(cs[np.searchsorted(ts, grid, side="right") - 1])
    return np.array(mat, dtype=np.float64), runs


fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.6), dpi=300)
specs = [
    ("vexriscv", "VexRiscv", 45.0, LOG_DIR, "vexriscv"),
    ("rocket", "Rocket", 65.0, LOG_DIR, "rocket"),
    ("boom", "BOOM", 140.0, BOOM_DIR, "boom140" if (BOOM_DIR / "boom140_baseline_seed101.jsonl").exists() else "boom"),
]

for idx, (ax, (design, title, dur, folder, pref)) in enumerate(zip(axes, specs)):
    grid = np.linspace(0.5, dur, int(dur * 4))
    b_mat, _ = load_series(folder, pref, "baseline", grid)
    a_mat, _ = load_series(folder, pref, "sanes", grid)
    bm, bs = b_mat.mean(0), b_mat.std(0)
    am, asd = a_mat.mean(0), a_mat.std(0)

    ax.plot(grid, bm, color="#5C677D", lw=1.8, linestyle="--", label="Cascade")
    ax.fill_between(grid, bm - bs, bm + bs, color="#5C677D", alpha=0.12)

    if design != "boom":
        ax.plot(grid, am, color="#D9480F", lw=2.1, label="SANES")
        ax.fill_between(grid, am - asd, am + asd, color="#D9480F", alpha=0.15)
        top_m, top_s = am, asd
    else:
        tr_mat, _ = load_series(folder, pref, "transfer", grid)
        tm, ts = tr_mat.mean(0), tr_mat.std(0)
        ax.plot(grid, am, color="#E67700", lw=1.7, linestyle="-.", label="SANES")
        ax.plot(grid, tm, color="#C92A2A", lw=2.1, label="Transfer")
        ax.fill_between(grid, tm - ts, tm + ts, color="#C92A2A", alpha=0.14)
        top_m, top_s = tm, ts

    i0 = int(np.searchsorted(grid, 14.0 if design == "boom" else 3.5))
    ylo = min(float((bm[i0:] - bs[i0:]).min()), float((top_m[i0:] - top_s[i0:]).min()))
    yhi = max(float((bm[i0:] + bs[i0:]).max()), float((top_m[i0:] + top_s[i0:]).max()))
    pad = max(8.0, yhi - ylo)
    ylo_plot = ylo - 0.08 * pad
    yhi_plot = yhi + 0.18 * pad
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
        clr = "#C92A2A" if design == "boom" else "#D9480F"
        ax.axhline(bf, color="#5C677D", lw=0.9, linestyle=":")
        tx = max(dur * 0.12, min(dur * 0.58, t_r - dur * 0.18))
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

for design, dur, color, lbl in [("vexriscv", 45.0, "#1971C2", "VexRiscv"), ("rocket", 65.0, "#D9480F", "Rocket")]:
    bins = np.linspace(0, dur, 9)
    centers = 0.5 * (bins[:-1] + bins[1:])
    _, runs = load_series(LOG_DIR, design, "sanes", np.array([1.0]))
    vals = []
    for rows in runs:
        seg_v = []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            seg = [r for r in rows if b0 <= r["wall_sec"] < b1] or rows[-4:]
            seg_v.append(np.mean([0.01 * ((0.85 / 0.01) ** r["theta"][1]) for r in seg]))
        vals.append(seg_v)
    ax1.plot(centers, np.mean(vals, axis=0), "o-", color=color, lw=1.9, markersize=4, label=lbl)

ax1.axhline(0.05, color="#868E96", lw=1.0, linestyle=":")
ax1.set_title("Privilege rate")
ax1.set_xlabel("Time (s)")
ax1.set_ylabel("Probability")
ax1.set_ylim(0, 0.55)
ax1.legend(loc="upper left", frameon=False)

bins_r = np.linspace(0, 65.0, 9)
centers_r = 0.5 * (bins_r[:-1] + bins_r[1:])
_, r_runs = load_series(LOG_DIR, "rocket", "sanes", np.array([1.0]))
csr_v, trap_v = [], []
for rows in r_runs:
    c_row, t_row = [], []
    for b0, b1 in zip(bins_r[:-1], bins_r[1:]):
        seg = [r for r in rows if b0 <= r["wall_sec"] < b1] or rows[-4:]
        c_row.append(np.mean([10.0 ** (3.0 * (r["theta"][7] - 0.5)) for r in seg]))
        t_row.append(np.mean([10.0 ** (2.6 * (r["theta"][6] - 0.5)) for r in seg]))
    csr_v.append(c_row)
    trap_v.append(t_row)

ax2.plot(centers_r, np.mean(csr_v, axis=0), "s-", color="#D9480F", lw=1.9, markersize=4, label="CSR / Fence")
ax2.plot(centers_r, np.mean(trap_v, axis=0), "^--", color="#2B8A3E", lw=1.8, markersize=4, label="Trap")
ax2.axhline(1.0, color="#868E96", lw=1.0, linestyle=":")
ax2.set_title("Rocket weights")
ax2.set_xlabel("Time (s)")
ax2.set_ylabel("Relative scale")
ax2.set_ylim(0, 15.5)
ax2.legend(loc="upper left", frameon=False)

plt.tight_layout()
fig.savefig(FIG_DIR / "curriculum.png", dpi=300)
plt.close(fig)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.4), dpi=300)

ab_methods = ["baseline", "random", "sanes_norare", "sanes"]
ab_names = ["Default", "Random", "No rarity", "SANES"]
ab_means, ab_stds = [], []
for m in ab_methods:
    mat, _ = load_series(LOG_DIR, "rocket", m, np.array([65.0]))
    ab_means.append(float(mat[:, -1].mean()))
    ab_stds.append(float(mat[:, -1].std()))

x = np.arange(len(ab_names))
ax1.bar(x, ab_means, yerr=ab_stds, capsize=4, width=0.48, color=["#868E96", "#74C0FC", "#FFA94D", "#D9480F"])
ax1.set_xticks(x)
ax1.set_xticklabels(ab_names)
ax1.set_ylim(968, 986)
ax1.set_title("Rocket ablation")
ax1.set_ylabel("Mux coverage")

xb = np.arange(2)
w = 0.32
ax2.bar(xb - w / 2, [59.91, 50.0], width=w, color="#5C677D", label="Cascade")
bars_bug = ax2.bar(xb + w / 2, [25.86, 12.62], width=w, color="#D9480F", label="SANES")
for b, sp_txt in zip(bars_bug, ["2.32x", "3.96x"]):
    ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.6, sp_txt, ha="center", fontsize=8.8, color="#D9480F")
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
gen_s = [0.455, 0.475, 0.552]
sim_s = [0.292, 0.277, 5.994]
xc = np.arange(len(cpus))
ax1.bar(xc, gen_s, width=0.45, color="#74C0FC", label="Gen")
ax1.bar(xc, sim_s, width=0.45, bottom=gen_s, color="#FFA94D", label="RTL sim")
ax1.set_xticks(xc)
ax1.set_xticklabels(cpus)
ax1.set_title("Time per test")
ax1.set_ylabel("Time (s)")
ax1.legend(loc="upper left", frameon=False)

sp_cpus = ["Kronos", "VexRiscv", "Rocket", "BOOM"]
sp_vals = [3.44, 2.97, 1.43, 1.07]
xs = np.arange(len(sp_cpus))
bars_sp = ax2.bar(xs, sp_vals, width=0.45, color="#D9480F")
for b, v in zip(bars_sp, sp_vals):
    ax2.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}x", ha="center", fontsize=8.8, color="#D9480F")
ax2.axhline(1.0, color="#5C677D", lw=1.1, linestyle="--")
ax2.set_xticks(xs)
ax2.set_xticklabels(sp_cpus)
ax2.set_ylim(0, 4.0)
ax2.set_title("Speedup")
ax2.set_ylabel("Speedup (x)")

plt.tight_layout()
fig.savefig(FIG_DIR / "runtime.png", dpi=300)
plt.close(fig)
