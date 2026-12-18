"""Generate publication-quality ICML vector PDF figures directly from verified run CSVs."""

import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path("/data1/fzhou/moespec")
OUT = REPO / "paper_topkadaptgr" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "font.size": 9.5,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BLUE = "#1f5a99"
TEAL = "#1b8a6b"
ORANGE = "#d95f02"
RED = "#c0392b"
PLUM = "#6b4c9a"
GRAY = "#9aa0a6"
INK = "#222222"


def read_csv(rel):
    with (REPO / rel).open() as f:
        return list(csv.DictReader(f))


def fig1_mechanism():
    """Fig 1: (a) Layer-depth phase transition, (b) Intruders vs rescued incumbents, (c) Offline calibration cost."""
    depth = read_csv("runs/phase6/mechanism_depth.csv")
    cal = read_csv("runs/phase6/calibration_cost.csv")

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.15))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=0.19, wspace=0.30)

    # (a) Exact-order match vs fraction of skipped layers
    ax = axes[0]
    ax.set_title("(a) Skipping Last $L$ Layers vs. Elimination")
    ax.set_xlabel("Fraction of Skipped Layers ($L / L_{\\mathrm{tot}}$)")
    ax.set_ylabel("Top-10 Exact-Order Match (%)")
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlim(-0.04, 1.06)
    for kind, col, n_lay, lbl in [("dense", BLUE, 28, "Qwen3-1.7B (28L)"), ("moe", TEAL, 16, "OLMoE-6.9B (16L)")]:
        sk = sorted(
            [r for r in depth if r["kind"] == kind and r["selector"] == "count" and r["action"] == "skip"],
            key=lambda r: int(r["skip_layers"]),
        )
        pr = next(r for r in depth if r["kind"] == kind and r["selector"] == "count" and r["action"] == "prune")
        xs = [int(r["skip_layers"]) / n_lay for r in sk]
        ys = [float(r["same_order"]) * 100 for r in sk]
        ax.plot(xs, ys, marker="o", ms=4.5, lw=1.8, color=col, label=f"{lbl} skip")
        py = float(pr["same_order"]) * 100
        ax.axhline(py, color=col, ls="--", lw=1.4, alpha=0.85)
        ax.scatter([1.0], [py], color=col, marker="*", s=110, zorder=5)
        ax.text(
            0.96,
            py + (3.2 if kind == "dense" else -8.5),
            f"Elim. {py:.1f}%",
            color=col,
            ha="right",
            fontsize=8.2,
            weight="bold",
        )
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.41), frameon=False)

    # (b) False-positive intruders/req vs rescued incumbents/req
    ax = axes[1]
    ax.set_title("(b) False-Positive Intruders vs. Rescued Winners")
    ax.set_xlabel("Skipped Layers ($L$)")
    ax.set_ylabel("Items / Request (log scale)")
    ax.set_yscale("log")
    labels_b = ["MoE\nL=1", "MoE\nL=8", "MoE\nElim.", "Dense\nL=1", "Dense\nL=14", "Dense\nElim."]
    intr_v, resc_v = [], []
    specs = [
        ("moe", "skip", 1),
        ("moe", "skip", 8),
        ("moe", "prune", 16),
        ("dense", "skip", 1),
        ("dense", "skip", 14),
        ("dense", "prune", 28),
    ]
    for kind, act, L in specs:
        r = next(
            z
            for z in depth
            if z["kind"] == kind and z["selector"] == "count" and z["action"] == act and int(z["skip_layers"]) == L
        )
        intr_v.append(max(float(r["intruders_per_req"]), 1e-3))
        resc_v.append(max(int(r["rescued_inc"]) / int(r["n"]), 1e-3))
    xb = np.arange(len(labels_b))
    w = 0.36
    b1 = ax.bar(xb - w / 2, intr_v, width=w, color=RED, alpha=0.88, label="False-positive intruders")
    b2 = ax.bar(xb + w / 2, resc_v, width=w, color=TEAL, alpha=0.88, label="Rescued incumbents")
    ax.set_xticks(xb, labels_b, fontsize=7.8)
    ax.set_ylim(5e-4, 45)
    for i, (iv, rv) in enumerate(zip(intr_v, resc_v)):
        if specs[i][1] == "prune":
            ax.text(xb[i], 0.0022, "0.00", ha="center", fontsize=7.5, color=INK, weight="bold")
        else:
            ax.text(xb[i] - w / 2, iv * 1.18, f"{iv:.2f}", ha="center", fontsize=7.2, color=RED)
            ax.text(xb[i] + w / 2, rv * 1.18, f"{rv:.2f}", ha="center", fontsize=7.2, color=TEAL)
    ax.legend(loc="upper left", frameon=False)

    # (c) Offline calibration wall-clock time per 4,096 fit users
    ax = axes[2]
    ax.set_title("(c) Offline Calibration Cost (4,096 Fit Users)")
    ax.set_ylabel("A100 Wall-Clock Time (seconds)")
    sup_labels = ["One-Decode\n(Ours)", "Two-Sided\nSkip", "Counterfactual\nCache"]
    sup_keys = ["one_decode", "two_sided_skip", "counterfactual_cache"]
    xc = np.arange(3)
    d_vals = [float(next(r["sec_per_4096_fit"] for r in cal if r["kind"] == "dense" and r["supervision"] == k)) for k in sup_keys]
    m_vals = [float(next(r["sec_per_4096_fit"] for r in cal if r["kind"] == "moe" and r["supervision"] == k)) for k in sup_keys]
    ax.bar(xc - 0.18, d_vals, width=0.34, color=BLUE, label="Qwen3-1.7B Dense")
    ax.bar(xc + 0.18, m_vals, width=0.34, color=TEAL, label="OLMoE-6.9B MoE")
    for xi, dv, mv in zip(xc, d_vals, m_vals):
        ax.text(xi - 0.18, dv + 1.5, f"{dv:.1f}s", ha="center", fontsize=7.6, color=BLUE)
        ax.text(xi + 0.18, mv + 1.5, f"{mv:.1f}s", ha="center", fontsize=7.6, color=TEAL)
    ax.set_xticks(xc, sup_labels)
    ax.set_ylim(0, 88)
    ax.legend(loc="upper left", frameon=False)

    fig.savefig(OUT / "fig1_mechanism.pdf")
    plt.close(fig)
    print("wrote fig1_mechanism.pdf")


def fig2_main_speedup():
    """Fig 2: Main A100 P95 speedup across all 6 setups (Display, Pool, and 95% Queueing)."""
    domains = ("baby", "sports", "ml1m")
    labels_6 = ["Dense\nBaby", "Dense\nSports", "Dense\nML1M", "MoE\nBaby", "MoE\nSports", "MoE\nML1M"]
    x6 = np.arange(6)

    p5_skip, p6_rank, p6_quota, p6_mass = [], [], [], []
    p6_pool_q, p6_pool_t, q95_q, q95_m = [], [], [], []
    q_rows = read_csv("runs/phase6/queue.csv")

    for kind in ("dense", "moe"):
        for dom in domains:
            r5 = read_csv(f"runs/phase5/results_{kind}_{dom}.csv")
            r6 = read_csv(f"runs/phase6/results_{kind}_{dom}.csv")
            p5_skip.append(float(next(r["speed"] for r in r5 if r["method"] == "threshold")))
            p6_rank.append(float(next(r["speed"] for r in r6 if r["tag"] == "rank_display")))
            p6_quota.append(float(next(r["speed"] for r in r6 if r["tag"] == "quota_display")))
            p6_mass.append(float(next(r["speed"] for r in r6 if r["tag"] == "mass_display")))
            p6_pool_q.append(float(next(r["speed"] for r in r6 if r["tag"] == "quota_pool")))
            p6_pool_t.append(float(next(r["speed"] for r in r6 if r["tag"] == "threshold_pool")))
            q95_q.append(float(next(r["speed"] for r in q_rows if r["kind"] == kind and r["domain"] == dom and float(r["load"]) == 0.95 and r["tag"] == "quota_display")))
            q95_m.append(float(next(r["speed"] for r in q_rows if r["kind"] == kind and r["domain"] == dom and float(r["load"]) == 0.95 and r["tag"] == "mass_display")))

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.35))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.20, wspace=0.22)

    # (a) Display fidelity (>=99.5% overlap, >=95% exact order)
    ax = axes[0]
    ax.set_title("(a) Direct Display ($\\geq 99.5\\%$ Overlap, $\\geq 95\\%$ Exact Order)")
    ax.set_ylabel("End-to-End A100 P95 Speedup (%)")
    ax.axhline(0, color=INK, lw=0.8)
    w = 0.20
    ax.bar(x6 - 1.5 * w, p5_skip, width=w, color="#c8c8c8", label="Skip FFN/Experts (Thresh.)")
    ax.bar(x6 - 0.5 * w, p6_rank, width=w, color=GRAY, label="Parent-Score Prune")
    ax.bar(x6 + 0.5 * w, p6_quota, width=w, color=BLUE, label="Elim. Fixed Quota (Ours)")
    ax.bar(x6 + 1.5 * w, p6_mass, width=w, color=TEAL, label="Elim. Ragged Mass (Ours)")
    for xi, vq, vm in zip(x6, p6_quota, p6_mass):
        best_v = max(vq, vm)
        best_x = xi + (0.5 * w if vq >= vm else 1.5 * w)
        best_c = BLUE if vq >= vm else TEAL
        ax.text(best_x, best_v + 0.7, f"+{best_v:.1f}%", ha="center", fontsize=7.5, color=best_c, weight="bold")
    ax.set_xticks(x6, labels_6)
    ax.set_ylim(-4.5, 42.0)
    ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=7.5)

    # (b) Candidate pool (>=98% overlap) & 95% Load Queueing
    ax = axes[1]
    ax.set_title("(b) Candidate Pool ($\\geq 98\\%$ Overlap) & 95% Load Queueing")
    ax.set_ylabel("P95 Latency Reduction (%)")
    w2 = 0.21
    ax.bar(x6 - 1.0 * w2, p6_pool_q, width=w2, color=ORANGE, label="Pool: Elim. Quota (compute)")
    ax.bar(x6, p6_pool_t, width=w2, color=PLUM, label="Pool: Elim. Ragged Thresh. (compute)")
    ax.bar(x6 + 1.0 * w2, q95_m, width=w2, color=TEAL, alpha=0.85, label="Display: Ragged Mass (95% load queue)")
    for xi, vp, vq in zip(x6, p6_pool_q, q95_m):
        ax.text(xi - 1.0 * w2, vp + 0.7, f"{vp:.1f}", ha="center", fontsize=7.4, color=ORANGE, weight="bold")
        ax.text(xi + 1.0 * w2, vq + 0.7, f"{vq:.1f}", ha="center", fontsize=7.4, color=TEAL)
    ax.set_xticks(x6, labels_6)
    ax.set_ylim(0, 42.0)
    ax.legend(loc="upper right", frameon=False, fontsize=7.6)

    fig.savefig(OUT / "fig2_main_speedup.pdf")
    plt.close(fig)
    print("wrote fig2_main_speedup.pdf")


def fig3_invariance():
    """Fig 3: (a) BF16 split-K drift trap before vs after bi_linear, (b) Batch-size roofline scaling."""
    unf = {(r["kind"], r["domain"], r["tag"]): r for r in read_csv("runs/phase6/unfixed_summary_all.csv")}
    fix = {(r["kind"], r["domain"], r["tag"]): r for r in read_csv("runs/phase6/summary_all.csv")}
    bs_rows = read_csv("runs/phase6/batch_scaling.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.2))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.85, bottom=0.20, wspace=0.26)

    # (a) Exact-order match & stress swaps before vs after batch-invariant Triton kernels
    ax = axes[0]
    ax.set_title("(a) BF16 Split-K Drift Trap in Ragged Threshold Pruning")
    ax.set_ylabel("Top-10 Exact-Order Match (%)")
    labels_6 = ["Dense\nBaby", "Dense\nSports", "Dense\nML1M", "MoE\nBaby", "MoE\nSports", "MoE\nML1M"]
    x6 = np.arange(6)
    ord_u, ord_f, chg_u = [], [], []
    for kind in ("dense", "moe"):
        for dom in ("baby", "sports", "ml1m"):
            u = unf[(kind, dom, "threshold_display")]
            fx = fix[(kind, dom, "threshold_display")]
            ord_u.append(float(u["same_order"]) * 100)
            ord_f.append(float(fx["same_order"]) * 100)
            chg_u.append(int(u["changed"]))
    w = 0.34
    ax.bar(x6 - w / 2, ord_u, width=w, color=RED, alpha=0.82, label="Standard cuBLAS (276–1,588 swaps)")
    ax.bar(x6 + w / 2, ord_f, width=w, color=BLUE, label="Batch-Invariant Triton (0 swaps)")
    ax.axhline(95.0, color=INK, ls=":", lw=1.0, label="95% Display Bar")
    for xi, ou, of, cu in zip(x6, ord_u, ord_f, chg_u):
        ax.text(xi - w / 2, ou + 1.8, f"{ou:.1f}%\n({cu})", ha="center", fontsize=6.8, color=RED)
        ax.text(xi + w / 2, of + 1.8, f"{of:.1f}%\n(0)", ha="center", fontsize=7.0, color=BLUE, weight="bold")
    ax.set_xticks(x6, labels_6)
    ax.set_ylim(0, 145)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=7.4)

    # (b) Batch-size scaling (BS = 1, 8, 16, 32, 64)
    ax = axes[1]
    ax.set_title("(b) Batch-Size Scaling (Sports, CUDA Graphs)")
    ax.set_xlabel("Serving Batch Size (Requests)")
    ax.set_ylabel("A100 P95 Speedup (%)")
    for kind, col, lbl in [("dense", BLUE, "Qwen3-1.7B Dense"), ("moe", TEAL, "OLMoE-6.9B MoE")]:
        sub = sorted([r for r in bs_rows if r["kind"] == kind], key=lambda r: int(r["batch"]))
        xs = [int(r["batch"]) for r in sub]
        yd = [float(r["display_speed_p95"]) for r in sub]
        yp = [float(r["pool_speed_p95"]) for r in sub]
        ax.plot(xs, yd, marker="o", lw=1.9, color=col, label=f"{lbl} Display")
        ax.plot(xs, yp, marker="s", lw=1.6, ls="--", color=col, alpha=0.75, label=f"{lbl} Pool")
    ax.set_xticks([1, 8, 16, 32, 64])
    ax.set_ylim(0, 40)
    ax.legend(loc="upper left", frameon=False, fontsize=7.8)

    fig.savefig(OUT / "fig3_invariance.pdf")
    plt.close(fig)
    print("wrote fig3_invariance.pdf")


def fig4_mini5():
    """Fig 4: End-to-end 5-step MiniOneRec (Qwen2-1.5B, Office & Industrial)."""
    off_p = REPO / "runs/phase6/mini5_results_office.csv"
    ind_p = REPO / "runs/phase6/mini5_results_industrial.csv"
    if not (off_p.exists() and ind_p.exists()):
        print("mini5 results not ready yet; skipping fig4")
        return
    off = {r["tag"]: r for r in read_csv("runs/phase6/mini5_results_office.csv")}
    ind = {r["tag"]: r for r in read_csv("runs/phase6/mini5_results_industrial.csv")}

    tags = [
        ("rank5_display", "Parent\n(Disp.)"),
        ("quota5_display", "Quota\n(Disp.)"),
        ("thresh5_display", "Ragged\n(Disp.)"),
        ("step3_only", "Step-3\nOnly"),
        ("rank5_pool", "Parent\n(Pool)"),
        ("quota5_pool", "Quota\n(Pool)"),
        ("thresh5_pool", "Ragged\n(Pool)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.2))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.85, bottom=0.21, wspace=0.24)

    xm = np.arange(len(tags))
    w = 0.35
    ax = axes[0]
    ax.set_title("(a) End-to-End 5-Step MiniOneRec P95 Speedup")
    ax.set_ylabel("A100 P95 Speedup (%)")
    yo = [float(off[t[0]]["speed_p95"]) for t in tags]
    yi = [float(ind[t[0]]["speed_p95"]) for t in tags]
    ax.bar(xm - w / 2, yo, width=w, color=BLUE, label="Office (4,866 reqs)")
    ax.bar(xm + w / 2, yi, width=w, color=TEAL, label="Industrial (4,533 reqs)")
    for xi, vo, vi in zip(xm, yo, yi):
        ax.text(xi - w / 2, vo + 0.4, f"{vo:.1f}", ha="center", fontsize=7.0, color=BLUE)
        ax.text(xi + w / 2, vi + 0.4, f"{vi:.1f}", ha="center", fontsize=7.0, color=TEAL)
    ax.set_xticks(xm, [t[1] for t in tags], fontsize=7.8)
    ax.set_ylim(0, max(yo + yi) + 5)
    ax.legend(loc="upper left", frameon=False)

    ax = axes[1]
    ax.set_title("(b) Top-10 Overlap vs. Exact-Order Match (5-Step)")
    ax.set_ylabel("Fidelity (%)")
    yo_ov = [float(off[t[0]]["overlap"]) * 100 for t in tags]
    yi_ov = [float(ind[t[0]]["overlap"]) * 100 for t in tags]
    yo_om = [float(off[t[0]]["same_order"]) * 100 for t in tags]
    yi_om = [float(ind[t[0]]["same_order"]) * 100 for t in tags]
    ax.plot(xm, yo_ov, marker="o", lw=1.8, color=BLUE, label="Office Overlap")
    ax.plot(xm, yi_ov, marker="s", lw=1.8, color=TEAL, label="Industrial Overlap")
    ax.plot(xm, yo_om, marker="o", lw=1.4, ls="--", color=BLUE, alpha=0.75, label="Office Exact Order")
    ax.plot(xm, yi_om, marker="s", lw=1.4, ls="--", color=TEAL, alpha=0.75, label="Industrial Exact Order")
    ax.axhline(99.5, color=INK, ls=":", lw=0.9, alpha=0.6)
    ax.axhline(95.0, color=INK, ls=":", lw=0.9, alpha=0.6)
    ax.set_xticks(xm, [t[1] for t in tags], fontsize=7.8)
    ax.set_ylim(48, 103)
    ax.set_yticks([50, 60, 70, 80, 90, 100])
    ax.legend(loc="lower left", ncol=1, frameon=False, fontsize=7.6)

    fig.savefig(OUT / "fig4_mini5.pdf")
    plt.close(fig)
    print("wrote fig4_mini5.pdf")


if __name__ == "__main__":
    fig1_mechanism()
    fig2_main_speedup()
    fig3_invariance()
    fig4_mini5()
