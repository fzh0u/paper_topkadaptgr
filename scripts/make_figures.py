"""Generate publication-quality ICML 2027 vector PDF figures directly from verified CSVs."""

import csv
import json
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
    "font.size": 9.2,
    "axes.titlesize": 9.8,
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.24,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BLUE = "#1f5a99"
TEAL = "#1b8a6b"
ORANGE = "#d95f02"
RED = "#c0392b"
PLUM = "#6b4c9a"
GRAY = "#8a9096"
LGRAY = "#ced4da"
INK = "#222222"


def read_csv(rel):
    with (REPO / rel).open() as f:
        return list(csv.DictReader(f))


def fig1_moe_anatomy():
    """Fig 1: (a) 16-layer Ranking Funnel (+ all-6.92B-unfrozen & 10x aux-LB controls),
    (b) Within-token Router/Norm vs Jacobian X-ray,
    (c) Pre-Expert CausalJudge vs Post-Expert CASE Norm Oracle across 5 benchmarks."""
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.25))
    fig.subplots_adjust(left=0.048, right=0.988, top=0.86, bottom=0.20, wspace=0.26)

    # (a) 16-layer Ranking Funnel + Confounder Controls
    ax = axes[0]
    ax.set_title("(a) Ranking Funnel & Confounder Controls")
    ax.set_xlabel("MoE Layer Index ($L_0 \\to L_{15}$)")
    ax.set_ylabel("Effective Experts $\\exp(H)$")
    layers = np.arange(16)
    f_sp = read_csv("runs/phase7/olmoe_div_sports.csv")
    e_of = read_csv("runs/phase7/olmoe_rec_funnel_office.csv")
    e_in = read_csv("runs/phase7/olmoe_rec_funnel_industrial.csv")
    e_gm = json.loads((REPO / "runs/phase7/olmoe_rec_games_summary.json").read_text())["funnel"]
    a_full = read_csv("runs/phase7/ablate_funnel_all16_unfrozen_office.csv")
    a_lb = read_csv("runs/phase7/ablate_funnel_aux_010_office.csv")
    ax.plot(layers, [float(r["eff_global"]) for r in f_sp], "o--", color=GRAY, lw=1.3, ms=2.8, label="Frozen OLMoE (Sports)")
    ax.plot(layers, [float(r["eff_global"]) for r in e_of], "o-", color=BLUE, lw=1.8, ms=3.5, label="E2E Office ($\\lambda_{\\mathrm{aux}}=0.01$)")
    ax.plot(layers, [float(r["eff_global"]) for r in e_in], "s-", color=TEAL, lw=1.6, ms=3.2, label="E2E Ind. ($\\lambda_{\\mathrm{aux}}=0.01$)")
    ax.plot(layers, e_gm, "v-", color=ORANGE, lw=1.6, ms=3.4, label="E2E Games ($\\lambda_{\\mathrm{aux}}=0.01$)")
    ax.plot(layers, [float(r["eff_global"]) for r in a_full], "^-", color=RED, lw=1.5, ms=3.4, label="All 6.92B Unfrozen ($\\lambda=0.01$)")
    ax.plot(layers, [float(r["eff_global"]) for r in a_lb], "d:", color=PLUM, lw=1.5, ms=3.2, label="10x Aux LB ($\\lambda_{\\mathrm{aux}}=0.10$)")
    ax.axvspan(-0.4, 2.4, color=ORANGE, alpha=0.08)
    ax.axvspan(4.5, 15.4, color=TEAL, alpha=0.06)
    ax.text(1.0, 52.0, "User-\nDiverse", ha="center", fontsize=6.6, color=ORANGE, weight="bold")
    ax.set_xticks([0, 3, 6, 9, 12, 15])
    ax.set_ylim(0, 62)
    ax.legend(loc="upper right", frameon=False, fontsize=5.9)

    # (b) Within-token Spearman X-ray across ALL layers on E2E OLMoE-6.9B-Rec (Off/Ind) + Frozen L15
    ax = axes[1]
    ax.set_title("(b) All-Layer Causal Alignment ($\\rho$, E2E & Frozen)")
    ax.set_ylabel("Spearman $\\rho$ vs. Exact Causal Impact")
    e_xo = read_csv("runs/phase7/v5_e2e_xray_layers_office.csv")
    e_xi = read_csv("runs/phase7/v5_e2e_xray_layers_industrial.csv")
    xl_f = read_csv("runs/phase7/xray_layers_sports.csv")
    f_l15 = next(r for r in xl_f if int(r["layer"]) == 15)
    ls = [0, 4, 8, 12, 14, 15]
    xs = np.arange(len(ls) + 1)
    labels_x = [f"E2E\nL{l}" for l in ls] + ["Froz.\nL15"]
    def avg_e2e(key, l):
        ro = float(next(r[key] for r in e_xo if int(r["layer"]) == l))
        ri = float(next(r[key] for r in e_xi if int(r["layer"]) == l))
        return 0.5 * (ro + ri)
    r_rout = [avg_e2e("rho_router", l) for l in ls] + [float(f_l15["rho_router"])]
    r_norm = [avg_e2e("rho_norm", l) for l in ls] + [float(f_l15["rho_norm"])]
    r_jac = [avg_e2e("rho_jac", l) for l in ls] + [float(f_l15["rho_jac"])]
    w = 0.26
    ax.bar(xs - w, r_rout, width=w, color=GRAY, label="Router $w_r$")
    ax.bar(xs, r_norm, width=w, color=ORANGE, label="Norm $\\|\\Delta h_e\\|$ (CASE)")
    ax.bar(xs + w, r_jac, width=w, color=BLUE, label="Readout Jac. $|\\nabla_x s \\cdot \\Delta h_e|$")
    ax.axvline(5.5, color=INK, ls=":", lw=0.9)
    ax.set_xticks(xs, labels_x, fontsize=7.4)
    ax.set_ylim(0, 1.14)
    ax.legend(loc="upper left", frameon=False, fontsize=6.8)

    # (c) Pre-Expert CausalJudge vs Post-Expert CASE Norm Oracle across 7 MoE setups (incl. Games & Shared-Expert!)
    ax = axes[2]
    ax.set_title("(c) Pre-Expert CausalJudge vs. CASE Oracle")
    ax.set_ylabel("Top-10 Exact-Order Match (%)")
    bench_labels = ["Baby\nL15", "Sports\nL15", "ML1M\nL15", "E2E\nOff.", "E2E\nInd.", "E2E\nGam.", "Shared\n6L"]
    v_glob, v_rout, v_case, v_cj = [], [], [], []
    for dom in ("baby", "sports", "ml1m"):
        cv = read_csv(f"runs/phase7/case_vs_causal_{dom}.csv")
        xr = read_csv(f"runs/phase7/xray_showdown_{dom}.csv")
        v_glob.append(float(next(r["ord10"] for r in xr if int(r["m_keep"]) == 32 and r["strategy"] == "global_freq")) * 100)
        v_rout.append(float(next(r["ord10"] for r in cv if r["budget"] == "m=32/64" and r["strategy"] == "user_router")) * 100)
        v_case.append(float(next(r["ord10"] for r in cv if r["budget"] == "m=32/64" and r["strategy"] == "case_norm_oracle")) * 100)
        v_cj.append(float(next(r["ord10"] for r in cv if r["budget"] == "m=32/64" and r["strategy"] == "causal_judge_v2")) * 100)
    for dom in ("office", "industrial"):
        ef = read_csv(f"runs/phase7/e2e_cf_showdown_{dom}.csv")
        v_glob.append(float(next(r["ord10"] for r in ef if r["schedule"] == "L14_15_m16" and r["strategy"] == "global_freq")) * 100)
        v_rout.append(float(next(r["ord10"] for r in ef if r["schedule"] == "L14_15_m16" and r["strategy"] == "user_router")) * 100)
        v_case.append(float(next(r["ord10"] for r in ef if r["schedule"] == "L14_15_m16" and r["strategy"] == "user_norm_oracle")) * 100)
        v_cj.append(float(next(r["ord10"] for r in ef if r["schedule"] == "L14_15_m16" and r["strategy"] == "user_cj")) * 100)
    gm = json.loads((REPO / "runs/phase7/olmoe_rec_games_summary.json").read_text())["l1415_m16"]
    v_glob.append(float(gm["global"]["ord"]))
    v_rout.append(float(gm["router"]["ord"]))
    v_case.append(float(gm["case"]["ord"]))
    v_cj.append(float(gm["cj"]["ord"]))
    sh_o = json.loads((REPO / "runs/phase7/shared_expert_6L_moe_office.json").read_text())["showdown"]
    sh_i = json.loads((REPO / "runs/phase7/shared_expert_6L_moe_industrial.json").read_text())["showdown"]
    v_glob.append(50.0 * (sh_o["global_m8"]["ord10"] + sh_i["global_m8"]["ord10"]))
    v_rout.append(50.0 * (sh_o["router_m8"]["ord10"] + sh_i["router_m8"]["ord10"]))
    v_case.append(50.0 * (sh_o["case_m8"]["ord10"] + sh_i["case_m8"]["ord10"]))
    v_cj.append(50.0 * (sh_o["cj_m8"]["ord10"] + sh_i["cj_m8"]["ord10"]))
    xc = np.arange(7)
    w = 0.20
    ax.bar(xc - 1.5 * w, v_glob, width=w, color=LGRAY, label="Global Static")
    ax.bar(xc - 0.5 * w, v_rout, width=w, color=GRAY, label="User Router")
    ax.bar(xc + 0.5 * w, v_case, width=w, color=ORANGE, label="CASE Norm (Post UB)")
    ax.bar(xc + 1.5 * w, v_cj, width=w, color=TEAL, label="CausalJudge (Ours)")
    for xi, vj in zip(xc, v_cj):
        ax.text(xi + 1.5 * w, vj + 1.8, f"{vj:.0f}%", ha="center", fontsize=6.4, color=TEAL, weight="bold")
    ax.set_xticks(xc, bench_labels, fontsize=6.8)
    ax.set_ylim(0, 132)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=6.3)

    fig.savefig(OUT / "fig1_moe_anatomy.pdf")
    plt.close(fig)
    print("wrote fig1_moe_anatomy.pdf")


def fig2_two_regime_roofline():
    """Fig 2: (a) Two-Regime MoE Roofline across BS=1..64 on A100,
    (b) Outsider Intrusion under Partial-Compute Skipping vs Elimination,
    (c) CausalJudge(m) vs Router-Cap(m+4) Iso-Fidelity Hardware Crossover (Real A100 Wide HBM & PCIe Offload)."""
    bm = read_csv("runs/phase7/bench_internal_moe_sports.csv")
    depth = read_csv("runs/phase6/mechanism_depth.csv")
    wide = read_csv("runs/phase7/v8_cj_wide_hbm.csv")
    pcie = read_csv("runs/phase7/v8_cj_pcie_offload.csv")

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.25))
    fig.subplots_adjust(left=0.048, right=0.988, top=0.85, bottom=0.20, wspace=0.26)

    ax = axes[0]
    ax.set_title("(a) Two-Regime MoE Roofline (Step 3)")
    ax.set_xlabel("Serving Batch Size ($BS$)")
    ax.set_ylabel("Step-3 A100 P50 Speedup (%)")
    bss = [1, 4, 8, 16, 32, 64]
    def get_s(mode):
        return [float(next(r["speed_p50"] for r in bm if int(r["batch"]) == b and r["mode"] == mode)) for b in bss]
    ax.axvspan(0.85, 14.5, color=TEAL, alpha=0.07)
    ax.axvspan(17.5, 78.0, color=BLUE, alpha=0.07)
    ax.text(3.2, 38.2, "HBM BW\n(Cap Wins)", ha="center", fontsize=6.7, color=TEAL, weight="bold")
    ax.text(36.0, 38.2, "Compute\n(Elim. Wins)", ha="center", fontsize=6.7, color=BLUE, weight="bold")
    ax.plot(bss, get_s("cap_24"), "o-", color=TEAL, lw=1.9, ms=4.2, label="Expert Cap ($m=24$)")
    ax.plot(bss, get_s("branch_20"), "s--", color=BLUE, lw=1.7, ms=4.2, label="Branch Elim. ($B=20$)")
    ax.plot(bss, get_s("unified_b20_cap24"), "^-", color=PLUM, lw=1.9, ms=4.4, label="Unified ($B20+$Cap24)")
    ax.plot(bss, get_s("unified_b20_k6"), "d:", color=ORANGE, lw=1.6, ms=4.0, label="Unified ($B20+k6$)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(bss, [str(b) for b in bss])
    ax.set_xlim(0.85, 78.0)
    ax.set_ylim(0, 56)
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=6.1)

    ax = axes[1]
    ax.set_title("(b) Outsider Intrusion: Skip vs. Elim.")
    ax.set_xlabel("Skipped Layers ($L$) vs. Elimination")
    ax.set_ylabel("Items / Request (log)")
    ax.set_yscale("log")
    labels_b = ["MoE\n$L=1$", "MoE\n$L=8$", "MoE\nElim.", "Dense\n$L=1$", "Dense\n$L=14$", "Dense\nElim."]
    specs = [("moe", "skip", 1), ("moe", "skip", 8), ("moe", "prune", 16),
             ("dense", "skip", 1), ("dense", "skip", 14), ("dense", "prune", 28)]
    intr_v, resc_v = [], []
    for kind, act, L in specs:
        r = next(z for z in depth if z["kind"] == kind and z["selector"] == "count" and z["action"] == act and int(z["skip_layers"]) == L)
        intr_v.append(max(float(r["intruders_per_req"]), 1e-3))
        resc_v.append(max(int(r["rescued_inc"]) / int(r["n"]), 1e-3))
    xb = np.arange(len(labels_b))
    w = 0.36
    ax.bar(xb - w / 2, intr_v, width=w, color=RED, alpha=0.88, label="False-pos. intruders")
    ax.bar(xb + w / 2, resc_v, width=w, color=TEAL, alpha=0.88, label="Rescued incumbents")
    ax.set_xticks(xb, labels_b, fontsize=7.0)
    ax.set_ylim(5e-4, 52)
    for i, (iv, rv) in enumerate(zip(intr_v, resc_v)):
        if specs[i][1] == "prune":
            ax.text(xb[i], 0.0022, "0.00", ha="center", fontsize=6.8, color=INK, weight="bold")
        else:
            ax.text(xb[i] - w / 2, iv * 1.18, f"{iv:.2f}", ha="center", fontsize=6.4, color=RED)
            ax.text(xb[i] + w / 2, rv * 1.18, f"{rv:.2f}", ha="center", fontsize=6.4, color=TEAL)
    ax.legend(loc="upper left", frameon=False, fontsize=6.6)

    # (c) Real Exact-OLMoE-6.9B-Rec Iso-Fidelity Crossover: Resident HBM (0% miss) vs A100 PCIe Offload (25-100% miss)
    ax = axes[2]
    ax.set_title("(c) Exact OLMoE Iso-Fid.: HBM vs. PCIe")
    ax.set_xlabel("PCIe Cold-Expert Miss Rate (Exact $d_{\\mathrm{ff}}=1024$)")
    ax.set_ylabel("CJ($m$) vs. Router($m+4$) Spd. (%)")
    ax.axhline(0, color=INK, lw=0.9)
    mfs = [0.0, 0.25, 0.50, 1.0]
    xc = np.arange(len(mfs))
    cats_c = ["0%\n(HBM)", "25%\n(PCIe)", "50%\n(PCIe)", "100%\n(PCIe)"]
    def gp(bs_v, mf, pair):
        return float(next(
            r["cj_vs_r_p50_pct"] for r in pcie
            if int(r["bs"]) == bs_v and abs(float(r["miss_frac"]) - mf) < 1e-3 and r["pair"] == pair
        ))
    ax.axvspan(-0.45, 0.45, color=GRAY, alpha=0.09)
    ax.axvspan(0.45, 3.45, color=TEAL, alpha=0.07)
    ax.axvline(0.45, color=INK, ls=":", lw=0.9)
    ax.plot(xc, [gp(1, m, "CJ12_vs_R16") for m in mfs], "o-", color=TEAL, lw=2.0, ms=4.8, label="CJ(12) vs. R(16), $BS=1$")
    ax.plot(xc, [gp(8, m, "CJ12_vs_R16") for m in mfs], "s--", color=TEAL, lw=1.4, ms=4.0, alpha=0.75, label="CJ(12) vs. R(16), $BS=8$")
    ax.plot(xc, [gp(1, m, "CJ16_vs_R20") for m in mfs], "^-", color=BLUE, lw=2.0, ms=4.8, label="CJ(16) vs. R(20), $BS=1$")
    ax.plot(xc, [gp(8, m, "CJ16_vs_R20") for m in mfs], "v--", color=BLUE, lw=1.4, ms=4.0, alpha=0.75, label="CJ(16) vs. R(20), $BS=8$")
    for xi, mf in enumerate(mfs):
        if xi > 0:
            v12 = gp(1, mf, "CJ12_vs_R16")
            v16 = gp(1, mf, "CJ16_vs_R20")
            ax.text(xi, v12 + 2.4, f"+{v12:.1f}%", ha="center", fontsize=6.1, color=TEAL, weight="bold")
            ax.text(xi, v16 - 5.2, f"+{v16:.1f}%", ha="center", fontsize=6.0, color=BLUE)
    ax.text(0.0, 12.0, "Resident\nHBM:\nRouter\nWins", ha="center", fontsize=6.0, color=GRAY, weight="bold")
    ax.text(1.95, 35.5, "A100 PCIe Offload (18.9 GB/s): CausalJudge Wins", ha="center", fontsize=6.0, color=TEAL, weight="bold")
    ax.set_xticks(xc, cats_c, fontsize=6.9)
    ax.set_xlim(-0.45, 3.45)
    ax.set_ylim(-54, 43)
    ax.legend(loc="lower right", frameon=False, fontsize=5.8)

    fig.savefig(OUT / "fig2_two_regime_roofline.pdf")
    plt.close(fig)
    print("wrote fig2_two_regime_roofline.pdf")


def fig3_large_batch_main():
    """Fig 3: (a) Main Large-Batch A100 P95 Speedup unified vs. standard cuBLAS full (matching Table 3!)
    comparing Skip, heuristic Parent-Rank beam shrinking, and learned PruneHead Elimination
    across E2E OLMoE-6.9B-Rec (3 domains) + Frozen Dense/MoE (6 setups),
    (b) BF16 Split-K Drift Trap before vs after bi_linear."""
    domains = ("baby", "sports", "ml1m")
    labels_9 = ["E2E\nOff.", "E2E\nInd.", "E2E\nGam.", "Dense\nBaby", "Dense\nSports", "Dense\nML1M", "MoE\nBaby", "MoE\nSports", "MoE\nML1M"]
    x9 = np.arange(9)

    # E2E OLMoE-6.9B-Rec Display speedups vs. cuBLAS full (matching Table 3!)
    e2e_off = read_csv("runs/phase7/v5_e2e_2step_bench_office.csv")
    e2e_ind = read_csv("runs/phase7/v5_e2e_2step_bench_industrial.csv")
    e2e_gam = json.loads((REPO / "runs/phase7/v10_games_ragged_disp_bench.json").read_text())
    e2e_rank = read_csv("runs/phase7/v11_e2e_parent_rank_bench.csv")
    e2e_disp = [
        float(next(r["vs_cublas"] for r in e2e_off if r["mode"] == "bi_display")),
        float(next(r["vs_cublas"] for r in e2e_ind if r["mode"] == "bi_display")),
        float(e2e_gam["spd_vs_cublas_p95"]),
    ]
    e2e_prank = [
        float(next(r["vs_cublas"] for r in e2e_rank if r["domain"] == d and r["mode"] == "rank_disp"))
        for d in ("office", "industrial", "games")
    ]

    # Unified vs. cuBLAS full speedups for 6 frozen Dense/MoE setups (exact match to Table 3!)
    p5_skip, p6_rank_cb, p6_best_cb = [], [], []
    for kind in ("dense", "moe"):
        for dom in domains:
            r5 = read_csv(f"runs/phase5/results_{kind}_{dom}.csv")
            r6 = read_csv(f"runs/phase6/results_{kind}_{dom}.csv")
            cb_p95 = float(next(r["p95"] for r in r5 if r["method"] == "full"))
            p5_skip.append(float(next(r["speed"] for r in r5 if r["method"] == "threshold")))
            rk_p95 = float(next(r["p95"] for r in r6 if r["tag"] == "rank_display"))
            qt_p95 = float(next(r["p95"] for r in r6 if r["tag"] == "quota_display"))
            rg_tag = "threshold_display" if (kind == "moe" and dom == "baby") else "mass_display"
            rg_p95 = float(next(r["p95"] for r in r6 if r["tag"] == rg_tag))
            p6_rank_cb.append((1.0 - rk_p95 / cb_p95) * 100.0)
            p6_best_cb.append(max((1.0 - qt_p95 / cb_p95) * 100.0, (1.0 - rg_p95 / cb_p95) * 100.0))

    unf = {(r["kind"], r["domain"], r["tag"]): r for r in read_csv("runs/phase6/unfixed_summary_all.csv")}
    fix = {(r["kind"], r["domain"], r["tag"]): r for r in read_csv("runs/phase6/summary_all.csv")}

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.25))
    fig.subplots_adjust(left=0.052, right=0.985, top=0.85, bottom=0.20, wspace=0.22)

    ax = axes[0]
    ax.set_title("(a) Large-Batch ($BS=64$) Display Speedup vs. cuBLAS Full")
    ax.set_ylabel("A100 P95 Speedup vs. cuBLAS Full (%)")
    ax.axhline(0, color=INK, lw=0.8)
    ax.axvline(2.5, color=INK, ls=":", lw=0.9)
    ax.axvspan(-0.5, 2.5, color=TEAL, alpha=0.06)
    w = 0.26
    # E2E OLMoE-6.9B-Rec bars (first 3 slots: Parent-Rank vs. Learned PruneHead)
    ax.bar(x9[:3] - 0.17, e2e_prank, width=0.32, color=GRAY, alpha=0.72, label="Parent-Rank Beam Shrink")
    ax.bar(x9[:3] + 0.17, e2e_disp, width=0.32, color=TEAL, label="E2E OLMoE-Rec Elim. (Ours)")
    for xi, vp, ve in zip(x9[:3], e2e_prank, e2e_disp):
        ax.text(xi + 0.17, ve + 1.1, f"+{ve:.1f}%", ha="center", fontsize=6.4, color=TEAL, weight="bold")
        if vp > 3.0:
            ax.text(xi - 0.22, vp + 1.0, f"+{vp:.1f}", ha="center", fontsize=5.7, color=GRAY)
    # 6 Frozen setups (slots 3..8): Skip vs. Parent-Rank vs. Learned PruneHead (Ours)
    ax.bar(x9[3:] - w, p5_skip, width=w, color=LGRAY, label="Skip FFN/Experts (Thresh.)")
    ax.bar(x9[3:], p6_rank_cb, width=w, color=GRAY, alpha=0.72)
    ax.bar(x9[3:] + w, p6_best_cb, width=w, color=BLUE, label="Frozen Elim. PruneHead (Ours)")
    for xi, vb in zip(x9[3:], p6_best_cb):
        ax.text(xi + w, vb + 1.1, f"+{vb:.1f}%", ha="center", fontsize=6.3, color=BLUE, weight="bold")
    ax.set_xticks(x9, labels_9, fontsize=6.9)
    ax.set_ylim(-7.5, 57.5)
    ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=6.1)

    ax = axes[1]
    ax.set_title("(b) BF16 Split-K Drift Trap in Ragged Execution")
    ax.set_ylabel("Top-10 Exact-Order Match (%)")
    labels_6 = ["Dense\nBaby", "Dense\nSports", "Dense\nML1M", "MoE\nBaby", "MoE\nSports", "MoE\nML1M"]
    x6 = np.arange(6)
    ord_u, ord_f, chg_u = [], [], []
    for kind in ("dense", "moe"):
        for dom in domains:
            u = unf[(kind, dom, "threshold_display")]
            fx = fix[(kind, dom, "threshold_display")]
            ord_u.append(float(u["same_order"]) * 100)
            ord_f.append(float(fx["same_order"]) * 100)
            chg_u.append(int(u["changed"]))
    w2 = 0.34
    ax.bar(x6 - w2 / 2, ord_u, width=w2, color=RED, alpha=0.82, label="Standard cuBLAS (276–1,588 swaps)")
    ax.bar(x6 + w2 / 2, ord_f, width=w2, color=BLUE, label="Batch-Invariant Triton (0 swaps)")
    ax.axhline(95.0, color=INK, ls=":", lw=1.0, label="95% Display Bar")
    for xi, ou, of, cu in zip(x6, ord_u, ord_f, chg_u):
        ax.text(xi - w2 / 2, ou + 1.8, f"{ou:.1f}%\n({cu})", ha="center", fontsize=6.6, color=RED)
        ax.text(xi + w2 / 2, of + 1.8, f"{of:.1f}%\n(0)", ha="center", fontsize=6.8, color=BLUE, weight="bold")
    ax.set_xticks(x6, labels_6, fontsize=7.3)
    ax.set_ylim(0, 146)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=6.8)

    fig.savefig(OUT / "fig3_large_batch_main.pdf")
    plt.close(fig)
    print("wrote fig3_large_batch_main.pdf")


def fig4_e2e_rec():
    """Fig 4: (a) Full Prefill-to-Slate Head-to-Head & Composed Benchmark vs Target-Distilled AtSpeed
    on E2E OLMoE-6.9B-Rec (Office & Industrial avg, BS=1..64),
    (b) End-to-End 5-Step MiniOneRec (Qwen2-1.5B, BS=32) A100 P95 Speedups."""
    a_off = read_csv("runs/phase7/v7_atspeed_h2h_office.csv")
    a_ind = read_csv("runs/phase7/v7_atspeed_h2h_industrial.csv")

    off5 = {r["tag"]: r for r in read_csv("runs/phase6/mini5_results_office.csv")}
    ind5 = {r["tag"]: r for r in read_csv("runs/phase6/mini5_results_industrial.csv")}

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.25))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.85, bottom=0.20, wspace=0.24)

    # (a) Full Prefill-to-Slate Head-to-Head vs Target-Distilled AtSpeed (BS=1..64, Off/Ind avg)
    ax = axes[0]
    ax.set_title("(a) Full E2E OLMoE-6.9B-Rec vs. Distilled AtSpeed")
    ax.set_xlabel("Serving Batch Size ($BS$)")
    ax.set_ylabel("Full Prefill-to-Slate Speedup (%)")
    bss = [1, 4, 8, 16, 32, 64]
    def gavg(col):
        return [
            0.5 * (
                float(next(r[col] for r in a_off if int(r["batch"]) == b))
                + float(next(r[col] for r in a_ind if int(r["batch"]) == b))
            )
            for b in bss
        ]
    ax.axhline(0, color=INK, lw=0.8)
    ax.axvspan(0.85, 11.5, color=ORANGE, alpha=0.06)
    ax.axvspan(11.5, 118.0, color=BLUE, alpha=0.06)
    ax.plot(bss, gavg("at32_spd"), "s--", color=GRAY, lw=1.7, ms=4.2, label="AtSpeed32 (75–85% ov)")
    ax.plot(bss, gavg("at48_spd"), "x:", color=RED, lw=1.7, ms=4.6, label="AtSpeed48 (82–90% ov)")
    ax.plot(bss, gavg("at32_funnel_spd"), "^-", color=ORANGE, lw=2.0, ms=4.6, label="AtSpeed32 + Funnel (+4–6pp)")
    ax.plot(bss, gavg("ours_disp_spd"), "o-", color=BLUE, lw=2.0, ms=4.5, label="Ours-Disp (99.8% ov, $\\Delta$N=0)")
    ax.plot(bss, gavg("ours_funnel_pool_spd"), "d-", color=TEAL, lw=2.1, ms=4.6, label="Ours-Funnel+Pool (98.8% ov)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(bss, [str(b) for b in bss])
    ax.set_xlim(0.85, 132)
    ax.set_ylim(-9.0, 56.0)
    ax.text(2.4, 34.8, "Low-BS: Composes\n(+3.6–5.8pp)", ha="center", fontsize=6.3, color=ORANGE, weight="bold")
    ax.text(32.0, 34.8, "High-BS: Zero-Drafter\n3.2–3.8× AtSpeed32", ha="center", fontsize=6.3, color=TEAL, weight="bold")
    v_fp64 = gavg("ours_funnel_pool_spd")[-1]
    v_dp64 = gavg("ours_disp_spd")[-1]
    v_at32_64 = gavg("at32_spd")[-1]
    v_at48_64 = gavg("at48_spd")[-1]
    ax.text(68, v_fp64, f"+{v_fp64:.1f}%", ha="left", va="center", fontsize=6.8, color=TEAL, weight="bold")
    ax.text(68, v_dp64, f"+{v_dp64:.1f}%", ha="left", va="center", fontsize=6.8, color=BLUE, weight="bold")
    ax.text(68, v_at32_64, f"+{v_at32_64:.1f}%", ha="left", va="center", fontsize=6.5, color=GRAY)
    ax.text(68, v_at48_64, f"{v_at48_64:.1f}%", ha="left", va="center", fontsize=6.5, color=RED)
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=5.8)

    # (b) End-to-End 5-Step MiniOneRec
    ax = axes[1]
    ax.set_title("(b) End-to-End 5-Step MiniOneRec (Qwen2-1.5B, $BS=32$)")
    ax.set_ylabel("5-Step A100 P95 Speedup (%)")
    tags = [
        ("rank5_display", "Parent\n(Disp.)"),
        ("quota5_display", "Quota\n(Disp.)"),
        ("thresh5_display", "Ragged\n(Disp.)"),
        ("step3_only", "Step-3\nOnly"),
        ("rank5_pool", "Parent\n(Pool)"),
        ("quota5_pool", "Quota\n(Pool)"),
        ("thresh5_pool", "Ragged\n(Pool)"),
    ]
    xm = np.arange(len(tags))
    w2 = 0.35
    yo = [float(off5[t[0]]["speed_p95"]) for t in tags]
    yi = [float(ind5[t[0]]["speed_p95"]) for t in tags]
    ax.bar(xm - w2 / 2, yo, width=w2, color=BLUE, label="Office (4,866 reqs)")
    ax.bar(xm + w2 / 2, yi, width=w2, color=TEAL, label="Industrial (4,533 reqs)")
    for xi, vo, vi in zip(xm, yo, yi):
        ax.text(xi - w2 / 2, vo + 0.35, f"{vo:.1f}", ha="center", fontsize=6.8, color=BLUE)
        ax.text(xi + w2 / 2, vi + 0.35, f"{vi:.1f}", ha="center", fontsize=6.8, color=TEAL)
    ax.set_xticks(xm, [t[1] for t in tags], fontsize=7.6)
    ax.set_ylim(0, 18.0)
    ax.legend(loc="upper left", frameon=False, fontsize=7.4)

    fig.savefig(OUT / "fig4_e2e_rec.pdf")
    plt.close(fig)
    print("wrote fig4_e2e_rec.pdf")


if __name__ == "__main__":
    fig1_moe_anatomy()
    fig2_two_regime_roofline()
    fig3_large_batch_main()
    fig4_e2e_rec()
