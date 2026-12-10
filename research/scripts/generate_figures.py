#!/usr/bin/env python
"""Generate 3 publication-grade (300 DPI) figures for the P8 Research Report / Manuscript.

Outputs under research/docs/figures/:
  1. fig1_enhancer_leakage_audit.png     -- iEnhancer-2L Layer 1 & Layer 2: Dedup vs. Raw leakage inflation + 1-param GC bar
  2. fig2_promoter_architecture_ladder.png -- chr22 shuf3 promoters: Composition -> LOGO Rungs A-D -> 1D CNN -> NT-v2 50M
  3. fig3_low_label_curves.png           -- 2x2 low-label sample-efficiency curves (100/250/500/full) across 4 external tasks
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXT_DIR = ROOT / "runs" / "external_validation"
P2_DIR = ROOT / "runs" / "priority2_ntv2"
FIG_DIR = ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def _mean_sd(d: dict, metric: str = "auroc") -> tuple[float, float]:
    vals = [v[metric] for v in d.values()]
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, sd


def make_fig1() -> None:
    ext = json.loads((EXT_DIR / "external_validation.json").read_text(encoding="utf-8"))
    l1_raw = json.loads((EXT_DIR / "enhancer_raw.json").read_text(encoding="utf-8"))
    l2_dedup = json.loads((EXT_DIR / "enhancer_layer2_dedup.json").read_text(encoding="utf-8"))
    l2_raw = json.loads((EXT_DIR / "enhancer_layer2_raw.json").read_text(encoding="utf-8"))

    arms = [
        ("comp67", "67p Comp LR"),
        ("logo_pretrained_cls", "LOGO [CLS]"),
        ("logo_pretrained_pooled_linear", "LOGO Pooled"),
        ("logo_scratch_pooled_linear", "Scratch Pooled"),
        ("cnn_1d_baseline", "1D CNN"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=False)
    panels = [
        (
            axes[0],
            "A. Enhancer Layer 1 (Enhancer vs. Non-Enhancer)\n100/400 test seqs verbatim in raw train (25%)",
            ext["tasks"]["enhancer_layer1"]["budgets"]["full"],
            l1_raw["tasks"]["enhancer_layer1"]["budgets"]["full"],
            [
                (0.8148, "1-param GC only (0.8148)", "#d97706", "--"),
                (0.8173, "iEnhancer-EL pub. (0.8173)", "#4b5563", ":"),
                (0.7704, "Tan et al. 2019 pub. (0.7704)", "#9ca3af", "-."),
            ],
            (0.74, 0.900),
        ),
        (
            axes[1],
            "B. Enhancer Layer 2 (Strong vs. Weak Enhancer)\n100/200 test seqs verbatim in raw train (50%)",
            l2_dedup["tasks"]["enhancer_layer2"]["budgets"]["full"],
            l2_raw["tasks"]["enhancer_layer2"]["budgets"]["full"],
            [
                (0.6231, "1-param GC only (0.6231)", "#d97706", "--"),
                (0.6714, "Tan et al. 2019 pub. (0.6714)", "#9ca3af", "-."),
            ],
            (0.55, 0.98),
        ),
    ]

    x = np.arange(len(arms))
    w = 0.36
    for ax, title, d_dedup, d_raw, refs, ylim in panels:
        m_ded, s_ded = zip(*[_mean_sd(d_dedup[k]) for k, _ in arms])
        m_raw, s_raw = zip(*[_mean_sd(d_raw[k]) for k, _ in arms])

        b1 = ax.bar(x - w / 2, m_ded, w, yerr=s_ded, capsize=3, label="Deduplicated train (0 leaked)", color="#2563eb", alpha=0.88)
        b2 = ax.bar(x + w / 2, m_raw, w, yerr=s_raw, capsize=3, label="Raw published train (100 leaked)", color="#dc2626", alpha=0.85)

        for yref, lbl, col, ls in refs:
            ax.axhline(yref, color=col, linestyle=ls, linewidth=1.3, label=lbl)

        for i in range(len(arms)):
            delta = m_raw[i] - m_ded[i]
            ymax = max(m_ded[i] + s_ded[i], m_raw[i] + s_raw[i])
            ax.text(
                x[i], ymax + 0.004, f"{delta:+.3f}",
                ha="center", va="bottom", fontsize=8.5,
                fontweight="bold" if abs(delta) >= 0.025 else "normal",
                color="#b91c1c" if delta >= 0.025 else "#374151",
            )

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in arms], rotation=18, ha="right")
        ax.set_ylabel("Independent Test AUROC (5-seed mean ± SD)")
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        # Upper left: the tallest bars are on the right in both panels, and the
        # extra headroom above keeps the box clear of the delta annotations.
        ax.legend(fontsize=7.8, loc="upper left", framealpha=0.95)

    fig.suptitle("iEnhancer-2L Benchmark Audit: Composition Shortcut & Verbatim Train/Test Leakage", fontsize=13, fontweight="bold", y=1.02)
    out = FIG_DIR / "fig1_enhancer_leakage_audit.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig2() -> None:
    p2 = json.loads((P2_DIR / "ntv2_comparator.json").read_text(encoding="utf-8"))
    nt_cls_auc, _ = _mean_sd(p2["promoters_shuf3"]["ntv2_cls_linear"], "auroc")
    nt_cls_mcc, _ = _mean_sd(p2["promoters_shuf3"]["ntv2_cls_linear"], "mcc")
    nt_pool_auc, _ = _mean_sd(p2["promoters_shuf3"]["ntv2_pooled_linear"], "auroc")
    nt_pool_mcc, _ = _mean_sd(p2["promoters_shuf3"]["ntv2_pooled_linear"], "mcc")

    rows = [
        ("Composition LR (67 coefficients + intercept)", 0.5000, 0.0000, "#9ca3af"),
        ("LOGO Pretrained [CLS] (0.91M, MLM 0.154)", 0.6411, 0.1983, "#60a5fa"),
        ("LOGO Scratch Pooled MLP* (1.10M, 15/50 col)", 0.6938, 0.2795, "#93c5fd"),
        ("LOGO Pretrained Pooled Linear (0.91M, Rung C)", 0.7775, 0.4116, "#2563eb"),
        ("Rung D Parallel Hybrid (1.17M)", 0.8359, 0.4951, "#7c3aed"),
        ("1D CNN Baseline (0.26M, scratch)", 0.8888, 0.6024, "#f59e0b"),
        ("1D CNN Width-Matched (1.17M, scratch)", 0.9131, 0.6500, "#d97706"),
        ("NT-v2 50M [CLS] Linear (53.5M, whole-genome)", nt_cls_auc, nt_cls_mcc, "#10b981"),
        ("NT-v2 50M Pooled Linear (53.5M, Rung C head)", nt_pool_auc, nt_pool_mcc, "#047857"),
    ]

    labels = [r[0] for r in rows]
    aucs = [r[1] for r in rows]
    mccs = [r[2] for r in rows]
    cols = [r[3] for r in rows]
    y = np.arange(len(rows))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), sharey=True, gridspec_kw={"width_ratios": [1.15, 1.0]})

    ax1.barh(y, aucs, color=cols, alpha=0.9, height=0.65)
    ax1.axvline(0.5, color="#6b7280", linestyle=":", linewidth=1.0)
    for i, v in enumerate(aucs):
        ax1.text(v + 0.008, i, f"{v:.4f}", va="center", fontsize=8.8, fontweight="bold" if i in (3, 6, 8) else "normal")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.set_xlabel("AUROC (10-fold pair-grouped CV)")
    ax1.set_xlim(0.45, 1.05)
    ax1.set_title("AUROC")
    ax1.grid(axis="x", linestyle=":", alpha=0.45)

    ax2.barh(y, mccs, color=cols, alpha=0.9, height=0.65)
    for i, v in enumerate(mccs):
        ax2.text(v + 0.012, i, f"{v:.4f}", va="center", fontsize=8.8, fontweight="bold" if i in (3, 6, 8) else "normal")
    ax2.set_xlabel("Matthews Correlation Coefficient (MCC)")
    ax2.set_xlim(0.0, 0.92)
    ax2.set_title("MCC")
    ax2.grid(axis="x", linestyle=":", alpha=0.45)

    fig.suptitle("Chr22 Trinucleotide-Shuffled Promoters (shuf3): Full Architecture & Pretraining Ladder", fontsize=12.5, fontweight="bold", y=1.01)
    fig.text(0.01, -0.03, "*Scratch control on promoters uses an MLP head (15/50 collapsed folds); NT-v2 50M runs are 3 seeds (30 folds, 0/30 collapsed); all other arms are 5 seeds (50 folds).", fontsize=8, color="#4b5563")
    out = FIG_DIR / "fig2_promoter_architecture_ladder.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig3() -> None:
    ext = json.loads((EXT_DIR / "external_validation.json").read_text(encoding="utf-8"))
    p2 = json.loads((P2_DIR / "ntv2_comparator.json").read_text(encoding="utf-8"))

    tasks = [
        ("enhancer_layer1", "Enhancer Layer 1 (200 bp, dedup)"),
        ("methyl_5hmC_Hsapiens", "DNA Methylation 5hmC H.sapiens (41 nt)"),
        ("methyl_6mA_Hsapiens", "DNA Methylation 6mA H.sapiens (41 nt)"),
        ("methyl_4mC_Scerevisiae", "DNA Methylation 4mC S.cerevisiae (41 nt)"),
    ]
    budgets = ["100", "250", "500", "full"]
    x_pos = np.arange(len(budgets))

    styles = [
        ("comp67", "67p Comp LR", "#6b7280", ":", "s"),
        ("logo_pretrained_pooled_linear", "LOGO Pretrained Pooled (0.9M)", "#2563eb", "-", "o"),
        ("logo_scratch_pooled_linear", "LOGO Scratch Pooled (0.9M)", "#0891b2", "--", "^"),
        ("cnn_1d_baseline", "1D CNN (0.26M)", "#d97706", "-.", "D"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.2), sharex=True)
    for ax, (tkey, title) in zip(axes.flat, tasks):
        tb = ext["tasks"][tkey]["budgets"]
        for akey, albl, col, ls, mk in styles:
            ys, es = [], []
            for b in budgets:
                m, sd = _mean_sd(tb[b][akey])
                ys.append(m); es.append(sd)
            ax.errorbar(x_pos, ys, yerr=es, label=albl, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=5.5, capsize=3)

        # NT-v2 50M Pooled
        nt_xs, nt_ys, nt_es, col_pts = [], [], [], []
        p2_tb = p2["external"][tkey]["budgets"]
        for i, b in enumerate(budgets):
            if b in p2_tb and "ntv2_pooled_linear" in p2_tb[b]:
                d = p2_tb[b]["ntv2_pooled_linear"]
                m, sd = _mean_sd(d)
                nt_xs.append(i); nt_ys.append(m); nt_es.append(sd)
                if any(v.get("collapsed") for v in d.values()):
                    col_pts.append((i, m))
        ax.errorbar(nt_xs, nt_ys, yerr=nt_es, label="NT-v2 50M Pooled (53.5M)", color="#059669", linestyle="-", marker="P", linewidth=2.0, markersize=6.5, capsize=3)
        if col_pts:
            cx, cy = zip(*col_pts)
            ax.scatter(cx, cy, s=95, facecolors="none", edgecolors="#dc2626", linewidths=1.8, zorder=10, label="Contains collapsed seed(s)")

        ax.set_title(title)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(budgets)
        ax.set_ylabel("Test AUROC (mean ± SD)")
        ax.grid(True, linestyle=":", alpha=0.45)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    # Deduplicate legend entries while preserving order
    seen = {}
    for h, l in zip(handles, labels):
        seen.setdefault(l, h)
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=3, frameon=True, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Low-Label Sample-Efficiency Curves Across 4 Independent DNA Benchmarks (100 / 250 / 500 / full)", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.06, 1, 0.96])
    out = FIG_DIR / "fig3_low_label_curves.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
