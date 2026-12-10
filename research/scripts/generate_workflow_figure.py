"""Generate Figure 1 (Methodology & Capacity-Graded Audit Workflow) at 300 DPI.

Saves to research/docs/figures/fig0_methodology_workflow.png so existing
fig1–fig3 filenames remain unchanged for the notebook and presentation deck.
"""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures" / "fig0_methodology_workflow.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

fig, ax = plt.subplots(figsize=(10.5, 4.35))
ax.set_xlim(0, 10.5)
ax.set_ylim(0, 4.35)
ax.axis("off")

# Color palette (clean journal blues, slates, amber highlight)
C_NAVY = "#1B365D"
C_BLUE_BG = "#EEF3FA"
C_BLUE_BD = "#3B6EA5"
C_TEAL_BG = "#EAF5F2"
C_TEAL_BD = "#2A7F6E"
C_AMB_BG = "#FDF3E7"
C_AMB_BD = "#C27803"
C_RED_BG = "#FCEEEE"
C_RED_BD = "#B83A3A"
C_GRY_BG = "#F5F6F8"
C_GRY_BD = "#64748B"

def box(x, y, w, h, title, lines, bg, bd, title_color=None):
    rect = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor=bg, edgecolor=bd, linewidth=1.25,
    )
    ax.add_patch(rect)
    tc = title_color or bd
    ax.text(x + w / 2, y + h - 0.16, title,
            ha="center", va="top", fontsize=8.4, fontweight="bold", color=tc)
    body_y = y + h - 0.37
    for ln in lines:
        ax.text(x + 0.10, body_y, ln,
                ha="left", va="top", fontsize=7.4, color="#1E293B")
        body_y -= 0.21

def arrow(x1, y1, x2, y2, color="#334155"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3",
        color=color, linewidth=1.25, mutation_scale=1.0,
    )
    ax.add_patch(arr)

# Title banner
ax.text(5.25, 4.18,
        "Capacity-Graded Benchmark Audit & Genomic Language Model Evaluation Pipeline",
        ha="center", va="center", fontsize=10.5, fontweight="bold", color=C_NAVY)

# Stage headers
stages = [
    (0.15, 2.25, "1. Benchmark Inputs"),
    (2.65, 2.35, "2. Integrity & Control Checks"),
    (5.25, 2.55, "3. Capacity-Graded Model Ladder"),
    (8.05, 2.30, "4. Paired Evaluation"),
]
for sx, sw, st in stages:
    ax.text(sx + sw / 2, 3.85, st, ha="center", va="center",
            fontsize=8.3, fontweight="bold", color="#334155")

# Column 1: Datasets
box(0.15, 2.45, 2.25, 1.22,
    "Enhancer Benchmarks (200 bp)",
    ["• iEnhancer-2L Layer 1 (2,968 / 400)",
     "• iEnhancer-2L Layer 2 (1,484 / 200)",
     "• Cross-checked across 3 public repos"],
    C_BLUE_BG, C_BLUE_BD)

box(0.15, 1.15, 2.25, 1.12,
    "DNA Methylation (41 nt)",
    ["• iDNA-MS: 5hmC (H. sapiens)",
     "• iDNA-MS: 6mA (H. sapiens)",
     "• iDNA-MS: 4mC (S. cerevisiae)"],
    C_TEAL_BG, C_TEAL_BD)

box(0.15, 0.15, 2.25, 0.85,
    "Promoter Control (chr22)",
    ["• EPDnew hg19 TSS positives",
     "• 3-mer shuffled negatives (shuf3)"],
    C_GRY_BG, C_GRY_BD)

# Column 2: Integrity & Control Checks
box(2.65, 2.45, 2.35, 1.22,
    "Leakage & Similarity Audit",
    ["• Exact train ∩ test string overlap",
     "• 8-mer Jaccard sweep (Eq. 3)",
     "• Parallel raw vs. dedup. splits",
     "  (100/100 strong enhancers leaked)"],
    C_RED_BG, C_RED_BD)

box(2.65, 1.15, 2.35, 1.12,
    "Composition Ceiling Check",
    ["• 1-param GC fraction (Eq. 1)",
     "• 67-param LR (64 3-mers + GC",
     "  + CpG O/E + AT-skew)"],
    C_AMB_BG, C_AMB_BD)

box(2.65, 0.15, 2.35, 0.85,
    "Pair-Grouped Folding",
    ["• Coupled (pos, shuf3) kept in",
     "  same fold (0.2372 → 0.5000)"],
    C_GRY_BG, C_GRY_BD)

# Column 3: Capacity-Graded Model Ladder
box(5.25, 2.90, 2.55, 0.77,
    "Rung 1: Composition Baselines",
    ["• 1-param GC | 67-param L2 LR",
     "• Order-blind memorisation floor"],
    C_AMB_BG, C_AMB_BD)

box(5.25, 2.00, 2.55, 0.78,
    "Rung 2: 1D CNN (Scratch)",
    ["• 264K params (128 filters)",
     "• 1.17M width-matched comparator"],
    C_BLUE_BG, C_BLUE_BD)

box(5.25, 1.05, 2.55, 0.83,
    "Rung 3: Compact LOGO (0.91M)",
    ["• 2-layer ALBERT, 3-mer, chr22 MLM",
     "• [CLS] vs. Pooled head (Eq. 2)"],
    C_TEAL_BG, C_TEAL_BD)

box(5.25, 0.15, 2.55, 0.78,
    "Rung 4: Foundation Model (53.5M)",
    ["• Nucleotide Transformer v2 50M",
     "• 6-mer multi-species; both heads"],
    C_GRY_BG, C_GRY_BD)

# Column 4: Paired Evaluation
box(8.05, 2.10, 2.30, 1.57,
    "Controlled Protocol",
    ["• Identical folds across all arms",
     "• 5 seeds (42–46); 10-fold CV",
     "• Label budgets: 100, 250, 500, full",
     "• RTX 5060 8 GB, PyTorch 2.13",
     "• Explicit degenerate-fold count"],
    C_BLUE_BG, C_BLUE_BD)

box(8.05, 0.15, 2.30, 1.78,
    "Statistical Outputs",
    ["• AUROC, AUPRC, MCC (Eq. 4–5)",
     "• Paired Δ = raw − dedup",
     "• Exact 1-sided sign test (Eq. 6)",
     "• Ranking-inversion test",
     "• Pretraining vs. scratch transfer",
     "• Reproducible notebook + splits"],
    C_TEAL_BG, C_TEAL_BD)

# Connecting arrows
arrow(2.40, 3.06, 2.65, 3.06)
arrow(2.40, 1.71, 2.65, 1.71)
arrow(2.40, 0.57, 2.65, 0.57)

arrow(5.00, 3.06, 5.25, 3.25)
arrow(5.00, 2.85, 5.25, 2.39)
arrow(5.00, 1.71, 5.25, 1.46)
arrow(5.00, 0.57, 5.25, 0.54)

arrow(7.80, 3.28, 8.05, 3.10)
arrow(7.80, 2.39, 8.05, 2.65)
arrow(7.80, 1.46, 8.05, 1.30)
arrow(7.80, 0.54, 8.05, 0.70)

arrow(9.20, 2.10, 9.20, 1.93)

plt.tight_layout(pad=0.15)
fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
print("Saved:", OUT, OUT.stat().st_size, "bytes")
