"""Build the P8 examiner presentation from verified report numbers.

Every figure on these slides is traceable to research/docs/P8_JOURNAL_REPORT.md
or to a run artefact under research/runs/. Nothing is written from memory.
"""
import sys
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

OUT = Path(sys.argv[1])
FIGS = Path(sys.argv[2])

# ---- palette ------------------------------------------------------------
INK     = RGBColor(0x1A, 0x1A, 0x1A)
MUTED   = RGBColor(0x5A, 0x5F, 0x66)
ACCENT  = RGBColor(0x1F, 0x4E, 0x79)   # deep blue
WARN    = RGBColor(0xB0, 0x2A, 0x2A)   # the red used in the figures
GOOD    = RGBColor(0x1C, 0x6B, 0x4A)
RULE    = RGBColor(0xD4, 0xD8, 0xDD)
BG      = RGBColor(0xFF, 0xFF, 0xFF)
BAND    = RGBColor(0xF2, 0xF5, 0xF8)
HEAD    = "Calibri"
BODY    = "Calibri"

W, H = Inches(13.333), Inches(7.5)
M = Inches(0.62)                      # side margin
CW = W - 2 * M                        # content width

prs = Presentation()
prs.slide_width, prs.slide_height = W, H
BLANK = prs.slide_layouts[6]


def slide():
    s = prs.slides.add_slide(BLANK)
    bg = s.shapes.add_shape(1, 0, 0, W, H)          # MSO_SHAPE.RECTANGLE == 1
    bg.fill.solid(); bg.fill.fore_color.rgb = BG
    bg.line.fill.background(); bg.shadow.inherit = False
    return s


def box(s, x, y, w, h, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = s.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    tf.paragraphs[0].alignment = align
    return tf


def para(tf, text, size=18, bold=False, color=INK, font=BODY, space_after=8,
         align=None, first=False, italic=False, space_before=0, line=None):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.space_after = Pt(space_after)
    p.space_before = Pt(space_before)
    if line:
        p.line_spacing = line
    if align is not None:
        p.alignment = align
    r = p.add_run(); r.text = text
    f = r.font
    f.size, f.bold, f.italic, f.name = Pt(size), bold, italic, font
    f.color.rgb = color
    return p


def rich(tf, chunks, size=18, space_after=8, bullet=False, align=None,
         space_before=0, first=False):
    """chunks: list of (text, bold, color) tuples rendered in one paragraph."""
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.space_after = Pt(space_after); p.space_before = Pt(space_before)
    if align is not None:
        p.alignment = align
    if bullet:
        chunks = [("•   ", False, MUTED)] + list(chunks)
    for text, bold, color in chunks:
        r = p.add_run(); r.text = text
        r.font.size, r.font.bold, r.font.name = Pt(size), bold, BODY
        r.font.color.rgb = color
    return p


def title(s, text, kicker=None):
    y = Inches(0.42)
    if kicker:
        tf = box(s, M, y, CW, Inches(0.3))
        para(tf, kicker.upper(), size=12, bold=True, color=ACCENT, font=HEAD,
             space_after=2, first=True)
        y = Inches(0.74)
    tf = box(s, M, y, CW, Inches(0.8))
    para(tf, text, size=30, bold=True, color=INK, font=HEAD, space_after=0,
         first=True, line=0.95)
    ry = Inches(1.44) if kicker else Inches(1.22)
    r = s.shapes.add_shape(1, M, ry, CW, Emu(12700))
    r.fill.solid(); r.fill.fore_color.rgb = RULE
    r.line.fill.background(); r.shadow.inherit = False
    return Inches(1.74) if kicker else Inches(1.52)


def footer(s, n):
    tf = box(s, M, H - Inches(0.52), CW, Inches(0.3))
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.RIGHT
    r = p.add_run(); r.text = str(n)
    r.font.size, r.font.name = Pt(11), BODY
    r.font.color.rgb = MUTED


def statband(s, y, items, h=Inches(1.25)):
    """items: list of (value, caption, colour)."""
    n = len(items)
    gap = Inches(0.22)
    w = int((CW - gap * (n - 1)) / n)
    for i, (val, cap, col) in enumerate(items):
        x = M + i * (w + gap)
        card = s.shapes.add_shape(1, x, y, w, h)
        card.fill.solid(); card.fill.fore_color.rgb = BAND
        card.line.fill.background(); card.shadow.inherit = False
        tf = box(s, x + Inches(0.16), y + Inches(0.14), w - Inches(0.32),
                 h - Inches(0.28))
        para(tf, val, size=30, bold=True, color=col, font=HEAD, space_after=2,
             first=True, line=0.95)
        para(tf, cap, size=12.5, color=MUTED, space_after=0, line=1.0)
    return y + h


def picture(s, name, y, max_h, caption=None):
    from struct import unpack
    b = (FIGS / name).read_bytes()
    pw, ph = unpack(">I", b[16:20])[0], unpack(">I", b[20:24])[0]
    w = CW
    h = int(w * ph / pw)
    if h > max_h:
        h = max_h; w = int(h * pw / ph)
    s.shapes.add_picture(str(FIGS / name), int(M + (CW - w) / 2), y, w, h)
    if caption:
        tf = box(s, M, y + h + Inches(0.08), CW, Inches(0.5))
        para(tf, caption, size=12.5, color=MUTED, italic=True, first=True,
             space_after=0, line=1.05)
    return y + h


N = [0]
NOTES = {}


def done(s, note=None):
    N[0] += 1
    footer(s, N[0])
    if note:
        s.notes_slide.notes_text_frame.text = note


# =========================================================================
# 1 — title
# =========================================================================
s = slide()
bar = s.shapes.add_shape(1, 0, 0, W, Inches(0.28))
bar.fill.solid(); bar.fill.fore_color.rgb = ACCENT
bar.line.fill.background(); bar.shadow.inherit = False

tf = box(s, M, Inches(1.75), CW, Inches(2.6))
para(tf, "Composition Shortcuts and Verbatim Train–Test Leakage "
         "in the iEnhancer-2L Benchmark", size=38, bold=True, font=HEAD,
     space_after=10, first=True, line=1.0)
para(tf, "A capacity-graded audit, from one parameter to a foundation model",
     size=20, color=MUTED, space_after=0, line=1.1)

tf = box(s, M, Inches(4.75), CW, Inches(1.6))
para(tf, "Bharathikannan Ilanchezhiyan", size=19, bold=True, first=True,
     space_after=2)
para(tf, "Institute of Systems Science, National University of Singapore  ·  "
         "MTech (Artificial Intelligence Systems)", size=14, color=MUTED,
     space_after=10)
para(tf, "Matthew Chin Heng Chua  ·  Nguyen Quoc Khanh Le", size=16,
     bold=True, space_after=2)
para(tf, "Department of Biomedical Informatics, Yong Loo Lin School of Medicine, "
         "NUS  ·  Taipei Medical University", size=14, color=MUTED,
     space_after=14)
para(tf, "Project P8  ·  Examiner presentation", size=13, bold=True,
     color=ACCENT, space_after=0)
done(s, "Project P8. The work started as a reimplementation study of a genomic language model on an 8 GB consumer GPU. The constraint turned out to be the useful part: it forced a protocol built on small, capacity-graded controls, and those controls are what surfaced two defects in a benchmark the field has been using for a decade.")

# =========================================================================
# 2 — why benchmarks matter
# =========================================================================
s = slide()
y = title(s, "A benchmark decides what the field rewards", kicker="Motivation")
tf = box(s, M, y, Inches(7.2), Inches(4.4))
rich(tf, [("Deep learning for regulatory genomics is evaluated almost entirely "
           "on a small number of ", False, INK),
          ("shared benchmark datasets", True, INK), (".", False, INK)],
     size=18, space_after=14, first=True)
rich(tf, [("When one dataset is reused across dozens of papers, its "
           "construction decisions ", False, INK),
          ("propagate silently into every reported comparison", True, INK),
          (".", False, INK)], size=18, space_after=18)

para(tf, "Two defects are especially consequential", size=15, bold=True,
     color=ACCENT, space_after=10)
rich(tf, [("Shortcut", True, INK),
          (" — a trivial feature suffices, so gains measure sensitivity "
           "to that feature, not the biology.", False, INK)],
     size=17, bullet=True, space_after=10)
rich(tf, [("Leakage", True, INK),
          (" — evaluation data sits in the training set, so memorisation "
           "is rewarded as generalisation.", False, INK)],
     size=17, bullet=True, space_after=0)

card = s.shapes.add_shape(1, M + Inches(7.7), y + Inches(0.1), Inches(4.4),
                          Inches(3.5))
card.fill.solid(); card.fill.fore_color.rgb = BAND
card.line.fill.background(); card.shadow.inherit = False
tf = box(s, M + Inches(7.95), y + Inches(0.38), Inches(3.9), Inches(3.0))
para(tf, "THE AUDITED BENCHMARK", size=11.5, bold=True, color=ACCENT,
     space_after=10, first=True)
para(tf, "iEnhancer-2L", size=26, bold=True, font="Consolas", space_after=10)
para(tf, "2,968 training sequences of 200 bp; a 400-sequence independent "
         "evaluation set introduced later with iEnhancer-EL.", size=14,
     color=MUTED, space_after=10, line=1.15)
para(tf, "It has served as the common yardstick for a long line of successor "
         "methods — CNN–RNN ensembles, convolutional ensembles and "
         "enhancer language models.", size=14, color=MUTED, space_after=0,
     line=1.15)
done(s, "Frame the stakes before the findings. The point is not that any individual paper is wrong, but that when one dataset becomes the shared yardstick, its construction decisions propagate into every comparison made on it. Shortcut and leakage are the two failure modes this audit is designed to detect.")

# =========================================================================
# 3 — contributions
# =========================================================================
s = slide()
y = title(s, "What this work establishes", kicker="Contributions")
y = statband(s, y, [
    ("0.8148", "AUROC from ONE GC-content parameter on Layer 1 — above a "
               "published CNN–RNN ensemble at 0.7704", WARN),
    ("100 / 100", "strong test enhancers occur VERBATIM in the training set "
                  "— 25% of Layer 1, 50% of Layer 2", WARN),
    ("+0.2654", "AUROC inflation for a 0.26M CNN on Layer 2; only +0.0033 for "
                "a 67-parameter model", WARN),
], h=Inches(1.75))

tf = box(s, M, y + Inches(0.3), CW, Inches(2.9))
rich(tf, [("The leakage reverses the apparent ranking of architectures, in "
           "both directions.", True, INK)], size=19, space_after=14,
     first=True)
rich(tf, [("On Layer 1 the CNN is the ", False, INK), ("worst", True, WARN),
          (" arm on deduplicated data (0.8062, below the one-parameter GC "
           "threshold) and the ", False, INK), ("best", True, GOOD),
          (" arm on the published set (0.8447).", False, INK)],
     size=17, bullet=True, space_after=10)
rich(tf, [("On Layer 2 the published split makes the CNN beat the transformer "
           "by 0.2130 AUROC, 0/5 seeds for the transformer. After "
           "deduplication the ordering ", False, INK),
          ("inverts", True, WARN),
          (": the transformer leads by 0.0358, 5/5, p = 0.031.", False, INK)],
     size=17, bullet=True, space_after=16)
rich(tf, [("We also report where our own method ", False, INK),
          ("fails", True, INK),
          (" — negative transfer at every label budget on two of three "
           "methylation benchmarks — as a control on the protocol itself.",
           False, INK)], size=17, space_after=0)
done(s, "The three headline numbers. If the examiners remember one slide, this is it. Flag early that the ranking reversal is the practically important consequence, not the inflation figure itself, and that we also report a result unfavourable to our own method.")

# =========================================================================
# 4 — the instrument ladder
# =========================================================================
s = slide()
y = title(s, "A capacity-graded ladder of instruments",
          kicker="Methodology")
tf = box(s, M, y, CW, Inches(0.6))
rich(tf, [("A 67-parameter linear model ", False, INK),
          ("cannot", True, INK),
          (" memorise a 200 bp string. A 264K-parameter CNN can. Comparing "
           "them on identical folds isolates memorisation from signal.",
           False, INK)], size=17, space_after=0, first=True)

rows = [
    ("Model", "Parameters", "What it can represent", "Role in the audit"),
    ("GC-content threshold", "1", "Single base-composition statistic",
     "Floor: is the task composition-solvable?"),
    ("Composition logistic regression", "67", "Mono- + dinucleotide frequency",
     "Cannot memorise — leakage-immune control"),
    ("1D CNN", "263,937", "Local motifs up to the kernel width",
     "Can memorise — measures inflation"),
    ("LOGO (reimplemented)", "906,241", "ALBERT-style encoder, 3-mer tokens",
     "Small-corpus pretraining regime"),
    ("Nucleotide Transformer v2 50M", "53,534,914",
     "Whole-genome pretrained foundation model", "Upper reference point"),
]
tw = CW
th = Inches(3.5)
ty = y + Inches(0.85)
tbl = s.shapes.add_table(len(rows), 4, M, ty, tw, th).table
for i, w in enumerate([Inches(3.5), Inches(1.7), Inches(3.9), Inches(3.01)]):
    tbl.columns[i].width = w
for ri, row in enumerate(rows):
    tbl.rows[ri].height = Inches(0.52) if ri else Inches(0.46)
    for ci, val in enumerate(row):
        c = tbl.cell(ri, ci)
        c.text = val
        c.margin_left = c.margin_right = Inches(0.1)
        c.margin_top = c.margin_bottom = Inches(0.05)
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        c.fill.solid()
        c.fill.fore_color.rgb = BAND if ri == 0 else BG
        p = c.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.RIGHT if ci == 1 and ri else PP_ALIGN.LEFT
        f = p.runs[0].font
        f.size = Pt(13.5 if ri == 0 else 13)
        f.bold = ri == 0
        f.name = BODY
        f.color.rgb = INK if ri == 0 else (MUTED if ci >= 2 else INK)
done(s, "This is the methodological core. The 67-parameter model physically cannot store a 200 bp sequence, so any gain it shows from leaked data is not memorisation. The CNN can. Running both on identical folds turns 'is this leakage harmful?' into a measurement instead of an argument.")

# =========================================================================
# 5 — protocol
# =========================================================================
s = slide()
y = title(s, "The protocol is deliberately boring", kicker="Methodology")
tf = box(s, M, y, Inches(6.2), Inches(4.6))
for head, body in [
    ("Identical folds for every arm",
     "Each model sees exactly the same train/evaluation partitions, so a "
     "difference cannot come from the split."),
    ("Five random seeds, paired sign test",
     "Differences are tested per seed, non-parametrically. With n = 5, "
     "p = 0.031 is the floor — the strongest claim the design permits."),
    ("Explicit degenerate-fold accounting",
     "An arm with a collapsed fold has a meaningless mean, not a weak one. "
     "Collapsed folds are reported, never averaged away."),
]:
    para(tf, head, size=17, bold=True, color=ACCENT, space_after=5,
         first=(head.startswith("Identical")))
    para(tf, body, size=15, color=INK, space_after=18, line=1.15)

card = s.shapes.add_shape(1, M + Inches(6.75), y, Inches(5.35), Inches(4.3))
card.fill.solid(); card.fill.fore_color.rgb = BAND
card.line.fill.background(); card.shadow.inherit = False
tf = box(s, M + Inches(7.0), y + Inches(0.3), Inches(4.85), Inches(3.7))
para(tf, "A TRAP WORTH NAMING", size=11.5, bold=True, color=ACCENT,
     space_after=10, first=True)
para(tf, "Pair-grouped cross-validation", size=20, bold=True, space_after=10)
para(tf, "Promoter negatives are 3-mer-preserving shuffles of specific "
         "positives, so each negative is derived from one positive and the "
         "two are statistically coupled.", size=14.5, color=INK,
     space_after=12, line=1.15)
para(tf, "Split a derived pair across folds and a composition model trained "
         "on one member is systematically wrong on the other:", size=14.5,
     color=INK, space_after=12, line=1.15)
rich(tf, [("ungrouped  ", False, MUTED), ("0.2372", True, WARN),
          ("     →     grouped  ", False, MUTED),
          ("0.5000", True, GOOD)], size=17, space_after=8)
para(tf, "Far below chance, not at chance. Identical data, identical folds. "
         "All promoter results use pair-grouped folds.", size=13,
     color=MUTED, space_after=0, line=1.1)
done(s, "Nothing clever here, deliberately. Be ready for a question on n = 5: the sign test cannot go below p = 0.031 at five seeds, and we state that as the design's ceiling rather than hunting for a smaller number. The pair-grouping box is worth dwelling on if asked about the promoter experiments: an ungrouped split does not merely weaken the model, it inverts it.")

# =========================================================================
# 6 — finding 1, the shortcut
# =========================================================================
s = slide()
y = title(s, "Layer 1 is largely solvable from nucleotide composition",
          kicker="Finding 1  ·  Shortcut")
y = statband(s, y, [
    ("1", "parameter: a GC-content threshold", ACCENT),
    ("0.8148", "AUROC it reaches on Layer 1", WARN),
    ("0.7704", "published CNN–RNN ensemble, same test set", MUTED),
    ("0.8181", "53.5M-parameter foundation model", MUTED),
], h=Inches(1.55))

tf = box(s, M, y + Inches(0.34), CW, Inches(2.6))
rich(tf, [("One free parameter lands within 0.0033 AUROC of a 53.5-million-"
           "parameter whole-genome foundation model, and above a published "
           "ensemble method.", True, INK)], size=19, space_after=16,
     first=True)
rich(tf, [("This does not mean published methods are wrong. It means the "
           "headline metric on this task ", False, INK),
          ("cannot distinguish", True, INK),
          (" a model that has learned enhancer biology from one that has "
           "learned base composition.", False, INK)], size=17, space_after=14)
rich(tf, [("A positive control: on the methylation benchmarks the same "
           "composition model sits near chance, so the audit is not simply "
           "pessimistic about every dataset.", False, MUTED)],
     size=16, space_after=0)
done(s, "One free parameter. The claim is about what the metric can distinguish, not about the quality of prior work. The methylation positive control matters here: the same composition model sits near chance there, so this is a property of this benchmark rather than a pessimistic baseline.")

# =========================================================================
# 7 — finding 2, the leakage
# =========================================================================
s = slide()
y = title(s, "All 100 strong test enhancers occur verbatim in training",
          kicker="Finding 2  ·  Leakage")
y = statband(s, y, [
    ("100 / 100", "Layer 1 strong enhancers duplicated", WARN),
    ("25%", "of the Layer 1 evaluation set", WARN),
    ("50%", "of Layer 2 — exactly the positive class", WARN),
    ("3", "independent public redistributions checked", ACCENT),
], h=Inches(1.55))

tf = box(s, M, y + Inches(0.34), CW, Inches(2.6))
para(tf, "Three properties matter for how this should be read", size=15,
     bold=True, color=ACCENT, space_after=12, first=True)
rich(tf, [("Reproducible, not a bad download.", True, INK),
          (" The identical 100/100 overlap is present in a second, "
           "independently maintained public copy — the official repository of "
           "a prior published study — and a third copy confirms the training "
           "partition matches ours exactly.", False, INK)],
     size=16.5, bullet=True, space_after=10)
rich(tf, [("Exact duplicates only.", True, INK),
          (" An 8-mer Jaccard sweep finds every non-duplicate test sequence "
           "below 0.5 similarity to the whole training set. There is no "
           "graded band of near-duplicates — a clean, bounded claim.",
           False, INK)], size=16.5, bullet=True, space_after=10)
rich(tf, [("The source does not document the scope of its filtering.", True,
           INK),
          (" CD-HIT at 80% is reported, but not whether it was applied within "
           "each class or across the training and evaluation partitions.",
           False, INK)], size=16.5, bullet=True, space_after=0)
done(s, "The intersection is exact and total: every strong enhancer in the independent test set is in the training set. Three properties keep the claim bounded. Reproducible across three public copies, so not a corrupted download. Exact duplicates only, confirmed by an 8-mer Jaccard sweep, so no vague near-duplicate hand-waving. And the original paper does not document the scope of its CD-HIT filtering, which is the likeliest mechanism.")

# =========================================================================
# 8 — finding 3, capacity dependence
# =========================================================================
s = slide()
y = title(s, "The damage scales with model capacity",
          kicker="Finding 3  ·  Consequence")
tf = box(s, M, y, CW, Inches(0.5))
rich(tf, [("Each arm retrained on the unmodified and on the deduplicated "
           "training set, evaluation set held fixed. Five seeds; ", False,
           INK),
          ("Δ", True, INK),
          (" is unmodified minus deduplicated AUROC.", False, INK)],
     size=16, space_after=0, first=True)

rows = [
    ("Layer", "Model", "Params", "Dedup.", "Unmodified", "Δ AUROC",
     "Wins"),
    ("1 (25% leaked)", "GC threshold", "1", "0.8148", "0.8148", "+0.0000",
     "—"),
    ("1", "Composition LR", "67", "0.8133", "0.8166", "+0.0033", "5/5"),
    ("1", "LOGO, pooled", "906,241", "0.8151", "0.8235", "+0.0084", "5/5"),
    ("1", "1D CNN", "263,937", "0.8062", "0.8447", "+0.0385", "5/5"),
    ("2 (50% leaked)", "Composition LR", "67", "0.6715", "0.6903", "+0.0188",
     "5/5"),
    ("2", "LOGO, pooled", "906,241", "0.6537", "0.6703", "+0.0166", "5/5"),
    ("2", "1D CNN", "263,937", "0.6179", "0.8833", "+0.2654", "5/5"),
]
ty = y + Inches(0.7)
tbl = s.shapes.add_table(len(rows), 7, M, ty, CW, Inches(3.9)).table
for i, w in enumerate([Inches(1.85), Inches(2.5), Inches(1.5), Inches(1.4),
                       Inches(1.75), Inches(1.6), Inches(1.51)]):
    tbl.columns[i].width = w
for ri, row in enumerate(rows):
    tbl.rows[ri].height = Inches(0.44)
    emph = row[1] == "1D CNN"
    for ci, val in enumerate(row):
        c = tbl.cell(ri, ci)
        c.text = val
        c.margin_left = c.margin_right = Inches(0.09)
        c.margin_top = c.margin_bottom = Inches(0.03)
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        c.fill.solid()
        c.fill.fore_color.rgb = BAND if (ri == 0 or emph) else BG
        p = c.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if ci <= 1 else PP_ALIGN.RIGHT
        f = p.runs[0].font
        f.size = Pt(13)
        f.bold = ri == 0 or emph
        f.name = BODY
        f.color.rgb = WARN if (emph and ci == 5) else INK

tf = box(s, M, ty + Inches(4.05), CW, Inches(0.6))
rich(tf, [("A 67-parameter model over composition features cannot represent "
           "an individual 200 bp string, and gains 0.0033. A CNN with motif "
           "filters can, and gains 0.0385 — rising to ", False, INK),
          ("0.2654", True, WARN),
          (" when the leaked fraction doubles. That 0.27 AUROC is "
           "attributable entirely to memorising training examples that "
           "reappear at test time.", False, INK)],
     size=15.5, space_after=0, first=True)
done(s, "Read the delta column top to bottom. The gradient tracks parameter count, which is exactly what the capacity-graded design predicts. The 0.2654 on Layer 2 corresponds to the 50% leaked fraction. Every row is five seeds with the evaluation set held fixed.")

# =========================================================================
# 9 — figure 1
# =========================================================================
s = slide()
y = title(s, "Leakage and composition audit",
          kicker="Finding 3  ·  Figure 1")
picture(s, "fig1_enhancer_leakage_audit.png", y + Inches(0.1), Inches(4.5),
        "Left: Layer 1 (enhancer vs non-enhancer), 100 of 400 test sequences "
        "verbatim in training. Right: Layer 2 (strong vs weak), 100 of 200. "
        "Blue = trained on deduplicated data, red = trained on the published "
        "set. The gap widens with model capacity and with the leaked fraction.")
done(s, "Blue is deduplicated training, red is the published training set, same evaluation set throughout. Error bars are standard deviation over five seeds. The widening gap from left to right is the capacity effect.")

# =========================================================================
# 10 — ranking reversal
# =========================================================================
s = slide()
y = title(s, "The ranking of architectures inverts",
          kicker="Why this matters")
tf = box(s, M, y, CW, Inches(0.5))
rich(tf, [("A benchmark on which architecture A appears to beat B by 0.21 "
           "before deduplication, and loses to it after, ", False, INK),
          ("cannot support conclusions about architecture", True, INK),
          (".", False, INK)], size=18, space_after=0, first=True)

cy = y + Inches(0.8)
for i, (hd, lines) in enumerate([
    ("LAYER 1  ·  the CNN swaps ends of the table", [
        ("On the published (contaminated) set", "0.8447", "best arm in the table", MUTED),
        ("After deduplication", "0.8062", "worst arm — below the "
         "one-parameter GC threshold at 0.8148", ACCENT),
    ]),
    ("LAYER 2  ·  the ordering reverses outright", [
        ("Published: CNN over transformer", "+0.2130", "0.8833 vs 0.6703; "
         "0/5 seeds for the transformer", MUTED),
        ("Deduplicated: transformer over CNN", "+0.0358", "0.6537 vs 0.6179; "
         "5/5 seeds, p = 0.031", ACCENT),
    ]),
]):
    x = M + i * (Inches(6.1) + Inches(0.3))
    card = s.shapes.add_shape(1, x, cy, Inches(6.1), Inches(3.5))
    card.fill.solid(); card.fill.fore_color.rgb = BAND
    card.line.fill.background(); card.shadow.inherit = False
    tf = box(s, x + Inches(0.3), cy + Inches(0.3), Inches(5.5), Inches(2.9))
    para(tf, hd, size=12.5, bold=True, color=ACCENT, space_after=16,
         first=True)
    for j, (label, val, note, col) in enumerate(lines):
        para(tf, label, size=14.5, color=MUTED, space_after=2)
        para(tf, val, size=28, bold=True, color=col, font=HEAD, space_after=2,
             line=0.95)
        para(tf, note, size=13, color=INK, space_after=16, line=1.1)

tf = box(s, M, cy + Inches(3.72), CW, Inches(0.6))
para(tf, "The contaminated split is the one the successor literature has used. "
         "Published rankings derived from it should be read with this in mind, "
         "and the relative standing of high-capacity models is most affected.",
     size=15, color=INK, first=True, space_after=0, line=1.1)
done(s, "This is the practical consequence. On Layer 1 the CNN moves from best arm to worst arm, below a one-parameter baseline. On Layer 2 the published split says the CNN beats the transformer on all five seeds; after deduplication the transformer wins on all five. The colour here marks which split a number came from, not which is better.")

# =========================================================================
# 11 — where pretraining helps
# =========================================================================
s = slide()
y = title(s, "Where small-corpus pretraining helps — and where it does not",
          kicker="Control on our own method")
tf = box(s, M, y, Inches(6.0), Inches(4.5))
para(tf, "IT HELPS, ONCE", size=12, bold=True, color=GOOD, space_after=10,
     first=True)
rich(tf, [("Pretraining on 1.6% of the human genome (masked-token accuracy "
           "0.1540) produces a sample-efficiency gain in exactly one regime: "
           "the ", False, INK),
          ("100-label enhancer budget", True, INK),
          (", beating an identically shaped scratch control by +0.0485 AUROC "
           "and the CNN baseline by +0.0378 — both 5/5, p = 0.031.",
           False, INK)], size=16, space_after=10)
para(tf, "The advantage disappears as labels increase.", size=16, italic=True,
     color=MUTED, space_after=22)

para(tf, "IT HURTS, OR IT DOES NOTHING", size=12, bold=True, color=WARN,
     space_after=10)
rich(tf, [("On two of the three methylation benchmarks the same pretraining "
           "produces ", False, INK), ("negative transfer", True, WARN),
          (" at every label budget against an architecturally identical "
           "scratch control: 6mA −0.0381 to −0.0066 and 4mC −0.0314 to "
           "−0.0575. The third, 5hmC, is a null rather than a harm: the two "
           "are within 0.0033 at three of the four budgets.", False, INK)],
     size=16, space_after=10)
rich(tf, [("Chromosome-22 language-model statistics do not transfer to 41-nt "
           "site-centred methylation. ", False, INK),
          ("The same machinery that produced the leakage result produces this "
           "unfavourable one.", True, INK)], size=16, space_after=0)

card = s.shapes.add_shape(1, M + Inches(6.5), y, Inches(5.6), Inches(4.3))
card.fill.solid(); card.fill.fore_color.rgb = BAND
card.line.fill.background(); card.shadow.inherit = False
tf = box(s, M + Inches(6.8), y + Inches(0.3), Inches(5.0), Inches(3.7))
para(tf, "TWO OBSERVATIONS WORTH THE FOLLOW-UP", size=11.5, bold=True,
     color=ACCENT, space_after=14, first=True)
rich(tf, [("Readout design transfers across scale.", True, INK),
          (" Replacing a [CLS] head with a pooled [CLS] ⊕ mean ⊕ "
           "max linear head adds 0.06% parameters and lifts promoter AUROC "
           "from 0.6411 to 0.7775 (+0.1364, 5/5), eliminating fold collapse "
           "(4/50 → 0/50). The same change improves every metric on the "
           "53.5M model (0.9593 → 0.9658, 3/3).", False, INK)],
     size=14.5, space_after=14)
rich(tf, [("Tokenisation may matter more than scale at short windows.", True,
           INK),
          (" On 41-nt methylation a 0.9M 3-mer model beats the 53.5M 6-mer "
           "foundation model (0.9464 vs 0.8385, 500-label 5hmC). Confounded "
           "by corpus, scale, tokenisation and architecture at once — "
           "stated as an observation, not a conclusion.", False, INK)],
     size=14.5, space_after=0)
done(s, "A deliberate control on our own credibility. If the protocol only ever produced findings flattering to our method, it would be worth less. Pretraining on chromosome 22 helps in exactly one regime and produces negative transfer at every budget on two of the three methylation benchmarks, and no measurable benefit on the third. Both come from the same machinery.")

# =========================================================================
# 12 — figure 3
# =========================================================================
s = slide()
y = title(s, "Label-budget curves across four benchmarks",
          kicker="Control on our own method  ·  Figure 3")
picture(s, "fig3_low_label_curves.png", y + Inches(0.05), Inches(4.6),
        "100, 250, 500 and full supervision. The pretrained model's advantage "
        "is confined to the smallest enhancer budget; on the 6mA and 4mC "
        "panels the scratch control wins in almost every case. Degenerate "
        "folds are marked rather than averaged away.")
done(s, "Note the degenerate folds are marked rather than averaged. An arm with a collapsed fold has a meaningless mean, not a weak one, and averaging it away would have hidden the fold-collapse problem that the pooled readout later fixed.")

# =========================================================================
# 13 — figure 2
# =========================================================================
s = slide()
y = title(s, "Architecture and readout ladder on matched negatives",
          kicker="Figure 2")
picture(s, "fig2_promoter_architecture_ladder.png", y + Inches(0.1),
        Inches(4.3),
        "Chromosome-22 promoters against 3-mer-preserving shuffled negatives "
        "under ten-fold pair-grouped cross-validation. The 67-parameter "
        "composition control sits at exactly 0.5000, confirming the negatives "
        "are composition-matched: everything above it is signal the "
        "composition model cannot reach.")
done(s, "The 67-parameter control landing at exactly 0.5000 is the validation that the shuffled negatives really are composition-matched. Everything above that line is signal composition cannot explain. This is the positive case for the protocol.")

# =========================================================================
# 14 — limitations
# =========================================================================
s = slide()
y = title(s, "What this work does not establish", kicker="Limitations")
tf = box(s, M, y, Inches(6.1), Inches(4.5))
for head, body in [
    ("Scale of the pretraining corpus",
     "Stage 1 used chromosome 22 alone — masked-token accuracy 0.1540 "
     "against the 0.894 reported for whole-genome pretraining. Our results "
     "characterise a small-corpus regime and are not an evaluation of the "
     "LOGO architecture at its intended scale. Imposed by an 8 GB consumer "
     "GPU; documented, not worked around."),
    ("Five seeds",
     "The paired sign test at n = 5 bottoms out at p = 0.031. That is the "
     "strongest claim the design permits, and it is reported as such."),
]:
    para(tf, head, size=16.5, bold=True, color=ACCENT, space_after=5,
         first=head.startswith("Scale"))
    para(tf, body, size=14.5, space_after=18, line=1.15)

tf = box(s, M + Inches(6.6), y, Inches(5.5), Inches(4.5))
for head, body in [
    ("GPU non-determinism",
     "Scaled dot-product attention accumulates non-deterministically on GPU, "
     "so a fixed seed does not make a run bit-reproducible — two "
     "identical configurations scored 0.6873 and 0.6673. All claims rest on "
     "multi-seed distributions, never a single number."),
    ("Confounded comparisons",
     "The 3-mer versus 6-mer observation varies corpus, scale, tokenisation "
     "and architecture simultaneously. It needs a controlled follow-up before "
     "it can be called a result."),
    ("Competing interests",
     "The audited benchmark is one the project supervisors have published on. "
     "Declared in the report; the analysis was conducted and reported without "
     "restriction."),
]:
    para(tf, head, size=16.5, bold=True, color=ACCENT, space_after=5,
         first=head.startswith("GPU"))
    para(tf, body, size=14.5, space_after=16, line=1.15)
done(s, "Say these before being asked. The pretraining-scale limitation is the significant one: our LOGO numbers characterise a small-corpus regime and are not an evaluation of that architecture at its intended scale. The competing-interests point is declared in the report as well.")

# =========================================================================
# 15 — conclusion
# =========================================================================
s = slide()
y = title(s, "Conclusion", kicker="Summary")
tf = box(s, M, y, Inches(7.4), Inches(4.5))
rich(tf, [("Two widely reused DNA benchmarks, audited with capacity-graded "
           "controls, identical folds, paired non-parametric testing and "
           "explicit degenerate-fold accounting.", False, INK)],
     size=18, space_after=18, first=True)
rich(tf, [("iEnhancer-2L Layer 1 is largely composition-solvable", True, INK),
          (" — one GC parameter reaches 0.8148, within 0.0033 of a 53.5M "
           "foundation model.", False, INK)],
     size=16.5, bullet=True, space_after=12)
rich(tf, [("All 100 strong test enhancers are verbatim in training", True,
           INK),
          (" — reproduced from a second, independently maintained "
           "redistribution; exact duplicates only.", False, INK)], size=16.5, bullet=True, space_after=12)
rich(tf, [("The inflation is capacity-dependent and reverses rankings", True,
           INK),
          (" — +0.0033 at 67 parameters, +0.2654 at 264K.", False, INK)],
     size=16.5, bullet=True, space_after=12)
rich(tf, [("Reported against our own method too", True, INK),
          (" — small-corpus pretraining helps in one regime and hurts in "
           "three.", False, INK)], size=16.5, bullet=True, space_after=18)
rich(tf, [("The recommendation is narrow and actionable: report results on "
           "deduplicated splits, and include a composition-only control "
           "alongside any new architecture.", True, INK)],
     size=17, space_after=0)

card = s.shapes.add_shape(1, M + Inches(7.9), y, Inches(4.2), Inches(3.6))
card.fill.solid(); card.fill.fore_color.rgb = BAND
card.line.fill.background(); card.shadow.inherit = False
tf = box(s, M + Inches(8.15), y + Inches(0.3), Inches(3.7), Inches(3.0))
para(tf, "RELEASED", size=11.5, bold=True, color=ACCENT, space_after=12,
     first=True)
for item in ["Deduplicated splits for both layers",
             "The audit and verification scripts",
             "A reproducible end-to-end notebook",
             "Run artefacts for every number quoted",
             "Integrity-checked external dataset fetcher"]:
    rich(tf, [(item, False, INK)], size=14, bullet=True, space_after=9)
done(s, "Close on the recommendation, which is cheap to adopt: deduplicate, and run a composition-only control alongside any new architecture. Both take minutes and would have caught this.")

# =========================================================================
# 16 — future work / questions
# =========================================================================
s = slide()
y = title(s, "Future work", kicker="Next")
tf = box(s, M, y, Inches(11.0), Inches(3.6))
for head, body in [
    ("Re-benchmark the successor literature on deduplicated splits",
     "The reversal shown here applies to one CNN and one transformer. "
     "Whether published rankings across the wider iEnhancer line survive "
     "deduplication is an open, answerable question."),
    ("Disentangle the tokenisation observation",
     "Hold corpus, scale and architecture fixed and vary k alone, to test "
     "whether 3-mer tokenisation genuinely suits short site-centred windows."),
    ("Pretrain at scale",
     "Repeat the label-budget study with a whole-genome corpus to separate "
     "small-corpus artefacts from properties of the architecture."),
    ("Extend the composition control to other benchmarks",
     "A one-parameter baseline is cheap. Running it first on any new "
     "benchmark would catch this class of defect before a literature "
     "accumulates on top of it."),
]:
    para(tf, head, size=16.5, bold=True, color=ACCENT, space_after=4,
         first=head.startswith("Re-benchmark"))
    para(tf, body, size=14.5, space_after=14, line=1.15)

r = s.shapes.add_shape(1, M, H - Inches(1.75), CW, Emu(12700))
r.fill.solid(); r.fill.fore_color.rgb = RULE
r.line.fill.background(); r.shadow.inherit = False
tf = box(s, M, H - Inches(1.45), CW, Inches(0.8))
para(tf, "Thank you — questions welcome", size=24, bold=True,
     color=ACCENT, font=HEAD, first=True, space_after=4)
para(tf, "Code, deduplicated splits and the reproducible notebook: "
         "github.com/ibharathikannan/noncoding-genome-llm", size=13,
     color=MUTED, space_after=0)
done(s, "The first item is the natural extension and the one a reviewer is most likely to ask for. Invite questions.")

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(str(OUT))
print(f"wrote {OUT}  ({len(prs.slides.__iter__.__self__._sldIdLst)} slides)")
