#!/usr/bin/env python
"""Draw the architecture diagrams, as SVG, from one description per model.

Four figures, increasing in complexity:

    01-as-implemented   what the project built and benchmarked
    02-paper-conv1d     + the paper's multi-scale Conv1D module (built)
    03-pooled-head      + a pooled classification head  (proposed)
    04-parallel-hybrid  encoder and motif scanner in parallel (proposed)

Shapes are written as the tensors actually are at inference, with B for the
batch and T = 102 tokens (300 bp of 3-mers, plus [CLS] and [SEP]).

    python docs/architecture/build_diagrams.py

No dependencies: the SVG is emitted directly, so the figures can be rebuilt
anywhere the repository is checked out.
"""
from __future__ import annotations

import html
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Union

OUT = Path(__file__).resolve().parent

# Fills are dark enough to carry white text at 4.5:1 or better; the lighter
# two take ink instead. Colour repeats the role the label already states, so
# nothing here is carried by colour alone.
INK = "#1f2937"
FILL = {
    "io":        ("#dcdcdc", INK),
    "embed":     ("#0f766e", "#ffffff"),
    "attention": ("#b02a21", "#ffffff"),
    "conv":      ("#a94f12", "#ffffff"),
    "merge":     ("#6b3fa0", "#ffffff"),
    "pool":      ("#8a6d00", "#ffffff"),
    "dense":     ("#1f6feb", "#ffffff"),
    "new":       ("#0b6a53", "#ffffff"),
}

BOX_H = 38
GAP = 52            # vertical space for an arrow between rows
PAD_X = 28
TOP = 64
FONT = "'Segoe UI', 'Helvetica Neue', Arial, sans-serif"


@dataclass
class Box:
    label: str
    kind: str = "attention"
    width: int = 300
    note: str = ""          # small text under the label, inside the box


@dataclass
class Row:
    boxes: List[Box]
    name: str = ""          # tensor name on the arrow INTO this row
    shape: str = ""         # tensor shape on that arrow
    gap: int = GAP


@dataclass
class Figure:
    title: str
    subtitle: str
    rows: List[Row]
    width: int = 900
    footer: str = ""
    badges: Sequence[str] = field(default_factory=tuple)


def _esc(s: str) -> str:
    return html.escape(s, quote=True)


def _text(x, y, s, size=13, fill=INK, anchor="middle", weight="400", mono=False):
    fam = "'Cascadia Mono', 'Consolas', monospace" if mono else FONT
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{fam}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{_esc(s)}</text>')


def _arrow(x, y0, y1, name="", shape=""):
    out = [f'<line x1="{x:.1f}" y1="{y0:.1f}" x2="{x:.1f}" y2="{y1 - 7:.1f}" '
           f'stroke="#9aa3ad" stroke-width="1.6" marker-end="url(#tip)"/>']
    mid = (y0 + y1) / 2 - 2
    if name:
        out.append(_text(x - 10, mid, name, size=12.5, fill="#1f6feb", anchor="end", weight="600"))
    if shape:
        out.append(_text(x + 10, mid, shape, size=12, fill="#6b7280", anchor="start", mono=True))
    return "".join(out)


def render(fig: Figure) -> str:
    cx = fig.width / 2
    parts: List[str] = []
    y = TOP
    placed: List[tuple] = []     # (row, y, [(x, w), ...])

    for row in fig.rows:
        total = sum(b.width for b in row.boxes) + PAD_X * (len(row.boxes) - 1)
        x = cx - total / 2
        coords = []
        for b in row.boxes:
            coords.append((x, b.width))
            x += b.width + PAD_X
        placed.append((row, y, coords))
        y += BOX_H + row.gap

    height = y - fig.rows[-1].gap + 58 + (26 if fig.footer else 0)

    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{fig.width}" height="{height}" '
        f'viewBox="0 0 {fig.width} {height}" role="img" '
        f'aria-label="{_esc(fig.title + " - " + fig.subtitle)}">'
        '<defs><marker id="tip" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        'markerHeight="7" orient="auto-start-reverse">'
        '<path d="M 0 0 L 10 5 L 0 10 z" fill="#9aa3ad"/></marker></defs>'
        f'<rect width="{fig.width}" height="{height}" fill="#ffffff"/>'
    )
    parts.append(_text(cx, 26, fig.title, size=16, weight="700"))
    parts.append(_text(cx, 45, fig.subtitle, size=12.5, fill="#6b7280"))

    # arrows, drawn first so boxes sit on top of the line ends
    for i, (row, ry, coords) in enumerate(placed):
        if i == 0:
            continue
        prev_row, prev_y, prev_coords = placed[i - 1]
        y0, y1 = prev_y + BOX_H, ry
        if len(prev_coords) == len(coords):
            for (px, pw), (qx, qw) in zip(prev_coords, coords):
                single = len(coords) == 1
                parts.append(_arrow(px + pw / 2, y0, y1,
                                    row.name if single else "",
                                    row.shape if single else ""))
        else:
            # fan in or out through a horizontal bus at the midpoint
            bus = (y0 + y1) / 2
            for px, pw in prev_coords:
                parts.append(f'<line x1="{px + pw / 2:.1f}" y1="{y0:.1f}" '
                             f'x2="{px + pw / 2:.1f}" y2="{bus:.1f}" stroke="#9aa3ad" stroke-width="1.6"/>')
            xs = [px + pw / 2 for px, pw in prev_coords] + [qx + qw / 2 for qx, qw in coords]
            parts.append(f'<line x1="{min(xs):.1f}" y1="{bus:.1f}" x2="{max(xs):.1f}" y2="{bus:.1f}" '
                         f'stroke="#9aa3ad" stroke-width="1.6"/>')
            for qx, qw in coords:
                parts.append(_arrow(qx + qw / 2, bus, y1))
            if row.name or row.shape:
                # Sits above the right-hand end of the bus and is anchored to
                # it, so a long shape grows inwards and cannot leave the canvas.
                parts.append(_text(max(xs) - 4, bus - 9, f"{row.name}  {row.shape}".strip(),
                                   size=12, fill="#6b7280", anchor="end", mono=True))

    # boxes
    for row, ry, coords in placed:
        for b, (bx, bw) in zip(row.boxes, coords):
            bg, fg = FILL[b.kind]
            parts.append(f'<rect x="{bx:.1f}" y="{ry}" width="{bw}" height="{BOX_H}" rx="4" fill="{bg}"/>')
            if b.note:
                parts.append(_text(bx + bw / 2, ry + 16, b.label, size=13, fill=fg, weight="600"))
                parts.append(_text(bx + bw / 2, ry + 30, b.note, size=10.5, fill=fg))
            else:
                parts.append(_text(bx + bw / 2, ry + 24, b.label, size=13, fill=fg, weight="600"))

    if fig.footer:
        parts.append(_text(cx, height - 20, fig.footer, size=11.5, fill="#6b7280"))
    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# The four figures
# ---------------------------------------------------------------------------

W = 420   # standard single-box width

_INPUT = Box("Input · 3-mer token ids", "io", W)
_EMB = Box("Embeddings", "embed", W, note="token + position + segment · E = 128")
_PROJ = Box("LayerNorm → Dropout → Linear E→H", "embed", W, note="128 → 256 (ALBERT factorisation)")
_BLOCK = Box("Transformer block × 2", "attention", W,
             note="weights shared · 8 heads · FFN 1024 · post-LayerNorm")


def as_implemented() -> Figure:
    return Figure(
        "A · As implemented and benchmarked",
        "The LOGO encoder with a [CLS] classification head — attention only, no convolution",
        [
            Row([_INPUT]),
            Row([_EMB], "ids", "(B, 102)"),
            Row([_PROJ], "e", "(B, 102, 128)"),
            Row([_BLOCK], "x", "(B, 102, 256)"),
            Row([Box("[CLS] pooling · position 0", "pool", W)], "x", "(B, 102, 256)"),
            Row([Box("Dropout → Linear 256 → 1", "dense", W)], "h", "(B, 256)"),
            Row([Box("promoter logit", "io", W)], "z", "(B, 1)"),
        ],
        footer="905,729 parameters · the arm reported as “LOGO (pretrained, full FT)”",
    )


_CONV_ROWS = [
    Row([Box("Conv1d k=2", "conv", 215, note="256 → 256, stride 1"),
         Box("Conv1d k=3", "conv", 215, note="256 → 256, stride 1"),
         Box("Conv1d k=5", "conv", 215, note="256 → 256, stride 1")],
        "x", "(B, 102, 256)"),
    Row([Box("Concatenate", "merge", W)]),
    Row([Box("GELU → Linear 768 → 256", "new", W,
             note="projection zero-initialised: identity at step 0"),
         ], "c", "(B, 102, 768)"),
    Row([Box("Residual add · x + conv(x)", "merge", W)], "", "(B, 102, 256)"),
]


def paper_conv1d() -> Figure:
    return Figure(
        "B · Plus the paper’s multi-scale Conv1D module  (built, benchmarked)",
        "Supplementary Text S2/S7: convolution is added before the embeddings reach the Transformer",
        [
            Row([_INPUT]),
            Row([_EMB], "ids", "(B, 102)"),
            Row([_PROJ], "e", "(B, 102, 128)"),
            *_CONV_ROWS,
            Row([_BLOCK], "x", "(B, 102, 256)"),
            Row([Box("[CLS] pooling · position 0", "pool", W)], "x", "(B, 102, 256)"),
            Row([Box("Dropout → Linear 256 → 1", "dense", W)], "h", "(B, 256)"),
            Row([Box("promoter logit", "io", W)], "z", "(B, 1)"),
        ],
        footer="1,758,721 parameters · the paper gives three kernel sizes but no channel count; "
               "one full-width bank per kernel is this project’s reading",
    )


def pooled_head() -> Figure:
    return Figure(
        "C · Plus a pooled classification head  (proposed, not yet built)",
        "[CLS] alone is one position of a 2-layer encoder trained for masked prediction, not for pooling",
        [
            Row([_INPUT]),
            Row([_EMB], "ids", "(B, 102)"),
            Row([_PROJ], "e", "(B, 102, 128)"),
            *_CONV_ROWS,
            Row([_BLOCK], "x", "(B, 102, 256)"),
            Row([Box("[CLS]", "pool", 215, note="position 0"),
                 Box("Masked mean-pool", "pool", 215, note="over real tokens"),
                 Box("Masked max-pool", "pool", 215, note="over real tokens")],
                "x", "(B, 102, 256)"),
            Row([Box("Concatenate", "merge", W)]),
            Row([Box("Dropout → Linear 768 → 256 → GELU", "new", W)], "h", "(B, 768)"),
            Row([Box("Linear 256 → 1", "dense", W)], "h", "(B, 256)"),
            Row([Box("promoter logit", "io", W)], "z", "(B, 1)"),
        ],
        footer="Tests whether the pretrained signal is present but unreachable through [CLS]",
    )


def parallel_hybrid() -> Figure:
    return Figure(
        "D · Encoder and motif scanner in parallel  (proposed, not yet built)",
        "A 264k CNN beats the 906k pretrained encoder here; late fusion asks whether the two are complementary",
        [
            Row([_INPUT]),
            Row([Box("Pretrained LOGO branch", "attention", 340,
                     note="embeddings → Conv1D module → Transformer × 2"),
                 Box("Motif-scanner branch", "conv", 340,
                     note="Conv1d k=3,5,7 · 128 filters · BatchNorm · GELU")],
                "ids", "(B, 102)"),
            Row([Box("[CLS] ⊕ mean ⊕ max", "pool", 340),
                 Box("Masked global max-pool", "pool", 340)]),
            Row([Box("Concatenate", "merge", W)], "", "(B, 768) + (B, 384)"),
            Row([Box("Dropout → Linear 1152 → 256 → GELU", "new", W)], "h", "(B, 1152)"),
            Row([Box("Linear 256 → 1", "dense", W)], "h", "(B, 256)"),
            Row([Box("promoter logit", "io", W)], "z", "(B, 1)"),
        ],
        footer="Ablate by freezing either branch: the question is whether attention adds anything "
               "convolution has not already found",
    )


FIGURES = {
    "01-as-implemented": as_implemented,
    "02-paper-conv1d": paper_conv1d,
    "03-pooled-head": pooled_head,
    "04-parallel-hybrid": parallel_hybrid,
}


def main() -> int:
    for name, build in FIGURES.items():
        path = OUT / f"{name}.svg"
        path.write_text(render(build()), encoding="utf-8")
        print(f"wrote {path.name}  ({path.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
