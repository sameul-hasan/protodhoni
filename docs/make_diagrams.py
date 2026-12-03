"""Generate the documentation diagrams (docs/images/*.png).

Usage:
    python docs/make_diagrams.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

OUT = Path(__file__).resolve().parent / "images"
OUT.mkdir(parents=True, exist_ok=True)

BG = "#FAF9F5"
INK = "#121716"
MUTED = "#5A6360"
LINE = "#CFCCC2"
TEAL, TEAL_SOFT = "#0D6659", "#E6F2EF"
RED, RED_SOFT = "#C53B27", "#FAEAE6"
AMBER, AMBER_SOFT = "#A65E00", "#FBF1E0"
GREY_SOFT = "#F0EEE7"
BLUE, BLUE_SOFT = "#2F5D8C", "#E8EFF7"

plt.rcParams["font.family"] = "DejaVu Sans"


def canvas(w: float, h: float, xmax: float, ymax: float):
    fig = plt.figure(figsize=(w, h), facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, lines=(), edge=TEAL, fill="white", title_color=None,
        title_size=11.5, line_size=9.6, tag=None):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0,rounding_size=1.2",
            linewidth=1.6, edgecolor=edge, facecolor=fill, zorder=2,
        )
    )
    n = len(lines)
    top = y + h - 2.3
    ax.text(x + w / 2, top, title, ha="center", va="top", fontsize=title_size,
            fontweight="bold", color=title_color or INK, zorder=3)
    if n:
        gap = 2.55
        start = top - 3.6
        for i, ln in enumerate(lines):
            ax.text(x + w / 2, start - i * gap, ln, ha="center", va="top",
                    fontsize=line_size, color=MUTED, zorder=3)
    if tag:
        ax.text(x + 1.1, y + h + 0.9, tag, ha="left", va="bottom", fontsize=8.6,
                fontweight="bold", color=edge, zorder=3)


def arrow(ax, x1, y1, x2, y2, color=INK, style="-|>", rad=0.0, lw=1.6, ls="-"):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14,
            linewidth=lw, color=color, connectionstyle=f"arc3,rad={rad}",
            linestyle=ls, zorder=1,
        )
    )


def title(ax, text, sub, xmax, ymax):
    ax.text(2, ymax - 2.2, text, ha="left", va="top", fontsize=16, fontweight="bold", color=INK)
    ax.text(2, ymax - 6.6, sub, ha="left", va="top", fontsize=10.2, color=MUTED)


# --------------------------------------------------------------------------
# 1. Architecture
# --------------------------------------------------------------------------
def architecture():
    xmax, ymax = 132, 62
    fig, ax = canvas(17.5, 8.2, xmax, ymax)
    title(ax, "ProtoDhoni architecture",
          "695,745 parameters (Track 2, 92 words) · no pretrained weights · input is a 1.5 s clip at 16 kHz",
          xmax, ymax)

    cy = 25
    box(ax, 2, cy - 8, 15, 18, "Raw waveform",
        ["1.5 s", "16 kHz mono", "24,000 samples"], edge=MUTED, fill="white", tag="INPUT")
    box(ax, 21, cy - 8, 20, 18, "Gabor filterbank",
        ["64 learnable filters", "kernel 401, stride 160", "f_c 50-7600 Hz", "sigma 1.5-12 ms", "output 64 x 150"],
        edge=TEAL, fill=TEAL_SOFT, tag="1  FRONTEND")
    box(ax, 45, cy - 8, 21, 18, "Pattern encoder",
        ["stem conv 64 to 192", "multi-scale block", "dilations 1, 2, 4", "average pool /2", "output 192 x 75"],
        edge=TEAL, fill=TEAL_SOFT, tag="2  ENCODER")

    # branches
    box(ax, 71, 38, 23, 16, "Root branch",
        ["1x1 projection per frame", "L2 normalised", "z_root_seq: 75 x 192"],
        edge=AMBER, fill=AMBER_SOFT, tag="SUB-WORD")
    box(ax, 71, 4, 23, 16, "Word branch",
        ["3 more multi-scale blocks", "attentive mean + std pool", "z_word: 192, L2 normalised"],
        edge=RED, fill=RED_SOFT, tag="WHOLE WORD")

    box(ax, 99, 38, 16, 16, "Root prototypes",
        ["12 roots", "cosine per frame", "mean of top K = 8"],
        edge=AMBER, fill="white", tag="3  HYPERSPHERE")
    box(ax, 99, 4, 16, 16, "Word prototypes",
        ["92 or 112 words", "cosine score", "ArcFace margin 0.25"],
        edge=RED, fill="white")

    box(ax, 119, cy - 11, 12, 24, "EVT",
        ["Weibull", "tri-state", "calibrator", "", "4  OUTPUT"],
        edge=INK, fill=GREY_SOFT, title_size=12)

    # arrows main
    arrow(ax, 17, cy + 1, 21, cy + 1)
    arrow(ax, 41, cy + 1, 45, cy + 1)
    arrow(ax, 66, cy + 4, 71, 44, rad=-0.15)
    arrow(ax, 66, cy - 2, 71, 14, rad=0.15)
    arrow(ax, 94, 46, 99, 46)
    arrow(ax, 94, 12, 99, 12)
    arrow(ax, 115, 46, 119, cy + 9, rad=-0.2)
    arrow(ax, 115, 12, 119, cy - 7, rad=0.2)

    # loss strip
    ax.add_patch(FancyBboxPatch((2, 25 - 22.5), 0.01, 0.01, alpha=0))
    ax.text(2, 1.2,
            "Training loss = ArcFace(word)  +  0.6 x root BCE  +  1.5 x close-word repulsion.      "
            "Output: decision, word, matched_root, confidence, margin_score, span_sec.",
            fontsize=9.6, color=MUTED, ha="left", va="bottom")
    fig.savefig(OUT / "architecture.png", dpi=190, facecolor=BG)
    plt.close(fig)


# --------------------------------------------------------------------------
# 2. Data and splits
# --------------------------------------------------------------------------
def data_pipeline():
    xmax, ymax = 132, 78
    fig, ax = canvas(17.5, 10.3, xmax, ymax)
    title(ax, "Training data: from BAAD to BAAD-Clean and the evaluation tracks",
          "Folds are speaker-disjoint, so scores measure generalisation to voices the model never heard",
          xmax, ymax)

    y = 52
    box(ax, 2, y, 26, 18, "BAAD (raw)",
        ["Hossain et al. 2023", "CC BY 4.0", "not redistributed here"], edge=MUTED, tag="SOURCE")
    box(ax, 33, y, 34, 18, "Audit and clean",
        ["15 clips recovered from the zip", "114 folders merged to 112 classes", "mirror subtree and overlap removed",
         "speaker IDs made unique, 16 kHz mono"], edge=TEAL, fill=TEAL_SOFT, tag="6 FIXES",
        line_size=9.2)
    box(ax, 72, y, 28, 18, "BAAD-Clean",
        ["6,078 clips in total", "5,277 abusive: 112 classes, 60 speakers",
         "801 harmless: 40 classes, 23 speakers"], edge=TEAL, fill="white", tag="RESULT", line_size=9.0)
    box(ax, 105, y, 25, 18, "5 folds",
        ["speaker-disjoint", "gender and region", "stratified, seed 42"], edge=BLUE, fill=BLUE_SOFT, tag="SPLIT")
    arrow(ax, 28, y + 9, 33, y + 9)
    arrow(ax, 67, y + 9, 72, y + 9)
    arrow(ax, 100, y + 9, 105, y + 9)

    # fold rotation grid
    gx, gy, cw, ch = 4, 7, 9.2, 4.9
    ax.text(gx, gy + 5 * ch + 3.2, "How folds are used (example: test fold f)", fontsize=10.8,
            fontweight="bold", color=INK, ha="left")
    for r in range(5):
        for c in range(5):
            if c == r:
                col, lab = RED_SOFT, "test"
                ec = RED
            elif c == (r + 1) % 5:
                col, lab = AMBER_SOFT, "val"
                ec = AMBER
            else:
                col, lab = TEAL_SOFT, "train"
                ec = TEAL
            ax.add_patch(FancyBboxPatch((gx + c * cw + 0.3, gy + (4 - r) * ch + 0.3), cw - 0.6, ch - 0.6,
                                        boxstyle="round,pad=0,rounding_size=0.6",
                                        facecolor=col, edgecolor=ec, linewidth=1.1))
            ax.text(gx + c * cw + cw / 2, gy + (4 - r) * ch + ch / 2, lab, ha="center", va="center",
                    fontsize=8.6, color=ec, fontweight="bold")
        ax.text(gx - 0.8, gy + (4 - r) * ch + ch / 2, f"f={r}", ha="right", va="center", fontsize=9, color=MUTED)
    for c in range(5):
        ax.text(gx + c * cw + cw / 2, gy - 1.2, f"fold {c}", ha="center", va="top", fontsize=8.8, color=MUTED)

    # tracks
    box(ax, 58, 28, 34, 17, "Track 1: closed set",
        ["train on all 112 slang classes", "plus 40 harmless close words", "measures: word accuracy, rejection"],
        edge=TEAL, fill=TEAL_SOFT, tag="TRACK 1", line_size=9.2)
    box(ax, 96, 28, 34, 17, "Track 2: open set",
        ["train on 92 classes + 40 close words", "20 slang words fully held out", "15 share a root, 5 unrelated"],
        edge=AMBER, fill=AMBER_SOFT, tag="TRACK 2", line_size=9.2)
    box(ax, 58, 6, 72, 16, "Hardened model: extra open Bangla speech (FLEURS bn_in)",
        ["80 files: training negatives (6 random 1.5 s crops each, per epoch)",
         "20 files: validation and calibration (60 fixed crops)",
         "50 files: final test only, 11.04 min, never used for training or tuning"],
        edge=BLUE, fill=BLUE_SOFT, tag="OPTIONAL", line_size=9.2)
    arrow(ax, 117, 52, 75, 45, rad=0.15, color=BLUE)
    arrow(ax, 117, 52, 113, 45, rad=0.0, color=BLUE)
    fig.savefig(OUT / "data_and_splits.png", dpi=190, facecolor=BG)
    plt.close(fig)


# --------------------------------------------------------------------------
# 3. Training process
# --------------------------------------------------------------------------
def training():
    xmax, ymax = 132, 60
    fig, ax = canvas(17.5, 8.0, xmax, ymax)
    title(ax, "Training and calibration process",
          "One run: 40 epochs, AdamW, about 140-175 s on an Apple M4 (MPS). The test fold is scored once, at the end.",
          xmax, ymax)

    y = 22
    box(ax, 2, y, 23, 19, "Train folds",
        ["3 folds of speakers", "+ silence examples", "(15% of close-word count)"], edge=TEAL, fill=TEAL_SOFT, tag="DATA")
    box(ax, 30, y, 28, 19, "Augment (train only)",
        ["speed 0.93x - 1.07x", "gain 0.6x - 1.4x", "noise SNR 12-32 dB", "time mask, random placement"],
        edge=AMBER, fill=AMBER_SOFT, tag="STEP 1", line_size=9.2)
    box(ax, 63, y, 24, 19, "Model + loss",
        ["ArcFace word", "+ 0.6 x root BCE", "+ 1.5 x repulsion", "grad clip 5.0"], edge=RED, fill=RED_SOFT, tag="STEP 2")
    box(ax, 92, y, 38, 19, "Validate every epoch",
        ["score = 0.7 x word accuracy", "+ 0.3 x negative separation", "keep the best epoch's weights"],
        edge=BLUE, fill=BLUE_SOFT, tag="STEP 3", line_size=9.2)
    arrow(ax, 25, y + 9.5, 30, y + 9.5)
    arrow(ax, 58, y + 9.5, 63, y + 9.5)
    arrow(ax, 87, y + 9.5, 92, y + 9.5)
    # epoch loop
    arrow(ax, 111, y - 0.2, 44, y - 0.2, rad=0.28, color=MUTED, ls="--")
    ax.text(77, y - 6.6, "repeat for 40 epochs (cosine learning-rate schedule, start 2e-3)",
            ha="center", va="center", fontsize=9.6, color=MUTED)

    y2 = 2.5
    box(ax, 30, y2, 33, 12.5, "EVT calibration",
        ["fit Weibull tails on validation", "thresholds at ~6% negative accept"], edge=INK, fill=GREY_SOFT,
        tag="STEP 4", line_size=9.2, title_size=11)
    box(ax, 68, y2, 29, 12.5, "Score test fold once",
        ["held-out speakers", "metrics.json + checkpoint"], edge=TEAL, fill="white",
        tag="STEP 5", line_size=9.2, title_size=11)
    arrow(ax, 111, y + 0.5, 63, y2 + 10, rad=-0.0, color=INK)
    arrow(ax, 63, y2 + 6, 68, y2 + 6)
    ax.text(2, 4.2, "Hardened variant:\nSNR 3-30 dB, plus\nFLEURS negatives",
            fontsize=9.2, color=BLUE, ha="left", va="center", fontweight="bold")
    fig.savefig(OUT / "training_process.png", dpi=190, facecolor=BG)
    plt.close(fig)


# --------------------------------------------------------------------------
# 4. Decision rule
# --------------------------------------------------------------------------
def diamond(ax, cx, cy, w, h, text, edge=INK, fill="white", size=9.4):
    ax.add_patch(Polygon([(cx - w / 2, cy), (cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2)],
                         closed=True, facecolor=fill, edgecolor=edge, linewidth=1.6, zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=size, color=INK, zorder=3, linespacing=1.35)


def decision():
    xmax, ymax = 132, 56
    fig, ax = canvas(17.5, 7.4, xmax, ymax)
    title(ax, "How a clip becomes one of three decisions",
          "Thresholds tau_word and tau_root are fitted on the validation fold, never on the test fold",
          xmax, ymax)

    box(ax, 2, 20, 26, 17, "Network scores",
        ["best word cosine", "EVT probability p_EVT", "best root cosine"], edge=TEAL, fill=TEAL_SOFT, tag="INPUT")
    diamond(ax, 52, 28.5, 32, 21, "word cosine >= tau_word\nAND p_EVT >= 0.05 ?")
    diamond(ax, 92, 28.5, 36, 21, "root cosine >= tau_root\nOR (word cosine >= 0.88 tau_word\nAND root cosine >= 0.25) ?", size=8.7)
    box(ax, 52 - 12, 3, 24, 11, "ABUSIVE", ["a trained word matched"], edge=RED, fill=RED_SOFT, title_color=RED, title_size=12)
    box(ax, 92 - 14, 3, 28, 11, "SUSPECTED_UNSEEN", ["root matched, word unknown"], edge=AMBER, fill=AMBER_SOFT,
        title_color=AMBER, title_size=11.5)
    box(ax, 114, 23, 17, 11, "NON_ABUSIVE", ["clean or look-alike"], edge=TEAL, fill=TEAL_SOFT,
        title_color=TEAL, title_size=11)

    arrow(ax, 28, 28.5, 36, 28.5)
    arrow(ax, 68, 28.5, 74, 28.5)
    ax.text(71, 30.6, "no", fontsize=9.6, color=MUTED, ha="center", fontweight="bold")
    arrow(ax, 110, 28.5, 114, 28.5)
    ax.text(112, 30.6, "no", fontsize=9.6, color=MUTED, ha="center", fontweight="bold")
    arrow(ax, 52, 18, 52, 14)
    ax.text(53.4, 16, "yes", fontsize=9.6, color=MUTED, ha="left", fontweight="bold")
    arrow(ax, 92, 18, 92, 14)
    ax.text(93.4, 16, "yes", fontsize=9.6, color=MUTED, ha="left", fontweight="bold")
    fig.savefig(OUT / "decision_rule.png", dpi=190, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    data_pipeline()
    training()
    decision()
    print(f"Wrote diagrams to {OUT}")
