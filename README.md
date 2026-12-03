# ProtoDhoni

**ProtoDhoni** (*Parametric Phonetic Pattern Finder with Dual Hyperspherical Prototypes*) is an open-source, from-scratch speech keyword-spotting and open-set detection framework for **Bangla Offensive Speech Recognition** on the **BAAD** dataset.

> **Content Warning:** This repository processes and documents explicit Bangla profanity and slurs strictly for academic offensive-speech detection, content moderation, and robustness research.

---

## Key Highlights

- **100% From-Scratch Mathematical Model:** Combines a learnable **Parametric Sinc/Gabor Filterbank** ($f_c, \sigma$), a **Multi-Scale Pattern Encoder** with attentive sub-word pooling, and **Dual Hyperspherical Prototypes** ($\mathbb{S}^{d-1}$) with ArcFace angular margins, sub-word phonetic-root prototypes, explicit close-word repulsion loss, and EVT (Weibull)/Mahalanobis tri-state thresholding.
- **Tri-State Open-Set Detection:** Distinguishes known abusive slang (`ABUSIVE`), unseen slang sharing abusive phonetic roots (`SUSPECTED_UNSEEN`), and clean/confusable speech (`NON_ABUSIVE`).
- **Single Unified Structured Output:**
  ```json
  {
    "decision": "ABUSIVE",
    "word": "হারামখোর",
    "matched_root": "হারাম",
    "confidence": 0.96,
    "margin_score": 0.42,
    "span_sec": [1.2, 2.1]
  }
  ```
- **Leakage-Free `BAAD-Clean` Protocol:** Audits and fixes 6 data anomalies in BAAD v3 (5,277 clips from `BAAD.zip`, 112 unique slang classes, 40 clean close words after removing `বলদ` overlap and duplicate subtrees, `a*`/`c*` speaker prefixing, 16 kHz mono normalization) with **Stratified Speaker-Disjoint 5-Fold CV**.
- **Single-Machine Reproducibility:** Engineered to run end-to-end locally on an **Apple Mac mini M4 (16 GB)**.

---

## Documentation & Manuscript

- Q2 journal manuscript draft (LaTeX + BibTeX):
  - [`paper/manuscript.tex`](paper/manuscript.tex)
  - [`paper/references.bib`](paper/references.bib)
- Hugging Face Model Card & Responsible Use Disclosure:
  - [`MODEL_CARD.md`](MODEL_CARD.md)
- Full research design blueprint and literature synthesis:
  - [`docs/RESEARCH_DESIGN.md`](docs/RESEARCH_DESIGN.md)
  - [`docs/LITERATURE_REVIEW.md`](docs/LITERATURE_REVIEW.md)

---

## Verified Benchmark Highlights (`BAAD-Clean`, Apple M4 16 GB)

- **Track 1 (5-Fold Speaker-Disjoint CV, All 112 Abusive Classes + 40 Close Words):**
  - **112-Class Accuracy:** `93.61 ± 1.63%` (Macro-F1: `0.9355 ± 0.0166`)
  - **Tri-State Abusive Recall:** `85.25 ± 4.89%` | **Close-Word Rejection:** `86.33 ± 4.01%` | **AUROC:** `0.9434 ± 0.0222`
- **Track 2 (5-Fold Speaker-Disjoint CV, 92 Seen + 20 Unseen Slang + 40 Close Words):**
  - **Seen Word Accuracy:** `94.02 ± 1.81%` (Macro-F1: `0.9405 ± 0.0196`)
  - **Tri-State Seen Abusive Recall:** `87.35 ± 2.02%` | **Close-Word Rejection:** `85.25 ± 3.89%` | **AUROC:** `0.8940 ± 0.0188`
  - **Unseen Root-Sharing Slang Recall:** `44.40 ± 10.69%` (`32.07 ± 7.84%` via `SUSPECTED_UNSEEN`) vs. `17.88 ± 7.78%` on unrelated unseen words
- **Fold 0 Baseline Comparison (`695K` Params vs. Compact & SSL Baselines):**
  - Significantly outperforms `DS-CNN` (`76.82%`), `BC-ResNet-4` (`74.15%`), `MatchboxNet` (`85.07%`), and `ResNet-18` (`2.82M` params: `87.86%`, McNemar $p=6.10\times 10^{-4}$) at `91.87%` with $4\times$ fewer parameters; `+ SSL Distillation` (from `Whisper-small` `99.39%` / `MMS-300M` `98.54%`) lifts close-word rejection to `91.36%`.
- **Multi-SNR (`3–30 dB`) + Open-Speech `FLEURS` Hardening (Fold 0):**
  - Improves clean seen accuracy (`91.87% -> 93.57%`), `5 dB` accuracy (`77.79% -> 84.34%`), `0 dB` accuracy (`51.21% -> 69.66%`), and cuts streaming `SUSPECTED_UNSEEN` false alarms on 50 held-out `FLEURS-bn` sentences by **89.0%** (`13.94 -> 1.54` FAPM) with `0` `ABUSIVE` false alarms.
- **ONNX Edge Profile (Apple M4 CPU):** `2.692 MB`, **`0.528 ms/clip`** (`RTF = 0.00035`), PyTorch parity `1.36e-5`.

---

## Repository Structure

```text
protodhoni/
├── README.md
├── MODEL_CARD.md                # Model card & responsible use documentation
├── LICENSE                      # Apache-2.0
├── docs/
│   ├── RESEARCH_DESIGN.md       # Full Q2 research blueprint & testing guide
│   └── LITERATURE_REVIEW.md     # 35 numbered IEEE-aligned references
├── data_audit/                  # BAAD-Clean audit, root taxonomy, 5-fold & unseen splits
├── src/protodhoni/              # Parametric Gabor frontend, encoder, dual prototypes, streaming, ONNX
├── scripts/                     # Training, 5-fold CV, ablations, mitigation, McNemar, CLI inference
├── tests/                       # Pytest verification suite (16/16 passing)
└── paper/                       # Figure/table generators + Q2 LaTeX manuscript & references.bib
```

---

## Reproduction & Testing Commands

```bash
# Run unit tests
.venv/bin/pytest -v tests/test_protodhoni.py

# Track 1 & Track 2 training / 5-fold CV
.venv/bin/python scripts/train_protodhoni.py --track 1 --fold 0 --epochs 40 --out-dir work/cv_t1/fold_0
.venv/bin/python scripts/train_protodhoni.py --track 2 --fold 0 --epochs 40 --out-dir work/cv_t2/fold_0

# Multi-SNR + FLEURS hardened training & evaluation
.venv/bin/python scripts/train_protodhoni.py --track 2 --fold 0 --epochs 40 --min-snr-db 3.0 --max-snr-db 30.0 --extra-negatives-dir work/external_fleurs_bn --out-dir work/ablations_t2_f0/hardened_fleurs_snr
.venv/bin/python scripts/eval_mitigation.py
.venv/bin/python scripts/eval_significance.py

# Regenerate all figures (PNG/PDF) and LaTeX tables
.venv/bin/python paper/generate_figures.py
.venv/bin/python paper/generate_tables.py

# Single-clip or streaming inference (+ optional bleeping)
.venv/bin/python scripts/infer.py --checkpoint work/cv_t2/fold_0/checkpoint.pt --audio sample.wav
```

---

## Dataset Attribution & License

- **Code & Weights:** [Apache-2.0](LICENSE).
- **BAAD Dataset:** Obtain the raw dataset directly from Mendeley Data (`10.17632/w24g8xn23c.3`) and cite:
  > Md. Fahad Hossain, Md. Al Abid Supto, Zannat Chowdhury, Hana Sultan Chowdhury, and Sheikh Abujar. *"BAAD: A multipurpose dataset for automatic Bangla offensive speech recognition."* Data in Brief, 48 (2023): 109067. https://doi.org/10.1016/j.dib.2023.109067
