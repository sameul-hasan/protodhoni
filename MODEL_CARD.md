---
language:
- bn
license: apache-2.0
tags:
- audio-classification
- keyword-spotting
- open-set-recognition
- bangla
- offensive-speech-detection
- hyperspherical-prototypes
- sincnet-gabor
datasets:
- baad
metrics:
- accuracy
- f1
- roc_auc
---

# ProtoDhoni: Open-Set Bangla Offensive Speech Detector

> **Content Warning:** This model and associated taxonomy detect explicit Bangla profanity, slurs, and offensive expressions strictly for automated content moderation, parental-control bleeping, and academic speech-safety research.

**ProtoDhoni** (*Parametric Phonetic Pattern Finder with Dual Hyperspherical Prototypes*) is a compact (**695,745 parameters**, **2.69 MB ONNX**), **100% from-scratch** acoustic model for open-set Bangla offensive speech detection on **16 kHz mono audio**.

Instead of relying on heavy black-box foundation models or closed-set Softmax classifiers that false-alarm on phonetically similar clean words, `ProtoDhoni` unifies:
1. **Parametric Gabor Bandpass Filterbank** ($f_c, \sigma$) operating directly on 16 kHz raw waveforms.
2. **Multi-Scale Dilated Pattern Encoder** with Local Multi-Instance (MIL) sub-word scanning.
3. **Decoupled Dual Hyperspherical Prototypes** ($\mathbb{S}_w^{d-1}$ for known slang words with ArcFace margins + $\mathbb{S}_r^{d-1}$ for 12 recurring Bangla abusive phonetic roots) with explicit **Close-Word Repulsion Loss**.
4. **Weibull Extreme Value Theory (EVT) Tri-State Calibration** producing a single unified structured JSON output: `ABUSIVE`, `SUSPECTED_UNSEEN`, or `NON_ABUSIVE`.

---

## Structured Output Format

```json
{
  "decision": "ABUSIVE | SUSPECTED_UNSEEN | NON_ABUSIVE",
  "word": "হারামখোর",
  "matched_root": "হারাম",
  "confidence": 0.96,
  "margin_score": 0.42,
  "span_sec": [1.2, 2.1]
}
```

- **`ABUSIVE`**: High-confidence match inside a trained Bangla slang word's EVT/angular acceptance cone.
- **`SUSPECTED_UNSEEN`**: Does not match a trained word exactly, yet activates a learned abusive sub-word phonetic root (`-চোদ-`, `-খোর`, `হারাম-`, `মাগি-`, `বাল-`, etc.) above the calibrated close-word boundary.
- **`NON_ABUSIVE`**: Clean Bangla speech, phonetically confusable non-abusive words, or background noise/silence.

---

## Verified Benchmark Results (`BAAD-Clean`, Speaker-Disjoint)

### Track 1: 5-Fold Stratified Speaker-Disjoint Cross-Validation (All 112 Slang Classes + 40 Clean Close Words)

| Metric | 5-Fold Mean ± Std |
|---|---|
| **112-Class Word Accuracy** | **93.61 ± 1.63%** |
| **112-Class Macro-F1** | **0.9355 ± 0.0166** |
| **Tri-State Seen Abusive Recall** | **85.25 ± 4.89%** |
| **Close-Word Rejection Rate** | **86.33 ± 4.01%** |
| **Binary AUROC** | **0.9434 ± 0.0222** |

### Track 2: 5-Fold Stratified Speaker-Disjoint Cross-Validation (6,078 Out-of-Fold Clips; 92 Seen + 20 Unseen Slang Words + 40 Clean Close Words)

| Metric | 5-Fold Mean ± Std |
|---|---|
| **Seen Word Accuracy (Closed-Set)** | **94.02 ± 1.81%** |
| **Seen Macro-F1** | **0.9405 ± 0.0196** |
| **Tri-State Seen Abusive Recall** | **87.35 ± 2.02%** |
| **Close-Word Rejection Rate** | **85.25 ± 3.89%** |
| **Binary AUROC** | **0.8940 ± 0.0188** |
| **Unseen Root-Sharing Slang Recall** | **44.40 ± 10.69%** (`32.07 ± 7.84%` via `SUSPECTED_UNSEEN`) |
| **Unseen Unrelated Slang Recall** | `17.88 ± 7.78%` |

### Multi-SNR & Open-Speech Hardened Variant (Fold 0, `3–30 dB` + 80 Train / 20 Val FLEURS Negatives)
- **BAAD Fold 0 Seen Word Accuracy:** `93.57%` (vs. `91.87%` baseline) | **Unseen Related Recall:** `43.31%` (`37.01%` via `SUSPECTED_UNSEEN`)
- **Severe Noise:** `+6.55 pp` at `5 dB` (`77.79% -> 84.34%`) and `+18.45 pp` at `0 dB` (`51.21% -> 69.66%`)
- **Held-Out 50 Continuous FLEURS-bn Sentences (`11.04 min`):** `96.00%` clip rejection, **`0` `ABUSIVE` false alarms**, `SUSPECTED_UNSEEN` dropped **89.0%** (`13.94 -> 1.54 FAPM`)

### Edge Deployment Profile (Apple M4 CPU ONNXRuntime)
- **Model Parameters:** `695,745` (`Track 2`) / `699,585` (`Track 1`)
- **ONNX File Size:** `2.692 MB`
- **CPU Inference Latency:** `0.528 ms` per 1.5 s window (**RTF = `0.00035`**)
- **PyTorch vs. ONNX Max Numerical Diff:** `1.36e-5`

### Baseline Open-Bangla Speech (`google/fleurs` `bn_in`, 150 Clips / 33.33 min)
- **`ABUSIVE` False Alarms:** `3` events across `33.33 min` (**`0.09` FAPM / `5.4` FAPH**)
- **`SUSPECTED_UNSEEN` Triggers:** `468` events (`14.04` FAPM) without open-speech hardening (`1.54 FAPM` after hardening on the 50 held-out sentences).

---

## Quick Usage

```bash
# Single clip structured JSON inference
python scripts/infer.py --checkpoint work/cv_t2/fold_0/checkpoint.pt --audio sample.wav

# Continuous streaming + automated 1 kHz bleeping
python scripts/infer.py --checkpoint work/cv_t2/fold_0/checkpoint.pt --audio long.wav --stream --bleep censored.wav
```

---

## Ethical Considerations, Fairness & Limitations

- **Gender & Dialect Fairness (5-Fold Out-of-Fold Audit):** Male `94.50%` vs. Female `93.06%` seen accuracy (`1.44%` gap; close-word rejection `85.40%` vs. `85.77%`). Dhaka speakers achieve `96.00%` vs. `92.45%` for Non-Dhaka districts (`3.55%` regional gap, with lower recall on underrepresented accents such as Tangail `82.19%`).
- **Noise & Domain Limitations:** BAAD contains isolated spoken words rather than spontaneous multi-speaker conversational sentences; performance degrades under severe SNR (`<= 5 dB`) unless augmented with matching background noise.
- **Responsible Use:** Intended solely for automated audio moderation, toxicity filtering, and academic research—never for individual speaker profiling or surveillance.

---

## Citation & Dataset Attribution

- **Code & Model Weights:** Apache-2.0 (`LICENSE`)
- **BAAD Dataset (CC BY 4.0):** Obtain directly from Mendeley Data (`10.17632/w24g8xn23c.3`) and cite:
  > Md. Fahad Hossain, Md. Al Abid Supto, Zannat Chowdhury, Hana Sultan Chowdhury, and Sheikh Abujar. *"BAAD: A multipurpose dataset for automatic Bangla offensive speech recognition."* Data in Brief, 48 (2023): 109067. https://doi.org/10.1016/j.dib.2023.109067
