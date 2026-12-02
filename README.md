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

## Documentation

- Full Q2 journal research blueprint, mathematical formulation, evaluation protocol, and testing guide:
  - [`docs/RESEARCH_DESIGN.md`](docs/RESEARCH_DESIGN.md)
- Related work synthesis, research gap matrix, and verified BibTeX citations:
  - [`docs/LITERATURE_REVIEW.md`](docs/LITERATURE_REVIEW.md)
  - [`paper/references.bib`](paper/references.bib)

---

## Planned Repository Structure

```text
protodhoni/
├── README.md
├── LICENSE                      # Apache-2.0
├── docs/
│   └── RESEARCH_DESIGN.md       # Full Q2 research blueprint & testing guide
├── configs/                     # Experiment YAML configs (Track 1, Track 2, ablations)
├── data_audit/                  # BAAD-Clean audit, root taxonomy, 5-fold & unseen splits
├── src/protodhoni/              # Sinc/Gabor frontend, encoder, dual prototypes, streaming, ONNX
├── scripts/                     # Training, 5-fold CV, ablations, SNR/fairness/FAPH, CLI inference
└── paper/                       # Automated PNG/PDF figure & LaTeX table generators + manuscript
```

---

## Testing Overview (Once Implemented)

1. **Single Clip / Live Mic Test:** Run `python scripts/infer.py --audio sample.wav` or `--mic` to inspect the structured JSON decision (`ABUSIVE` / `SUSPECTED_UNSEEN` / `NON_ABUSIVE`).
2. **Continuous Streaming & Bleeping:** Run sliding-window inference on long recordings to verify `span_sec` timestamps and audio bleeping.
3. **Track 1 & Track 2 Benchmarks:** Evaluate speaker-disjoint 5-fold CV (`mean ± std`), held-out unseen slang words, close-word rejection, and open Bangla False-Alarm-Per-Hour (FAPH).
4. **Stress, Fairness & ONNX Profiling:** Evaluate across `Clean–0 dB` SNR noise, 20+ districts & gender fairness, and ONNX parity/latency on Apple M4.

---

## Dataset Attribution & License

- **Code & Weights:** [Apache-2.0](LICENSE).
- **BAAD Dataset:** Obtain the raw dataset directly from Mendeley Data (`10.17632/w24g8xn23c.3`) and cite:
  > Md. Fahad Hossain, Md. Al Abid Supto, Zannat Chowdhury, Hana Sultan Chowdhury, and Sheikh Abujar. *"BAAD: A multipurpose dataset for automatic Bangla offensive speech recognition."* Data in Brief, 48 (2023): 109067. https://doi.org/10.1016/j.dib.2023.109067
