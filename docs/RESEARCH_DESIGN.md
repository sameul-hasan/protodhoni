# ProtoDhoni — Q2 Journal Research Design & Testing Guide

**Working Paper Title:**  
*ProtoDhoni: A From-Scratch Parametric Phonetic Pattern Finder with Dual Hyperspherical Prototypes for Open-Set Bangla Offensive Speech Detection*

**Repository:** `protodhoni` (`https://github.com/sameul-hasan/protodhoni`)  
**Target Venue:** Full Q2-level peer-reviewed journal + reproducible open-source benchmark and model weights.

---

## 1. Licensing, Attribution & Ethics

- **Code, Split Manifests & Weights:** Licensed under **Apache-2.0** (`LICENSE`).
- **Dataset Attribution:** Built on the **Bangla Abusive Audio Dataset (BAAD)** by Md. Fahad Hossain, Md. Al Abid Supto, Zannat Chowdhury, Hana Sultan Chowdhury, and Sheikh Abujar (*Data in Brief*, Vol. 48, 2023, `10.1016/j.dib.2023.109067`), licensed under **CC BY 4.0**. Raw BAAD audio is never redistributed in this repository; users obtain BAAD directly from Mendeley Data (`10.17632/w24g8xn23c.3`) and run our deterministic cleaning and split scripts.
- **Ethics & Responsible Release:**
  - **Content Warning:** The class taxonomy and error-analysis tables contain explicit Bangla profanity, slurs, and offensive expressions strictly for academic offensive-speech detection and content moderation research.
  - **Fairness & Dual-Use:** Evaluation explicitly audits dialect (20+ Bangladeshi districts) and gender (male/female) disparities using BAAD speaker metadata, and frames deployment around automated content moderation / parental-control bleeping rather than surveillance.

---

## 2. `BAAD-Clean` Dataset Audit & Canonical Protocol

An independent audit of BAAD v3 uncovered **6 undocumented data-quality anomalies** that must be corrected for leakage-free, reproducible benchmarking:

1. **Missing Extracted Clips:** The extracted `BAAD/` directory omits 15 clips present inside `BAAD.zip`. All **5,277** abusive clips must be ingested directly from `BAAD.zip`.
2. **Duplicate Abusive Folders & Typos:** The 114 raw folders in `BAAD.zip` collapse to **112 unique normalized slang classes** because `বাল পাকনা` and `মাদারি` each appear across two separate folders. Several folder labels also preserve spelling artifacts (e.g., `গাউড়াা`, `হাারামজাদা`, `হালাায় ভন্ড`, `গাঞ্জাখর`), which are normalized via Unicode NFC and canonical label mapping.
3. **Duplicate Close-Word Subtree:** `Abusive Close Words/` contains **41** unique top-level non-abusive word folders (824 clips) plus an identical nested mirror copy `Abusive Close Word/` (41 folders). The mirror subtree must be excluded to prevent 2× duplication and cross-split leakage.
4. **Cross-Set Label Conflict:** The word `বলদ` appears in both the abusive set and the close-word set. Removing it from the close-word set yields **40 clean phonetically close non-abusive classes**.
5. **Cross-Set Speaker ID Collision:** Abusive speakers (`1..60`) and close-word speakers (`1..23`) share overlapping numeric IDs. Speakers are prefixed (`a1..a60` vs. `c1..c23`) prior to speaker-disjoint splitting.
6. **Mixed Sample Rates & Channels:** Source WAVs span 16, 22.05, 44.1, and 48 kHz. All audio is resampled cleanly to **16 kHz mono**.

---

## 3. From-Scratch Mathematical Architecture (`ProtoDhoni`)

`ProtoDhoni` is a **100% from-scratch** compact (~0.5M–2M parameter) acoustic pattern finder requiring no pretrained speech weights.

### Stage 1: Parametric Sinc/Gabor Bandpass Filterbank
Operates directly on 16 kHz raw waveforms $x(t)$ using $K$ learnable bandpass filters parameterized solely by center frequency $f_c$ and bandwidth $\sigma$ (initialized on the Mel scale, constrained to physical Nyquist bounds):

$$\psi_k(t; f_c^{(k)}, \sigma^{(k)}) = \text{window}(t) \cdot \cos(2\pi f_c^{(k)} t) \cdot \exp\!\left(-\frac{t^2}{2(\sigma^{(k)})^2}\right)$$

Unlike fixed black-box spectrograms, $(f_c^{(k)}, \sigma^{(k)})$ are tuned mathematically by gradient descent and remain directly inspectable to verify which phonetic formant/fricative bands discriminate Bangla slang from confusable close words.

### Stage 2: Multi-Scale Pattern Encoder & Attentive Sub-Word Pooling
- Dilated depthwise-separable temporal-spectral convolutional blocks with multi-scale receptive fields capture both **short sub-word morphemes (~150–300 ms)** and **full word contours (~1.0–1.5 s)**.
- Frame-level temporal attention pooling localizes the active phonetic span inside a window and projects the utterance onto a $d$-dimensional unit hypersphere $z \in \mathbb{S}^{d-1}$ ($z = h / \|h\|_2$).

### Stage 3: Dual Hyperspherical Prototype Space ($\mathbb{S}^{d-1}$)
1. **Known Word Prototypes + Angular Margin (ArcFace/CosFace):**
   Each seen abusive class $y \in \{1, \dots, C_{\text{seen}}\}$ has a unit prototype $w_y \in \mathbb{S}^{d-1}$. An additive angular margin $m$ on $\cos(\theta_y + m)$ enforces tight intra-class clustering and high-confidence classification on known abusive words.
2. **Sub-Word Phonetic-Root Prototypes ($P_{\text{root}}$):**
   Models recurring Bangla abusive morpheme/phonetic families as auxiliary hyperspherical prototypes:
   `-চোদ-/-চুদ-`, `-খোর`, `হারাম-`, `মাগি-`, `বাল-`, `মারা-`, `শালা/হালা`, `কুত্ত-`, `পুত/পোলা`, `মাল-`, `পুটকি-`, `হেডা-`.
   This enables the model to mathematically recognize shared abusive phonetic structure even when a full word was held out from training.
3. **Explicit Close-Word Repulsion Loss:**
   For close non-abusive words and clean speech negatives $x_{\text{neg}}$, a repulsive angular margin enforces that similarity to the nearest abusive word or root prototype stays below a safety threshold ($\max_j \cos\theta_j \le \tau_{\text{repel}}$), directly suppressing close-word false alarms.
4. **EVT (Weibull) / Mahalanobis Tri-State Decision Rule:**
   Per-prototype tail distributions of angular/Mahalanobis distances are fit via Extreme Value Theory (Weibull) on validation speakers to produce calibrated tri-state boundaries:
   - `ABUSIVE`: inside the calibrated acceptance region of a known abusive word prototype.
   - `SUSPECTED_UNSEEN`: rejected as an exact known word, yet exhibits high calibrated similarity to a sub-word abusive root prototype or open-set abusive cone above the close-word/clean-speech threshold.
   - `NON_ABUSIVE`: falls within the non-abusive / close-word / silence/noise region.

---

## 4. Single Structured Output Schema

Every inference call (single clip or streaming window) emits **one unified, balanced JSON object**:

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

| Field | Type | Description |
|---|---|---|
| `decision` | `string` | One of `"ABUSIVE"`, `"SUSPECTED_UNSEEN"`, `"NON_ABUSIVE"` |
| `word` | `string \| null` | Predicted known Bangla slang label when `decision == "ABUSIVE"`, else `null` |
| `matched_root` | `string \| null` | Closest matched abusive phonetic root (for `ABUSIVE` or `SUSPECTED_UNSEEN`), else `null` |
| `confidence` | `float` | Calibrated decision probability in `[0.0, 1.0]` |
| `margin_score` | `float` | Signed separation margin above the calibrated abusive/non-abusive boundary (positive = abusive side, negative = non-abusive side) |
| `span_sec` | `[float, float] \| null` | Detected `[start_sec, end_sec]` span in continuous audio, or `null` for `NON_ABUSIVE` / unlocalized clips |

---

## 5. Two-Track Evaluation Protocol & Baselines

### Speaker-Disjoint Cross-Validation
- **Stratified Speaker-Disjoint 5-Fold CV:** Speakers are partitioned into 5 strictly disjoint folds stratified by **gender** and **district** using BAAD metadata (`BAAD_Unique_Speaker_information.xlsx` and close-word speaker metadata).
- **Reporting:** All primary metrics reported as `mean ± std` across the 5 folds with paired statistical significance tests (e.g., McNemar's test / paired bootstrap).
- **Ablation Fold:** **Fold 0** is fixed for deep component ablations and error analysis.

### Two-Track Data Protocol
- **Track 1 — Pure BAAD Closed Benchmark:** Strictly BAAD abusive clips + clean close words + synthetic silence/noise windows for zero-external-dependency reproducibility.
- **Track 2 — Open-Set Unseen-Word & Real-World Robustness:**
  - **Open-Set Unseen-Word Split:** Hold out **~15 morphologically related** unseen slang words (sharing trained roots like `-চোদ-`, `-খোর`, `হারাম-`, `মাগি-`, `বাল-`) **and ~5 morphologically unrelated** unseen slang words on **held-out speakers**, reporting both subgroups separately and honestly alongside close-word rejection.
  - **External Negatives & Real Noise:** Open-license public Bangla speech negatives (FLEURS / Common Voice / OpenSLR-53) + real background noise corpora (MUSAN / ESC-50) for open-set False-Alarm-Per-Hour (FAPH) and SNR stress testing.

### Baselines & Distillation Ablation
- **Classic & Compact Edge Baselines:** `MFCC + XGBoost`, `DS-CNN`, `MatchboxNet`, `BC-ResNet`, `ResNet-18`.
- **High-Capacity Pretrained SSL Baselines:** `Whisper-small` encoder, `Meta MMS-300M`.
- **Optional Distillation Ablation Row:** `ProtoDhoni + SSL Distillation` (using pre-cached teacher logits/embeddings) included strictly as an ablation row to quantify the accuracy vs. from-scratch efficiency trade-off.

---

## 6. Five Journal Analysis Modules

1. **Component Ablation Study:** Parametric Sinc/Gabor vs. fixed Log-Mel, without Close-Word Repulsion, without Sub-Word Prototypes, without EVT thresholding, and `+ SSL Distillation`.
2. **Dialect & Gender Fairness Analysis:** Per-district (20+ Bangladeshi districts) and male vs. female accuracy, F1, and false-alarm disparity breakdown.
3. **Noise & SNR Stress Test:** Macro-F1, `SUSPECTED_UNSEEN` recall, and close-word false-alarm rate evaluated at **Clean, 20 dB, 10 dB, 5 dB, and 0 dB** SNR.
4. **Streaming & Continuous Audio Evaluation:** Sliding-window detection (with `Raw Data/` 65 unsplit speaker recordings) + Open Bangla **False-Alarm-Per-Hour (FAPH)** on non-abusive Bangla speech.
5. **Interpretability & Edge Profiling:** Learned Gabor center-frequency/bandwidth distributions, hyperspherical prototype UMAP/t-SNE geometry, parameter count, FLOPs, ONNX model size, and M4/CPU inference latency vs. `Whisper-small` and `MMS-300M`.

---

## 7. 100% Local Execution Strategy (Apple Mac mini M4, 16 GB)

All experiments are engineered to run completely locally on a single **Apple M4 (16 GB unified memory)** machine (`~5–7 hours` total wall-clock across all stages, resumable per fold):

- **`float32` Numerical Stability:** Sinc/Gabor filterbanks, ArcFace angular margins, and EVT/Mahalanobis math run strictly in `float32` to prevent MPS half-precision NaNs.
- **Memory-Bounded SSL Baselines:** `Whisper-small` and `Meta MMS-300M` use LoRA / top-layer fine-tuning with gradient checkpointing (~4–8 GB peak RAM), and teacher outputs are cached once to disk prior to running the optional distillation ablation.
- **MPS Runtime Safeguards:** `PYTORCH_ENABLE_MPS_FALLBACK=1` and explicit `torch.mps.empty_cache()` between folds/experiments.

---

## 8. How to Test `ProtoDhoni` (Model Verification & User Testing Guide)

Once the model and scripts are implemented, you will be able to test `ProtoDhoni` at **four distinct levels**:

### A. Personal Audio & Live Microphone Test (Quick Sanity Check)
Test the trained model directly on your own voice or any `.wav` / `.mp3` recording and inspect the single structured JSON output:
- **Test a single recorded clip** (e.g., speaking a known slang word, a phonetically close clean word, or a new slang variant not in training):
  ```bash
  python scripts/infer.py --audio my_test.wav
  ```
- **Test live from your Mac microphone** (real-time sliding window printing a JSON event whenever `ABUSIVE` or `SUSPECTED_UNSEEN` triggers):
  ```bash
  python scripts/infer.py --mic --threshold 0.90
  ```
- **Verify all three output states manually:**
  1. Speak a known BAAD word $\rightarrow$ verify `decision: "ABUSIVE"` with the exact `word`, `matched_root`, and high `confidence`.
  2. Speak a clean close word from `Abusive Close Words/` $\rightarrow$ verify `decision: "NON_ABUSIVE"` (and negative `margin_score`).
  3. Speak a compound/unseen slang sharing a root (held out during training) $\rightarrow$ verify `decision: "SUSPECTED_UNSEEN"` with `word: null` and the expected `matched_root`.

### B. Long Continuous Audio & Streaming Bleep Test
Run the sliding-window detector over long recordings (like BAAD's 65 unsplit `Raw Data/` files or conversational Bangla audio) to verify timestamp localization (`span_sec`) and optional audio bleeping:
```bash
python scripts/infer.py --audio long_recording.wav --stream --bleep output_bleeped.wav
```

### C. Scientific Benchmark Verification (Automated Reproducibility Suite)
Run the automated evaluation suite on strictly held-out speakers and unseen words (zero data leakage):
1. **Track 1 (5-Fold Speaker-Disjoint Closed Benchmark):** Computes per-fold and `mean ± std` Accuracy, Macro-F1, Close-Word Rejection Rate, and paired significance tests against all baselines.
2. **Track 2 (Open-Set Unseen-Word & External Bangla Test):** Reports AUROC/AUPR and tri-state confusion matrices separately for:
   - Seen slang words (unseen speakers)
   - Unseen morphologically related slang words (target: `SUSPECTED_UNSEEN`)
   - Unseen unrelated slang words
   - BAAD close non-abusive words
   - External normal Bangla speech (False-Alarm-Per-Hour / FAPH)

### D. Stress, Fairness & Edge-Deployment Tests
1. **SNR Noise Test:** Automatically mixes validation/test clips with MUSAN/ESC-50 noise at `20 / 10 / 5 / 0 dB` to plot degradation curves.
2. **Dialect & Gender Audit:** Verifies performance across BAAD's 20+ districts and male/female speakers.
3. **ONNX Parity & Latency Test:** Exports `ProtoDhoni` to `.onnx`, verifies numerical output parity against PyTorch (`max_abs_diff < 1e-5`), and benchmarks real-time factor (RTF) and memory footprint on Apple M4 CPU/MPS.
