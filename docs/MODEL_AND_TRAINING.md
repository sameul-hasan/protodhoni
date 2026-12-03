# ProtoDhoni: Model Structure, Training Data and Training Process

This document explains how ProtoDhoni is built, what it is trained on, and how it is trained and evaluated. All numbers come from the code in this repository and the logs in `work/logs/` (local, not committed). Where a result is weak or a design choice has a cost, it is stated.

- [1. What the model does](#1-what-the-model-does)
- [2. Model structure](#2-model-structure)
- [3. Training data](#3-training-data)
- [4. Training process](#4-training-process)
- [5. Evaluation protocol](#5-evaluation-protocol)
- [6. Results summary](#6-results-summary)
- [7. The web demo model](#7-the-web-demo-model)
- [8. Limitations](#8-limitations)
- [9. How to reproduce](#9-how-to-reproduce)

---

## 1. What the model does

ProtoDhoni listens to a short clip of spoken Bangla (1.5 s window, 16 kHz mono) and returns one structured decision:

```json
{
  "decision": "ABUSIVE | SUSPECTED_UNSEEN | NON_ABUSIVE",
  "word": "matched slang word or null",
  "matched_root": "matched phonetic root or null",
  "confidence": 0.0,
  "margin_score": 0.0,
  "span_sec": [0.0, 0.0]
}
```

| Decision | Meaning |
|---|---|
| `ABUSIVE` | The clip matches a slang word the model was trained on. |
| `SUSPECTED_UNSEEN` | No trained word matches, but the clip activates one of 12 abusive phonetic roots (for example `-চোদ-`, `-খোর`, `হারাম-`). This is the open-set output. |
| `NON_ABUSIVE` | Clean speech, a phonetically similar harmless word, silence or noise. |

Longer audio is handled by sliding the 1.5 s window with a hop (0.1 s in the Python evaluation, 0.2 s in the browser) and merging adjacent hits into events with start and end times. Those times drive the 1 kHz auto-bleep.

The core model uses **no pretrained weights**. Every parameter is learned from the BAAD data. Large pretrained speech models (Whisper, MMS) are used only as comparison baselines.

## 2. Model structure

Size: **695,745 parameters** for the open-set (Track 2, 92 words) model and **699,585** for the closed 112-word (Track 1) model. The ONNX export is about 2.69 MB.

```mermaid
flowchart TD
    A["Raw waveform<br/>1.5 s, 16 kHz, 24,000 samples"] --> B["1. Parametric Gabor filterbank<br/>64 learnable filters, stride 160<br/>output: 64 x 150 log-power frames"]
    B --> C["Stem conv (64 to 192 channels)"]
    C --> D["Sub-word block<br/>multi-scale dilated conv"]
    D --> E["Average pool /2<br/>192 x 75 frames"]
    E --> F["Root branch<br/>1x1 projection per frame<br/>z_root_seq: 75 x 192, unit norm"]
    E --> G["Word branch<br/>3 more multi-scale blocks<br/>attentive mean+std pooling<br/>z_word: 192, unit norm"]
    G --> H["Word prototypes<br/>cosine to 92 or 112 words"]
    F --> I["Root prototypes<br/>cosine to 12 roots<br/>Top-K=8 mean over frames"]
    H --> J["Weibull EVT tri-state calibrator"]
    I --> J
    J --> K["JSON decision"]
```

### 2.1 Parametric Gabor filterbank (`src/protodhoni/frontend.py`)

A standard pipeline turns audio into a fixed Mel spectrogram. ProtoDhoni instead learns its own filters directly on the waveform.

- 64 filters, kernel size 401 samples, stride 160 (10 ms), padding 200, giving 150 frames for a 1.5 s clip.
- Each filter is a cosine carrier times a Gaussian envelope times a Hann window, then L2-normalised: `kernel = hann(t) * cos(2π f_c t) * exp(-t² / 2σ²)`.
- Only two physical numbers per filter are learned: centre frequency `f_c` in [50, 7600] Hz and envelope width `σ` in [1.5, 12] ms. They are kept inside those ranges with a sigmoid.
- Initialisation: `f_c` is Mel-spaced; `σ` goes from 9 ms (low frequencies) to 3 ms (high frequencies).
- Output is `log(filtered² + 1e-6)`, normalised per utterance (zero mean, unit variance over time).
- Computed in `float32` for numerical stability on Apple MPS.

Because the parameters are physical, the learned `f_c` and `σ` can be plotted and inspected (see `work/paper_assets/figures/fig1_gabor_filters.png`, generated locally).

A fixed Log-Mel frontend (`LogMelFrontend`) exists only for the ablation that tests whether learning the filters helps.

### 2.2 Multi-scale pattern encoder (`src/protodhoni/encoder.py`)

- **Stem:** Conv1d 64 to 192 channels, kernel 5, BatchNorm, SiLU.
- **MultiScalePatternBlock:** three parallel depthwise convolutions (kernel 5, dilations 1, 2, 4) are concatenated, fused by a 1x1 convolution, then BatchNorm, SiLU, a Squeeze-and-Excitation gate, dropout, and a residual connection. The three dilations see short, medium and long time spans at once.
- **Sub-word block:** one block on the 150-frame sequence, followed by average pooling by 2, giving 75 frames of about 20 ms each.
- **Two branches from there:**
  - **Root branch:** a 1x1 convolution plus BatchNorm projects every one of the 75 frames to a 192-d vector, L2-normalised. This is `z_root_seq`.
  - **Word branch:** three more multi-scale blocks, then attentive pooling (a learned softmax weight over time, producing a weighted mean and standard deviation, 384 values), a linear layer to 192-d, BatchNorm, L2-normalised. This is `z_word`. The attention weights are reused to estimate where in the clip the word is (`span_sec`).

The branches are separate on purpose. In an earlier single-vector version the word-identity loss pushed related words apart while the root loss pulled them together, and the two fought. Splitting them fixed that.

### 2.3 Dual hyperspherical prototype head (`src/protodhoni/prototypes.py`)

Two sets of unit-length prototype vectors are learned, one set per hypersphere.

- **Word prototypes** (one per trained slang word), initialised orthogonal. Score = cosine between `z_word` and each prototype.
- **Root prototypes** (12, one per phonetic root family). Each of the 75 frames is scored against each root, then the mean of the **Top-K = 8** best frames is taken per root. This is multi-instance pooling: a root only has to appear in a few frames of a longer word, so unseen compound words that contain a known root can still fire.

The 12 roots (`data_audit/root_taxonomy.py`) are: চোদ, খোর, হারাম, মাগি, বাল, মারা, শালা, কুত্ত, পুত, মাল, পুটকি, হেডা. The mapping from words to roots was written by hand for this project; it is not part of BAAD.

### 2.4 Losses

```
L = L_ArcFace(z_word)  +  0.6 * L_root  +  1.5 * L_repel
```

| Term | What it does |
|---|---|
| `L_ArcFace` | Additive angular margin cross-entropy on abusive clips only. Margin `m = 0.25`, scale `s = 24`. Pulls each word into a tight cone around its prototype. |
| `L_root` | Multi-label binary cross-entropy over the 12 roots, on every clip (negatives have all-zero targets). Positive weight 12 because roots are rare. Logit = `12 * (root_cos - 0.30)`. |
| `L_repel` | Close-word repulsion. On non-abusive clips (close words, silence, open speech), penalises any word cosine above 0.20, any root cosine above 0.18 (weight 0.75), and any single-frame root cosine above 0.28. This is what keeps phonetically similar harmless words from being flagged. |

### 2.5 Weibull EVT tri-state calibrator (`EVTTriStateCalibrator`)

The network gives cosines. The calibrator turns them into the three decisions. Thresholds are **fitted on the validation fold, never on the test fold**.

1. For validation abusive clips, take the angular distance `1 - cos` to the correct word prototype. Fit a Weibull distribution to the upper tail of those distances (globally and per class where there are at least 5 clips). Its survival function gives `p_EVT`, the probability that a clip at that distance still belongs to the class.
2. Set `tau_word` as the quantile of validation negatives' best word cosine such that about 6% of them would be accepted (`target_close_far = 0.06`), clipped between 0.35 and the median abusive score. Set `tau_root` the same way on root cosines.
3. Decision at inference:
   - `ABUSIVE` if best word cosine ≥ `tau_word` **and** `p_EVT` ≥ 0.05.
   - Else `SUSPECTED_UNSEEN` if best root cosine ≥ `tau_root`, or the word cosine is inside a slightly looser "open cone" (0.88 × `tau_word`) and a root cosine is ≥ 0.25.
   - Else `NON_ABUSIVE`.

## 3. Training data

### 3.1 Source: BAAD

The Bangla Abusive Audio Dataset (Hossain et al., *Data in Brief*, 2023, CC BY 4.0) contains short recordings of single abusive Bangla words and of harmless words that sound similar. The raw audio is **not redistributed** in this repository; download it from Mendeley Data (DOI `10.17632/w24g8xn23c.3`).

### 3.2 BAAD-Clean: what we fixed

BAAD was published as a data descriptor without splits or baselines. Auditing it turned up six problems, which `data_audit/prepare_baad_clean.py` resolves deterministically:

| # | Problem found | Fix |
|---|---|---|
| 1 | 15 clips present in `BAAD.zip` but missing from the extracted folder | Read directly from the zip (5,277 vs 5,262 clips) |
| 2 | Duplicate word folders (`বাল পাকনা`, `মাদারি` each twice) | Merged: 114 raw folders to 112 classes |
| 3 | A full mirror subtree of close words (`Abusive Close Word/`) | Ignored |
| 4 | `বলদ` appears in both the abusive and the harmless sets | Dropped from the harmless set (23 clips) |
| 5 | Speaker IDs `1..23` collide between the two sets | Prefixed `a1..a60` (abusive) and `c1..c23` (close) |
| 6 | Mixed sample rates (16, 22.05, 44.1, 48 kHz) | Resampled to 16 kHz mono |

Labels are Unicode-NFC normalised. Known typos in labels (for example `হাারামজাদা`) are kept as they are in the source so the class names stay traceable.

Resulting dataset: **6,078 clips**.

| Set | Clips | Classes | Speakers |
|---|---:|---:|---:|
| Abusive words | 5,277 | 112 | 60 |
| Harmless close words | 801 | 40 | 23 |

### 3.3 Splits

Five folds, **speaker-disjoint** (no speaker appears in two folds), stratified by gender and by Dhaka versus non-Dhaka region, seed 42 (`data_audit/splits_5fold.json`). Fold `f` is the test fold, fold `(f+1) mod 5` is validation, and the remaining three train. Because a speaker never crosses folds, the scores measure generalisation to new voices, not memorisation of voices.

### 3.4 Two evaluation tracks

| | Track 1 (closed) | Track 2 (open-set) |
|---|---|---|
| Trained on | all 112 slang classes + 40 close words | 92 slang classes + 40 close words |
| Held out | nothing (new speakers only) | 20 slang words, never seen in training or validation |
| Held-out words | n/a | 15 `unseen_related` (contain one of the 12 roots) and 5 `unseen_unrelated` |
| Question answered | How well does it recognise known words from new speakers? | Does it flag new slang that shares a root, and leave unrelated new words alone? |
| Word head size | 112 | 92 |

The 5 `unseen_unrelated` words are: বেক্কল, ভোদাই, লুইচ্চা, ছ্যাসরা, খাইস্টা.

### 3.5 Extra training data for the hardened model

The Track 2 model never saw continuous speech, so on long Bangla sentences it raised many `SUSPECTED_UNSEEN` alerts. The hardened variant adds open Bangla speech from `google/fleurs` (`bn_in`, test split), split by file with no overlap:

| FLEURS files | Role |
|---|---|
| 80 (`fleurs_0000..0079`) | Training negatives, 6 random 1.5 s crops per file per epoch |
| 20 (`fleurs_0080..0099`) | Validation and EVT calibration, 3 fixed crops each (60 clips) |
| 50 (`fleurs_0100..0149`) | Final test only, 11.04 minutes, never used for training or tuning |

## 4. Training process

Script: `scripts/train_protodhoni.py`. Hardware: one Apple Mac mini M4 (16 GB), PyTorch on `mps`. A 40-epoch run takes roughly 140 to 175 seconds.

| Setting | Value |
|---|---|
| Optimiser | AdamW, learning rate 2e-3, weight decay 1e-4 |
| Schedule | Cosine annealing over the epochs |
| Epochs / batch size | 40 / 64 |
| Gradient clipping | Norm 5.0 |
| Seed | 42 |
| Silence examples | `max(64, 15%)` of the number of close-word clips, random low-level noise labelled non-abusive |

**Waveform augmentation** (`src/protodhoni/audio.py`), applied to training clips only:

| Augmentation | Setting |
|---|---|
| Speed perturbation | 0.93x to 1.07x, probability 0.6 |
| Random placement in the 1.5 s window | always |
| Gain | 0.6x to 1.4x |
| Additive noise | SNR 12 to 32 dB, probability 0.7 (hardened model: 3 to 30 dB) |
| Time mask | 320 to 1,920 samples zeroed, probability 0.4 |

**Model selection.** After each epoch the validation fold is scored with `0.7 * word_accuracy + 0.3 * negative_separation`, where negative separation is the fraction of validation negatives whose best word cosine is below 0.40. The best epoch's weights are kept.

**Calibration.** With the best weights, the EVT calibrator is fitted on the validation fold (Section 2.5), then the test fold is scored once.

**Per-run outputs.** Each run writes `train.log`, `metrics.json` and `checkpoint.pt` to its output directory. Run summaries are collected in `work/logs/EXPERIMENT_LOG.md`.

## 5. Evaluation protocol

Reported metrics, all on held-out speakers:

- **Seen-word accuracy / macro-F1:** closed-set word identification on trained words.
- **Tri-state seen recall:** fraction of trained-word clips whose decision is not `NON_ABUSIVE`.
- **Close-word rejection:** fraction of harmless similar-sounding clips correctly called `NON_ABUSIVE`.
- **Binary AUROC:** abusive versus harmless, using the best of the word and root cosines.
- **Unseen-related flagged recall:** fraction of held-out words that share a root and are flagged (`ABUSIVE` or `SUSPECTED_UNSEEN`). Compared with the same measure on `unseen_unrelated` words, which should stay low.
- **Streaming / false alarms:** false alarms per minute (FAPM) or hour (FAPH) on continuous speech, using the sliding window.
- **Paired significance:** exact two-sided McNemar tests on per-clip correctness (`scripts/eval_significance.py`).
- **Noise stress:** accuracy after adding noise at 20, 10, 5 and 0 dB SNR.
- **Fairness:** accuracy by gender and by district over all five folds' out-of-fold predictions.

Baselines trained under the same splits and augmentation: MFCC+XGBoost, DS-CNN, MatchboxNet, BC-ResNet-4, ResNet-18, and Whisper-small and Meta MMS-300M with a small trained Transformer adapter on frozen features.

## 6. Results summary

### 6.1 Five-fold, speaker-disjoint (mean ± std)

| Metric | Track 1 (112 classes) | Track 2 (open-set) |
|---|---:|---:|
| Word accuracy | 93.61% ± 1.63% | 94.02% ± 1.81% (seen words) |
| Macro-F1 | 0.9355 ± 0.0166 | 0.9405 ± 0.0196 |
| Close-word rejection | 86.33% ± 4.01% | 85.25% ± 3.89% |
| Binary AUROC | 0.9434 ± 0.0222 | 0.8940 ± 0.0188 |
| Unseen, root-sharing, flagged | n/a | 44.40% ± 10.69% |
| Unseen, unrelated, flagged | n/a | 17.88% ± 7.78% |

### 6.2 Fold 0 against baselines (Track 2)

| Model | Params | Seen accuracy | Close-word rejection | Unseen root-sharing flagged |
|---|---:|---:|---:|---:|
| DS-CNN | 105,693 | 76.82% | 95.06% | 18.90% |
| BC-ResNet-4 | 164,029 | 74.15% | 90.74% | 29.92% |
| MatchboxNet | 221,277 | 85.07% | 92.59% | 36.22% |
| ResNet-18 | 2,818,365 | 87.86% | 96.30% | 37.80% |
| **ProtoDhoni** | **695,745** | **91.87%** | 88.27% | **40.94%** |
| Whisper-small + adapter | 89,469,662 | 99.39% | 92.59% | 83.46% |
| MMS-300M + adapter | 316,819,806 | 98.54% | 95.68% | 74.80% |

ProtoDhoni beats the compact baselines on seen accuracy (McNemar p = 6.1e-4 against ResNet-18, p < 1e-7 against the others). It does **not** beat ResNet-18 on close-word rejection, and the pretrained-model adapters are clearly more accurate, at 128x to 455x the parameters.

### 6.3 What each component contributes (Fold 0 ablations)

| Variant | Seen accuracy | Close-word rejection | Unseen root-sharing flagged |
|---|---:|---:|---:|
| Full model | 91.87% | 88.27% | 40.94% |
| Fixed Log-Mel instead of Gabor | 93.81% | 89.51% | 23.62% |
| Without close-word repulsion | 82.04% | 32.72% | 54.33% |
| Without root prototypes | 94.30% | 97.53% | 7.87% |

Reading this honestly: the Log-Mel frontend is slightly better at closed-set accuracy, and the Gabor frontend is what gives the better transfer to unseen root-sharing words. Repulsion is essential for rejecting harmless look-alikes. The root prototypes are what make the open-set output work at all. The variant without them rejects more close words (97.53%), which is consistent with it simply flagging far fewer clips (7.87% of unseen root-sharing words, and tri-state seen recall dropping from 83.74% to 70.27%).

### 6.4 Hardened model (Fold 0)

| Measure | Baseline | Hardened |
|---|---:|---:|
| Seen accuracy | 91.87% | 93.57% |
| Close-word rejection | 88.27% | 82.10% (difference not significant, p = 0.064) |
| Unseen root-sharing flagged | 40.94% | 43.31% |
| Accuracy at 5 dB SNR | 77.79% | 84.34% |
| Accuracy at 0 dB SNR | 51.21% | 69.66% |
| Held-out FLEURS (50 clips, 11.04 min): `ABUSIVE` events | 2 | 0 |
| Held-out FLEURS: `SUSPECTED_UNSEEN` events | 154 (13.94 per min) | 17 (1.54 per min) |

The hardened model trades about 6 points of close-word rejection for far fewer false alerts on continuous speech and much better noise robustness.

## 7. The web demo model

The browser demo in `web/` runs the **hardened Track 2 Fold 0 model**: 92 trained words, 12 roots, exported to ONNX (opset 17, max difference from PyTorch about 7e-6) plus a JSON file with the word list and calibrator parameters. The decision rule is re-implemented in TypeScript (`web/src/lib/protodhoni.ts`) to mirror the Python calibrator. Audio is processed in the user's browser; nothing is uploaded unless the user explicitly opts in to donate a clip.

Feedback and donated clips collected by the site are stored for future analysis. **They are not used to retrain the released model**, and no result in this document depends on them.

## 8. Limitations

- **Isolated words.** BAAD contains single words separated by pauses, not natural conversation. The hardened model reduces false alarms on read continuous speech (FLEURS) but has not been tested on spontaneous, multi-speaker or code-switched speech.
- **Open-set recall is modest.** About 44% of unseen root-sharing words are flagged, with high variance across folds (±10.7 points). The 12-root taxonomy is hand-written and covers only roots present in BAAD.
- **Close-word false alarms.** Roughly 15% to 18% of harmless look-alike clips are still flagged. The hardened model is a little worse here than the baseline.
- **Not state of the art on accuracy.** Large pretrained models score higher. ProtoDhoni's argument is size, speed (about 0.5 ms per clip on an M4 CPU), and interpretable filters, not top accuracy.
- **Single-fold ablations and hardening.** The ablation, baseline and hardening comparisons use Fold 0 only. The five-fold numbers are for the main model.
- **Regional gaps.** Out-of-fold accuracy is 96.00% for Dhaka speakers and 92.45% for others, with lower scores for some districts (for example Tangail 82.19%). The gender gap is small (94.50% male, 93.06% female).
- **Noise.** Noise robustness was tested with synthetic noise only. Real street or crowd noise is untested.
- **Intended use.** Content moderation, parental-control bleeping and research. It should not be used to profile or surveil individual speakers, and a flagged clip is a prediction, not a verdict.

## 9. How to reproduce

Python 3.11 environment (`uv` was used):

```bash
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -e ".[dev,baselines,ssl]"

# Prepare BAAD-Clean from the downloaded dataset
python data_audit/prepare_baad_clean.py

# Tests
pytest -v tests/test_protodhoni.py

# Train one fold (add --track 1 or --track 2)
python scripts/train_protodhoni.py --track 2 --fold 0 --epochs 40 --out-dir work/cv_t2/fold_0

# Ablations
python scripts/train_protodhoni.py --track 2 --fold 0 --frontend logmel --out-dir work/ablations_t2_f0/logmel
python scripts/train_protodhoni.py --track 2 --fold 0 --no-repulsion --out-dir work/ablations_t2_f0/no_repulsion
python scripts/train_protodhoni.py --track 2 --fold 0 --no-roots --out-dir work/ablations_t2_f0/no_roots

# Hardened model (needs FLEURS bn_in WAVs in work/external_fleurs_bn/)
python scripts/train_protodhoni.py --track 2 --fold 0 --epochs 40 \
  --min-snr-db 3.0 --max-snr-db 30.0 \
  --extra-negatives-dir work/external_fleurs_bn \
  --out-dir work/ablations_t2_f0/hardened_fleurs_snr

# Baselines, evaluation, significance, paper assets
python scripts/train_baselines.py --model resnet18 --track 2 --fold 0
python scripts/eval_mitigation.py
python scripts/eval_significance.py
python paper/generate_figures.py && python paper/generate_tables.py

# Export the web model
python scripts/export_web_bundle.py
```

Hugging Face model download for the SSL baselines needs network access. The paper source (`paper/manuscript.tex`) has not been compiled locally because no LaTeX compiler is installed; upload it with `paper/references.bib` and the generated `work/paper_assets/` figures and tables to Overleaf to build the PDF.
