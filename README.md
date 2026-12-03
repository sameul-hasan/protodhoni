# ProtoDhoni (প্রোটোধ্বনি)

Open-set detection of offensive spoken Bangla with a small model trained from scratch. It runs in a web browser, on a laptop CPU, and was trained on one Apple Mac mini M4.

> **Content warning.** This repository documents and detects explicit Bangla profanity. It is for content moderation, parental-control bleeping and research. It is not for profiling or surveilling people.

ProtoDhoni takes a 1.5 s clip of 16 kHz speech and returns one of three decisions:

| Decision | Meaning |
|---|---|
| `ABUSIVE` | Matches a slang word the model was trained on |
| `SUSPECTED_UNSEEN` | Not a trained word, but it activates a known abusive phonetic root (an open-set guess) |
| `NON_ABUSIVE` | Clean speech, a harmless look-alike word, silence or noise |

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

## Highlights

- **From scratch, 0.7 M parameters.** 695,745 parameters, 2.69 MB as ONNX, about 0.5 ms per clip on an M4 CPU. No pretrained speech weights in the model.
- **Learnable Gabor filterbank** on the raw waveform. Each filter has a physical centre frequency and width you can plot.
- **Two hyperspheres:** word prototypes (ArcFace) and 12 phonetic-root prototypes scanned frame by frame, so new words sharing a root can still be caught.
- **Close-word repulsion loss** keeps harmless words that sound similar from being flagged.
- **Weibull extreme-value calibration** turns scores into the three decisions, with thresholds fitted on a validation fold.
- **Honest evaluation:** speaker-disjoint 5-fold cross-validation, held-out unseen words, baselines, ablations and paired significance tests.
- **Browser demo** (`web/`): the model runs locally in WebAssembly. A leaderboard and opt-in feedback collection are included.

## Results

Five-fold, speaker-disjoint cross-validation on BAAD-Clean (mean ± std):

| Metric | Track 1: 112 known classes | Track 2: open-set |
|---|---:|---:|
| Word accuracy | 93.61% ± 1.63% | 94.02% ± 1.81% |
| Macro-F1 | 0.9355 ± 0.0166 | 0.9405 ± 0.0196 |
| Harmless look-alike rejection | 86.33% ± 4.01% | 85.25% ± 3.89% |
| Binary AUROC | 0.9434 ± 0.0222 | 0.8940 ± 0.0188 |
| Unseen words sharing a root, flagged | n/a | 44.40% ± 10.69% |
| Unseen unrelated words, flagged | n/a | 17.88% ± 7.78% |

Fold 0 comparison (Track 2):

| Model | Parameters | Seen accuracy |
|---|---:|---:|
| DS-CNN | 105,693 | 76.82% |
| MatchboxNet | 221,277 | 85.07% |
| ResNet-18 | 2,818,365 | 87.86% |
| **ProtoDhoni** | **695,745** | **91.87%** |
| Whisper-small + adapter | 89,469,662 | 99.39% |

ProtoDhoni beats the compact baselines (McNemar p = 6.1e-4 against ResNet-18) but is clearly behind pretrained models on accuracy. Its case is size, speed and interpretability.

**Known weak spots:** about 44% of unseen root-sharing words are flagged, with large variance between folds. Roughly 15% to 18% of harmless look-alikes are still flagged. BAAD contains isolated words, not conversation. Ablations and the noise-hardened model were evaluated on Fold 0 only. See [limitations](docs/MODEL_AND_TRAINING.md#8-limitations).

## Documentation

| Document | Contents |
|---|---|
| [docs/MODEL_AND_TRAINING.md](docs/MODEL_AND_TRAINING.md) | Model structure, training data, training process, evaluation, full results and limitations |
| [MODEL_CARD.md](MODEL_CARD.md) | Model card and responsible-use notes |
| [docs/RESEARCH_DESIGN.md](docs/RESEARCH_DESIGN.md) | Research design |
| [docs/LITERATURE_REVIEW.md](docs/LITERATURE_REVIEW.md) | Literature review |
| [paper/manuscript.tex](paper/manuscript.tex) | Paper draft (LaTeX, with `paper/references.bib`) |
| [web/README.md](web/README.md) | Web app setup and deployment |

## Repository layout

```text
protodhoni/
├── src/protodhoni/     model: frontend, encoder, prototypes, streaming, ONNX export, baselines
├── data_audit/         BAAD-Clean preparation, root taxonomy, 5-fold splits
├── scripts/            training, evaluation, ablations, significance tests, inference, web export
├── tests/              unit tests
├── paper/              manuscript and figure/table generators
├── docs/               design and training documentation
└── web/                Next.js + Tailwind browser demo (ONNX in WebAssembly)
```

## Quick start

Requires Python 3.11. Training used Apple MPS; CPU also works but is slower.

```bash
git clone https://github.com/sameul-hasan/protodhoni.git
cd protodhoni
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -e ".[dev,baselines,ssl]"
pytest -v tests/test_protodhoni.py
```

### Data

The raw audio is **not** included. Download BAAD from Mendeley Data (DOI [10.17632/w24g8xn23c.3](https://doi.org/10.17632/w24g8xn23c.3)), place it in the project root, then build the cleaned dataset:

```bash
python data_audit/prepare_baad_clean.py
```

This fixes six problems in the original release (missing clips, duplicate folders, a mirror subtree, a label overlap, colliding speaker IDs, mixed sample rates) and writes speaker-disjoint folds. Details are in [the training document](docs/MODEL_AND_TRAINING.md#32-baad-clean-what-we-fixed).

### Train

```bash
# One fold. --track 1: all 112 words. --track 2: 20 words held out.
python scripts/train_protodhoni.py --track 2 --fold 0 --epochs 40 --out-dir work/cv_t2/fold_0

# Noise- and continuous-speech-hardened model (needs FLEURS bn_in WAVs in work/external_fleurs_bn/)
python scripts/train_protodhoni.py --track 2 --fold 0 --epochs 40 \
  --min-snr-db 3.0 --max-snr-db 30.0 \
  --extra-negatives-dir work/external_fleurs_bn \
  --out-dir work/ablations_t2_f0/hardened_fleurs_snr
```

Other scripts: `train_baselines.py`, `train_ssl_baselines.py`, `eval_mitigation.py`, `eval_significance.py`, `analyze_journal.py`.

### Run inference

```bash
python scripts/infer.py --checkpoint work/cv_t2/fold_0/checkpoint.pt --audio sample.wav
python scripts/infer.py --checkpoint work/cv_t2/fold_0/checkpoint.pt --audio long.wav --stream --bleep censored.wav
```

Trained checkpoints are not committed (`*.pt` is git-ignored); train one with the commands above. The browser demo ships its own exported ONNX model in `web/public/models/`.

## Web demo

`web/` is a Next.js app that runs the hardened Track 2 Fold 0 model (92 words) in the browser. You can record or upload audio, see the decision, and download an auto-bleeped copy. Anyone can send anonymous feedback; signed-in users earn points on a leaderboard. Audio clips are only stored if the user ticks an opt-in box.

```bash
cd web
npm install
npm run dev        # http://localhost:3000
```

Without Supabase environment variables, accounts and feedback are stored under `web/.local_data/`. To deploy on Vercel with Supabase (database, auth and private audio storage), follow [web/README.md](web/README.md). Set the Vercel **Root Directory** to `web`.

Feedback collected by the site is not used to retrain the released model.

## Reproducibility notes

- Folds, seeds (42) and the root taxonomy are fixed in `data_audit/`.
- Each training run writes `train.log`, `metrics.json` and `checkpoint.pt` to its output directory. Run summaries were collected in a local `work/logs/EXPERIMENT_LOG.md` (not committed).
- The paper has not been compiled locally. Upload `paper/manuscript.tex`, `paper/references.bib` and the generated figures and tables to Overleaf to build the PDF.

## License and attribution

- **Code and model weights:** [Apache-2.0](LICENSE).
- **BAAD dataset (CC BY 4.0):** obtain it from Mendeley Data and cite:

  > Md. Fahad Hossain, Md. Al Abid Supto, Zannat Chowdhury, Hana Sultan Chowdhury, and Sheikh Abujar. "BAAD: A multipurpose dataset for automatic Bangla offensive speech recognition." *Data in Brief*, 48 (2023): 109067. https://doi.org/10.1016/j.dib.2023.109067

- **FLEURS** (`google/fleurs`) is used for open-speech negatives and false-alarm tests; see its own license.
