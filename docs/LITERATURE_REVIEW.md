# Comprehensive Literature Review — `ProtoDhoni`

**Target Publication Tier:** Q2 Peer-Reviewed Speech / Signal Processing / AI Journal  
**Related Bibliography:** [`paper/references.bib`](../paper/references.bib) (35 verified entries, `[1]`–`[35]`)  
**Companion Design Specification:** [`docs/RESEARCH_DESIGN.md`](RESEARCH_DESIGN.md)

---

## 1. Review Scope & Research Taxonomy

Open-set offensive speech detection in a low-resource, morphologically rich language like **Bangla** sits at the intersection of **six distinct research streams**:

1. **Low-Resource & Bangla Spoken Toxicity Corpora** `[1]`–`[8]`
2. **Learnable Parametric Audio Frontends** `[9]`–`[13]`
3. **Compact & Real-Time Keyword Spotting (KWS)** `[14]`–`[19]`
4. **Hyperspherical Metric Learning & Hard-Negative Discrimination** `[20]`–`[24]`
5. **Open-Set Recognition (OSR), Out-of-Distribution (OOD) Detection & Extreme Value Theory (EVT)** `[25]`–`[29]`
6. **Multilingual Self-Supervised Speech Encoders, Parameter-Efficient Fine-Tuning & Fairness** `[30]`–`[35]`

The sections below critically synthesize each stream, trace methodological evolution, expose empirical limitations in existing Bangla speech benchmarks, and derive the exact design hypotheses (**G1–G6**) of **`ProtoDhoni`**.

---

## 2. Bangla Speech Corpora & Spoken Offensive Speech Detection

Although Bangla ranks as the fifth most spoken native language globally (~228M native speakers) `[1]`, offensive language research in Bangla has overwhelmingly targeted **text** comments rather than **raw speech**. Audio toxicity introduces acoustic ambiguity, dialectal pronunciation shifts, background noise, and phonetic minimal pairs that text classifiers never encounter.

- **BAAD (Hossain et al., *Data in Brief*, 2023) `[1]`:** Introduces the *Bangla Abusive Audio Dataset* (CC BY 4.0) with spoken abusive words from 60 native speakers (65% male, 35% female) across 20+ districts of Bangladesh, alongside phonetically close non-abusive words from 23 native speakers. Crucially, `[1]` is strictly a **data descriptor article**: it does **not** propose or benchmark any ML/DL model, provides **no canonical speaker-disjoint cross-validation splits**, and leaves six structural dataset anomalies undocumented (15 clips missing from the extracted folder relative to `BAAD.zip`, duplicate abusive folders `বাল পাকনা` and `মাদারি`, a full mirror subtree `Abusive Close Word/`, cross-set label overlap on `বলদ`, cross-set numeric speaker ID collisions `1..23`, and mixed sample rates 16–48 kHz).
- **ADIMA (Gupta et al., *ICASSP*, 2022) `[2]` & MADA (Sharon et al., *Interspeech*, 2022) `[3]`:** *Abuse Detection In Multilingual Audio* `[2]` curates ~65 hours of social-media chatroom audio across 10 Indic languages including Bangla; MADA `[3]` extends this to multilingual/multimodal settings incorporating transcripts and emotion cues. However, `[2]` and `[3]` frame utterance-level binary abuse detection using pretrained self-supervised backbones without phonetically matched minimal-pair close words, sub-word phonetic-root decomposition, or unseen-word open-set detection.
- **DeToxy (Ghosh et al., *Interspeech*, 2022) `[4]`:** Establishes an end-to-end spoken toxicity benchmark in English by aggregating CMU-MOSEI, Common Voice, and IEMOCAP, demonstrating that acoustic-direct toxicity detection bypasses ASR transcription bottlenecks—especially for slurs or dialectal terms absent from ASR lexicons.
- **Foundational Bangla Speech Corpora — SUBESCO (Sultana et al., *PLOS ONE*, 2021) `[5]` & BAND (Rashid et al., *ACM MM Asia*, 2021) `[6]`:** Provide Bangla emotional prosody and news audio benchmarks, respectively, validating convolutional and spectral feature learning for Bangladeshi accents while leaving profanity/open-set KWS unaddressed.
- **Public Negative Speech & Noise Corpora — FLEURS (Conneau et al., *IEEE SLT*, 2023) `[7]` & MUSAN (Snyder et al., 2015) `[8]`:** Provide open-license Bangla conversational utterances (for measuring out-of-domain False-Alarm-Per-Hour) and real-world music/speech/noise mixtures (for SNR robustness evaluation).

**Key Takeaway:** BAAD's `[1]` inclusion of phonetically close non-abusive words makes it uniquely suited for testing **hard-negative phonetic discrimination**, yet the absence of a cleaned canonical benchmark (`BAAD-Clean`) and baselines has prevented rigorous, comparable evaluation until now.

---

## 3. Learnable Parametric Audio Frontends vs. Fixed Spectrograms

Conventional speech pipelines convert waveforms into hand-crafted **Log-Mel spectrograms** or **MFCCs**, imposing rigid triangular bandpass spacing and discarding phase information.

- **Time-Domain Filterbanks (Zeghidour et al., *ICASSP*, 2018) `[9]`:** Demonstrated that initializing time-domain convolutional filterbanks as Mel approximations and fine-tuning them jointly with a phone-recognition CNN improves phonetic discrimination over fixed Mel features.
- **SincNet (Ravanelli & Bengio, *IEEE SLT*, 2018) `[10]`:** Replaced unconstrained first-layer raw-waveform CNN weights with **parameterized sinc bandpass filters** governed solely by learnable low and high cutoff frequencies $(f_{\text{low}}, f_{\text{high}})$. This strong physical inductive bias drastically reduces parameter count, prevents overfitting on small speech datasets, and produces directly interpretable formant/pitch filters.
- **LEAF (Zeghidour et al., *ICLR*, 2021) `[11]`:** Generalized learnable frontends into a complete differentiable spectrogram replacement combining **Gabor bandpass filters** parameterized by center frequency and bandwidth $(f_c, \sigma)$, learnable Gaussian temporal pooling, and per-channel energy normalization (PCEN).
- **Critical Reassessment — EfficientLEAF (Schlüter & Gutenbrunner, *EUSIPCO*, 2022) `[12]`:** Showed that LEAF's default parameterization introduces noticeable computational overhead on GPUs and that gains over well-tuned Log-Mel + **SpecAugment** (Park et al., *Interspeech*, 2019) `[13]` can be task-dependent unless kernel sizes, strides, and normalization are carefully streamlined.

**Key Takeaway (`ProtoDhoni` Design Link):** `[12]`'s critique motivates two concrete choices in `ProtoDhoni`: (1) keeping the Gabor filterbank lean and strictly `float32` (64 cosine-modulated Gaussian filters, kernel 401, stride 160, per-utterance CMVN without heavy PCEN recurrence) for fast Apple M4 MPS execution, and (2) including a **mandatory Gabor vs. Log-Mel ablation** to empirically prove whether learned $(f_c, \sigma)$ bands improve Bangla close-word separation.

---

## 4. Compact & Real-Time Keyword Spotting (KWS)

Content moderation on edge devices, browser extensions, and live audio streams demands compact architectures with low parameter counts and millisecond latency, benchmarked historically on **Google Speech Commands** (Warden, 2018) `[14]`:

- **DS-CNN (Zhang et al., 2018) `[15]`:** Established depthwise-separable convolutions as the workhorse for microcontroller-grade KWS, cutting FLOPs and parameters compared to standard 2D CNNs.
- **TC-ResNet (Choi et al., *Interspeech*, 2019) `[16]`:** Treated frequency channels as 1D input channels and applied fast 1D temporal residual convolutions, achieving large speedups on mobile hardware.
- **MatchboxNet (Majumdar & Ginsburg, *Interspeech*, 2020) `[17]`:** Introduced 1D time-channel separable convolutional residual blocks (`B×R×C`), delivering high accuracy on Speech Commands `[14]` at ~77K–140K parameters.
- **BC-ResNet (Kim et al., *Interspeech*, 2021) `[18]`:** Combined 2D spectral-temporal convolutions with 1D temporal broadcasted residual learning, pushing the accuracy-efficiency Pareto frontier for on-device KWS.
- **Keyword Transformer / KWT (Berg et al., *Interspeech*, 2021) `[19]`:** Adapted ViT-style self-attention to spectrogram patches, achieving strong closed-set KWS accuracy without pretraining, though at higher memory/compute cost than lightweight CNNs.

**Key Takeaway:** Existing compact KWS models (`[15]`–`[19]`) excel at **closed-set** command classification, but they lack sub-word phonetic pooling, close-word repulsion objectives, and open-set rejection mechanisms—making them directly suitable as **compact baselines** against `ProtoDhoni`.

---

## 5. Hyperspherical Metric Learning & Confusable Hard-Negative Discrimination

Standard cross-entropy Softmax classifiers optimize decision boundaries only up to relative logit differences, leaving intra-class embeddings unnormalized and vulnerable to confusable hard negatives:

- **CosFace (Wang et al., *CVPR*, 2018) `[20]` & ArcFace (Deng et al., *CVPR*, 2019) `[21]`:** Normalize both embeddings $z$ and class weights $W_y$ onto the unit hypersphere $\mathbb{S}^{d-1}$ and enforce cosine/angular margins ($\cos(\theta_y + m)$ in `[21]`), producing tight, well-separated angular clusters.
- **Sub-center ArcFace (Deng et al., *ECCV*, 2020) `[22]`:** Demonstrated that introducing structured sub-centers accommodates intra-class diversity (such as dialectal pronunciation variants or noisy samples) without collapsing class geometry.
- **Hyperspherical Prototype Networks (Mettes et al., *NeurIPS*, 2019) `[23]`:** Showed that bounding class representations to hyperspherical prototypes creates natural geometric separation between seen class cones and out-of-distribution inputs.
- **Supervised Contrastive Learning / SupCon (Khosla et al., *NeurIPS*, 2020) `[24]`:** Reinforced the principle of pulling intra-class representations together while explicitly repelling negative pairs in normalized embedding space.

**Key Takeaway:** In BAAD `[1]`, pairs like *slang vs. phonetically close clean word* act as natural **hard negatives**. `ProtoDhoni` leverages **Decoupled Dual Hyperspherical Prototypes** ($\mathbb{S}_w^{d-1}$ & $\mathbb{S}_r^{d-1}$): (1) ArcFace `[21]` word prototypes on full-word embeddings for known slang, (2) multi-label **sub-word Bangla phonetic-root prototypes** on earlier sub-word temporal embeddings (`-চোদ-`, `-খোর`, `হারাম-`, `মাগি-`, `বাল-`, etc.), and (3) an explicit **Close-Word Repulsion Loss** pushing non-abusive hard negatives away from all abusive prototypes.

---

## 6. Open-Set Recognition (OSR), Out-of-Distribution Detection & Extreme Value Theory (EVT)

Real-world audio moderation cannot assume a closed vocabulary: speakers constantly utter unseen slang variants, morphological compounds, or ordinary benign words.

- **Formal OSR & 1-vs-Set Machine (Scheirer et al., *IEEE TPAMI*, 2013) `[25]`:** Defined Open-Set Recognition as jointly minimizing empirical risk on known classes and *open space risk* on unknown regions, introducing EVT-bounded decision slabs.
- **OpenMax (Bendale & Boult, *CVPR*, 2016) `[26]`:** Proved that closed-set Softmax forces overconfident probabilities on unknown inputs; replaced Softmax normalization with **Weibull Extreme Value Theory (EVT)** tail-fitting over distances to per-class mean activation vectors.
- **Extreme Value Machine / EVM (Rudd et al., *IEEE TPAMI*, 2018) `[27]`:** Grounded per-class non-linear open-set boundaries in statistical EVT tail distributions over pairwise feature distances without expensive kernel matrices.
- **Mahalanobis OOD (Lee et al., *NeurIPS*, 2018) `[28]` & Energy-Based OOD (Liu et al., *NeurIPS*, 2020) `[29]`:** Showed that feature-space distance metrics and unnormalized log-sum-exp energy scores substantially outperform Softmax confidence on unknown rejection.

**Key Takeaway (`ProtoDhoni` Tri-State Formulation):** Standard OSR (`[25]`–`[29]`) yields only a *binary* split (known vs. unknown/reject). For offensive speech moderation, rejecting an unseen slang word that shares an abusive phonetic root (`SUSPECTED_UNSEEN`) is dangerous if treated identically to benign speech (`NON_ABUSIVE`). `ProtoDhoni` therefore combines **Weibull EVT tail inclusion** on known word prototypes with **sub-word root prototype activation** to produce a principled **Tri-State Decision Rule**:
1. **`ABUSIVE`**: passes both word cosine threshold $\tau_w$ and EVT inclusion probability $\tau_{\text{evt}}$.
2. **`SUSPECTED_UNSEEN`**: outside exact known word EVT cones, yet triggers a learned abusive phonetic root ($\ge \tau_{\text{root}}$) or open-set abusive cone above calibrated close-word thresholds.
3. **`NON_ABUSIVE`**: falls inside the clean/close-word/noise region.

---

## 7. Multilingual Self-Supervised Speech Encoders, PEFT & Algorithmic Fairness

Large pretrained speech models provide strong cross-lingual phonetic priors, though at high memory, latency, and opacity costs:

- **wav2vec 2.0 (Baevski et al., *NeurIPS*, 2020) `[30]` & XLS-R (Babu et al., *Interspeech*, 2022) `[31]`:** Masked contrastive self-supervised speech encoders scaled up to 128 languages; `[31]` established strong multilingual transfer on low-resource speech tasks.
- **Whisper (Radford et al., *ICML*, 2023) `[32]`:** Weakly supervised multilingual encoder-decoder trained on 680k hours of audio (including Bangla).
- **Meta MMS (Pratap et al., *JMLR*, 2024) `[33]`:** Scales wav2vec 2.0 `[30]` representations to 1,100+ languages including Bangla (`MMS-300M`).
- **LoRA (Hu et al., *ICLR*, 2022) `[34]`:** Enables memory-bounded parameter-efficient fine-tuning of large encoders (essential for running `Whisper-small` `[32]` and `MMS-300M` `[33]` baselines locally on an Apple M4 16 GB machine).
- **Algorithmic Fairness in Speech (Koenecke et al., *PNAS*, 2020) `[35]`:** Uncovered substantial demographic error-rate disparities across commercial ASR systems driven by acoustic-model underrepresentation, establishing the methodological imperative to audit **gender** and **regional dialect** disparities (BAAD's `[1]` 20+ Bangladeshi districts and male/female speakers).

---

## 8. Comprehensive Literature Synthesis Table

| # | Work | Venue / Year | Domain / Data | Core Mechanism | Key Limitation Addressed by `ProtoDhoni` |
|---|---|---|---|---|---|
| `[1]` | **Hossain et al.** (BAAD) | *Data in Brief*, 2023 | Bangla abusive + close words (60 + 23 spk) | Curated raw audio corpus & metadata | No ML baselines, no speaker-disjoint splits, 6 undocumented data anomalies |
| `[2]` | **Gupta et al.** (ADIMA) | *ICASSP*, 2022 | 10 Indic languages (~65h chatrooms) | Binary utterance abuse detection | No close-word minimal pairs, no sub-word unseen slang detection |
| `[3]` | **Sharon et al.** (MADA) | *Interspeech*, 2022 | Multilingual Indic social audio | Multimodal audio + text + emotion fusion | Relies on pretrained/ASR text features; closed binary setup |
| `[4]` | **Ghosh et al.** (DeToxy) | *Interspeech*, 2022 | English spoken toxicity | End-to-end spoken toxicity benchmark | English only; no phonetic-root OSR or compact edge design |
| `[5]` | **Sultana et al.** (SUBESCO) | *PLOS ONE*, 2021 | Bangla emotional speech | 7-emotion Bangla speech corpus | Emotional prosody only; not offensive KWS |
| `[6]` | **Rashid et al.** (BAND) | *ACM MM Asia*, 2021 | Bangla broadcast news audio | News category classification | Broadcast read news; no profanity or hard-negative pairs |
| `[7]` | **Conneau et al.** (FLEURS) | *IEEE SLT*, 2023 | 102-language speech (incl. Bangla) | Multilingual read speech benchmark | Used in `ProtoDhoni` Track 2 as clean open-Bangla FAPH negatives |
| `[8]` | **Snyder et al.** (MUSAN) | *arXiv*, 2015 | Music, speech, and noise | Real-world acoustic augmentation corpus | Reference real-noise corpus; ESC-50/synthetic noise used on M4 |
| `[9]` | **Zeghidour et al.** | *ICASSP*, 2018 | Raw waveform phone recognition | Mel-initialized time-domain filterbanks | Closed phoneme classification; no hyperspherical OSR |
| `[10]` | **Ravanelli & Bengio** (SincNet) | *IEEE SLT*, 2018 | Speaker recognition from raw audio | Parametric sinc bandpass filters $(f_{\text{low}}, f_{\text{high}})$ | Designed for closed speaker ID; lacks OSR/root prototypes |
| `[11]` | **Zeghidour et al.** (LEAF) | *ICLR*, 2021 | General audio classification | Gabor filterbank + Gaussian pooling + PCEN | Higher compute/PCEN overhead; no metric/OSR head |
| `[12]` | **Schlüter & Gutenbrunner** (EfficientLEAF) | *EUSIPCO*, 2022 | Audio classification efficiency | Faster Gabor frontend + Mel critique | Shows learnable frontends need direct Mel ablation to justify gains |
| `[13]` | **Park et al.** (SpecAugment) | *Interspeech*, 2019 | ASR augmentation | Time warping + freq/time masking | Augmentation baseline; waveform/time-masking needed for raw audio |
| `[14]` | **Warden** (Speech Commands) | *arXiv*, 2018 | 35-word English KWS benchmark | Standard small-footprint KWS benchmark | English commands only; no morphologically rich close-word OSR |
| `[15]` | **Zhang et al.** (DS-CNN) | *arXiv*, 2018 | Edge KWS | Depthwise-separable 2D CNN | Closed Softmax KWS; vulnerable to close-word false alarms |
| `[16]` | **Choi et al.** (TC-ResNet) | *Interspeech*, 2019 | Mobile KWS | 1D temporal residual convolutions | Closed Softmax KWS; no interpretable frontend or OSR |
| `[17]` | **Majumdar & Ginsburg** (MatchboxNet) | *Interspeech*, 2020 | Compact KWS | 1D time-channel separable residual blocks | Closed Softmax KWS; no unseen-word root mechanism |
| `[18]` | **Kim et al.** (BC-ResNet) | *Interspeech*, 2021 | SOTA tiny KWS | 2D + 1D broadcasted residual learning | Strongest compact baseline; lacks tri-state OSR & close-word repulsion |
| `[19]` | **Berg et al.** (KWT) | *Interspeech*, 2021 | Transformer KWS | Self-attention over spectrogram patches | Higher compute; closed Softmax classification |
| `[20]` | **Wang et al.** (CosFace) | *CVPR*, 2018 | Deep metric learning | Large margin cosine loss (LMCL) | Closed-set margin; no negative repulsion or EVT tail calibration |
| `[21]` | **Deng et al.** (ArcFace) | *CVPR*, 2019 | Deep face recognition | Additive angular margin $\cos(\theta + m)$ | Single-prototype per class; no sub-word root transfer |
| `[22]` | **Deng et al.** (Sub-center ArcFace) | *ECCV*, 2020 | Noisy web-scale metric learning | Multi-sub-center angular prototypes | Handles intra-class variance; not designed for cross-word phonetic roots |
| `[23]` | **Mettes et al.** (HPN) | *NeurIPS*, 2019 | Hyperspherical classification | Unit-hypersphere class prototypes | Generic classification; lacks acoustic root sharing & close-word repulsion |
| `[24]` | **Khosla et al.** (SupCon) | *NeurIPS*, 2020 | Supervised metric learning | Supervised contrastive pulling/repulsion | Requires explicit OSR calibration for tri-state inference |
| `[25]` | **Scheirer et al.** (1-vs-Set) | *IEEE TPAMI*, 2013 | Open-set recognition | Formal open space risk + EVT slabs | Linear SVM formulation; binary known/unknown only |
| `[26]` | **Bendale & Boult** (OpenMax) | *CVPR*, 2016 | Deep open-set recognition | Weibull EVT distance-tail calibration | Binary reject only; discards sub-word root suspicion signal |
| `[27]` | **Rudd et al.** (EVM) | *IEEE TPAMI*, 2018 | Incremental open-set learning | Per-class Weibull EVT radial boundaries | Euclidean feature space without end-to-end raw-audio frontend |
| `[28]` | **Lee et al.** (Mahalanobis OOD) | *NeurIPS*, 2018 | Post-hoc OOD detection | Class-conditional Gaussian Mahalanobis score | Binary ID vs. OOD; no tri-state semantic root attribution |
| `[29]` | **Liu et al.** (Energy OOD) | *NeurIPS*, 2020 | Post-hoc / regularized OOD | Unnormalized log-sum-exp energy score | Binary ID vs. OOD; no phonetic-root attribution |
| `[30]` | **Baevski et al.** (wav2vec 2.0) | *NeurIPS*, 2020 | Self-supervised speech | Masked contrastive raw-audio Transformer | Heavyweight backbone; opaque black-box features |
| `[31]` | **Babu et al.** (XLS-R) | *Interspeech*, 2022 | Cross-lingual SSL speech | 128-language wav2vec 2.0 pretraining | 300M+ params; high latency, no close-word margin |
| `[32]` | **Radford et al.** (Whisper) | *ICML*, 2023 | Multilingual ASR (680k h) | Weakly supervised encoder-decoder | High memory/latency; no close-word margin or tri-state OSR |
| `[33]` | **Pratap et al.** (MMS) | *JMLR*, 2024 | Multilingual speech (1,100+ langs) | Scaled wav2vec 2.0 representations | High memory/latency; no tri-state OSR |
| `[34]` | **Hu et al.** (LoRA) | *ICLR*, 2022 | Parameter-efficient fine-tuning | Low-rank weight updates | Used to make `Whisper-small`/`MMS-300M` baselines tractable on 16 GB M4 |
| `[35]` | **Koenecke et al.** | *PNAS*, 2020 | Speech recognition fairness | Empirical demographic WER disparity audit | Motivates BAAD's 20+ district dialect & gender fairness evaluation |

---

## 9. Research Gap Matrix (G1–G6) & Mapping to `ProtoDhoni` Hypotheses

| Gap ID | Identified Gap in Literature | How `ProtoDhoni` Addresses It | Planned Empirical Verification |
|---|---|---|---|
| **G1** | **Unverified & Leaky BAAD Usage:** `[1]` has no baselines, no speaker-disjoint 5-fold CV, and 6 undocumented file/label anomalies. | **`BAAD-Clean` Audit & Canonical Splits:** Deterministic ingestion from `BAAD.zip`, deduplication, removal of `বলদ` conflict, `a*`/`c*` speaker prefixing, and stratified speaker-disjoint 5-fold CV. | `data_audit/prepare_baad_clean.py` + `baad_audit_report.json` + zero-leakage assertions. |
| **G2** | **Opaque Fixed Frontends:** Standard KWS (`[15]`–`[19]`) & SSL (`[30]`–`[33]`) use fixed Mel spectrograms or opaque 300M+ transformers, masking which acoustic bands separate slang from close words. | **Parametric Gabor Filterbank:** Learnable $(f_c, \sigma)$ directly on 16 kHz waveforms in `float32` with physical bounds (`[10]`–`[12]`). | Gabor vs. Log-Mel ablation + learned $(f_c, \sigma)$ frequency/bandwidth plots. |
| **G3** | **Close-Word False Alarms:** Closed Softmax KWS models trigger high false alarms on phonetically similar clean words (`Abusive Close Words`). | **Close-Word Repulsion Loss + ArcFace (`[21]`):** Angular margin clustering on slang paired with explicit cosine repulsion on close words and clean speech. | Track 1 & 2 close-word rejection rate, FAPH on FLEURS `[7]`, and ablation without repulsion (`--no-repulsion`). |
| **G4** | **Binary OSR vs. Morphologically Unseen Slang:** Standard OSR (`[25]`–`[29]`) treats unseen slang identically to benign words (or fails silently). | **Decoupled Dual Prototypes + Weibull EVT Tri-State Rule:** Joint word ($\mathbb{S}_w^{d-1}$) + 12 Bangla phonetic-root ($\mathbb{S}_r^{d-1}$) prototypes emitting `ABUSIVE`, `SUSPECTED_UNSEEN`, or `NON_ABUSIVE`. | Track 2 evaluation on 15 unseen related + 5 unseen unrelated slang words (`--no-roots` and `--no-evt` ablations). |
| **G5** | **Missing Demographic & Acoustic Stress Audits:** Prior Bangla offensive speech work lacks district-level dialect, gender (`[35]`), and SNR degradation profiling. | **5-Module Journal Analysis Suite:** Stratified district (20+) & gender fairness breakdown + Clean–0 dB noise curves + `Raw Data/` streaming evaluation. | Automated fairness, SNR, and FAPH evaluation scripts + publication figures. |
| **G6** | **Edge Deployment vs. Foundation Model Trade-Off:** Pretrained encoders (`[32]`, `[33]`) are too heavy for real-time on-device filtering. | **Compact <1M-Param From-Scratch Architecture + ONNX:** Compact `ProtoDhoni` benchmarked for accuracy, size, FLOPs, and latency on Apple M4 against LoRA-adapted `[34]` `Whisper-small`/`MMS-300M`. | ONNX parity check + latency/parameter Pareto table + optional `+ SSL Distillation` ablation row. |

---

## 10. References

1. M. F. Hossain, M. A. A. Supto, Z. Chowdhury, H. S. Chowdhury, and S. Abujar, "BAAD: A multipurpose dataset for automatic Bangla offensive speech recognition," *Data in Brief*, vol. 48, p. 109067, 2023. DOI: `10.1016/j.dib.2023.109067`
2. V. Gupta, R. Sharon, R. Sawhney, and D. Mukherjee, "ADIMA: Abuse Detection In Multilingual Audio," in *Proc. IEEE Int. Conf. Acoustics, Speech and Signal Processing (ICASSP)*, 2022.
3. R. Sharon, H. He, D. Mukherjee, et al., "Multilingual and Multimodal Abuse Detection," in *Proc. Interspeech*, 2022.
4. S. Ghosh, S. Lepcha, S. Sakshi, et al., "DeToxy: A Large-Scale Multimodal Dataset for Toxicity Classification in Spoken Utterances," in *Proc. Interspeech*, 2022.
5. S. Sultana, M. S. Rahman, M. R. Selim, and M. Z. Iqbal, "SUST Bangla Emotional Speech Corpus (SUBESCO): An audio-only emotional speech corpus for Bangla," *PLOS ONE*, vol. 16, no. 4, p. e0250173, 2021. DOI: `10.1371/journal.pone.0250173`
6. M. Rashid, M. Mahbub, and M. Adnan, "BAND: A benchmark dataset for Bangla news audio classification," in *Proc. ACM Multimedia Asia*, pp. 1–6, 2021. DOI: `10.1145/3469877.3490575`
7. A. Conneau, M. Ma, S. Khanuja, et al., "FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech," in *Proc. IEEE Spoken Language Technology Workshop (SLT)*, 2023.
8. D. Snyder, G. Chen, and D. Povey, "MUSAN: A Music, Speech, and Noise Corpus," *arXiv preprint arXiv:1510.08484*, 2015.
9. N. Zeghidour, N. Usunier, I. Kokkinos, T. Schatz, G. Synnaeve, and E. Dupoux, "Learning Filterbanks from Raw Speech for Phone Recognition," in *Proc. IEEE ICASSP*, 2018.
10. M. Ravanelli and Y. Bengio, "Speaker Recognition from Raw Waveform with SincNet," in *Proc. IEEE Spoken Language Technology Workshop (SLT)*, 2018.
11. N. Zeghidour, O. Teboul, F. de Chaumont Quitry, and M. Tagliasacchi, "LEAF: A Learnable Frontend for Audio Classification," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2021.
12. J. Schlüter and G. Gutenbrunner, "EfficientLEAF: A Faster LEarnable Audio Frontend of Questionable Use," in *Proc. European Signal Processing Conference (EUSIPCO)*, 2022.
13. D. S. Park, W. Chan, Y. Zhang, et al., "SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition," in *Proc. Interspeech*, 2019.
14. P. Warden, "Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition," *arXiv preprint arXiv:1804.03209*, 2018.
15. Y. Zhang, N. Suda, L. Lai, and V. Chandra, "Hello Edge: Keyword Spotting on Microcontrollers," *arXiv preprint arXiv:1711.07128*, 2018.
16. S. Choi, S. Seo, B. Shin, et al., "Temporal Convolution for Real-Time Keyword Spotting on Mobile Devices," in *Proc. Interspeech*, 2019.
17. S. Majumdar and B. Ginsburg, "MatchboxNet: 1D Time-Channel Separable Convolutional Neural Network Architecture for Speech Commands Recognition," in *Proc. Interspeech*, 2020.
18. B. Kim, S. Chang, J. Lee, and D. Sung, "Broadcasted Residual Learning for Efficient Keyword Spotting," in *Proc. Interspeech*, 2021.
19. A. Berg, M. O'Connor, and M. T. Cruz, "Keyword Transformer: A Self-Attention Model for Keyword Spotting," in *Proc. Interspeech*, 2021.
20. H. Wang, Y. Wang, Z. Zhou, et al., "CosFace: Large Margin Cosine Loss for Deep Face Recognition," in *Proc. IEEE/CVF CVPR*, 2018.
21. J. Deng, J. Guo, N. Xue, and S. Zafeiriou, "ArcFace: Additive Angular Margin Loss for Deep Face Recognition," in *Proc. IEEE/CVF CVPR*, 2019.
22. J. Deng, J. Guo, T. Liu, M. Gong, and S. Zafeiriou, "Sub-center ArcFace: Boosting Face Recognition by Large-Scale Noisy Web Faces," in *Proc. ECCV*, 2020.
23. P. Mettes, E. van der Pol, and C. Snoek, "Hyperspherical Prototype Networks," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2019.
24. P. Khosla, P. Teterwak, C. Wang, et al., "Supervised Contrastive Learning," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2020.
25. W. J. Scheirer, A. de Rezende Rocha, A. Sapkota, and T. E. Boult, "Toward Open Set Recognition," *IEEE Trans. Pattern Analysis and Machine Intelligence (TPAMI)*, vol. 35, no. 7, pp. 1757–1772, 2013.
26. A. Bendale and T. E. Boult, "Towards Open Set Deep Networks," in *Proc. IEEE CVPR*, 2016.
27. E. M. Rudd, L. P. Jain, W. J. Scheirer, and T. E. Boult, "The Extreme Value Machine," *IEEE Trans. Pattern Analysis and Machine Intelligence (TPAMI)*, vol. 40, no. 3, pp. 762–768, 2018.
28. K. Lee, K. Lee, H. Lee, and J. Shin, "A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks Using Deep Neural Networks," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2018.
29. W. Liu, X. Wang, J. Owens, and Y. Li, "Energy-based Out-of-distribution Detection," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2020.
30. A. Baevski, Y. Zhou, A. Mohamed, and M. Auli, "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2020.
31. A. Babu, C. Wang, A. Tjandra, et al., "XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale," in *Proc. Interspeech*, 2022.
32. A. Radford, J. W. Kim, T. Xu, et al., "Robust Speech Recognition via Large-Scale Weak Supervision," in *Proc. ICML*, 2023.
33. V. Pratap, A. Tjandra, B. Shi, et al., "Scaling Speech Technology to 1,000+ Languages," *Journal of Machine Learning Research (JMLR)*, vol. 25, no. 97, pp. 1–52, 2024.
34. E. J. Hu, Y. Shen, P. Wallis, et al., "LoRA: Low-Rank Adaptation of Large Language Models," in *Proc. ICLR*, 2022.
35. A. Koenecke, A. Nam, E. Lake, et al., "Racial disparities in automated speech recognition," *Proceedings of the National Academy of Sciences (PNAS)*, vol. 117, no. 14, pp. 7684–7689, 2020.
