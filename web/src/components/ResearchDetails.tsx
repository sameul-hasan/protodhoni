"use client";

import { useState } from "react";
import { Check, Copy } from "lucide-react";

const BIBTEX_ENTRY = `@article{hasan2026protodhoni,
  title={ProtoDhoni: A From-Scratch Parametric Phonetic Pattern Finder with Dual Hyperspherical Prototypes for Open-Set Bangla Offensive Speech Detection},
  author={Hasan, Sameul},
  journal={Preprint},
  year={2026},
  note={Built on BAAD-Clean (Hossain et al., Data in Brief 2023)}
}`;

const RESULTS_ROWS = [
  {
    model: "ProtoDhoni Track 1 (5-Fold CV, 112 classes)",
    params: "699,585",
    seenAcc: "93.61% ± 1.63%",
    closeRej: "86.33% ± 4.01%",
    auroc: "0.9434 ± 0.0222",
    unseenRel: "--",
    highlight: true,
  },
  {
    model: "ProtoDhoni Track 2 (5-Fold CV, Open-Set)",
    params: "695,745",
    seenAcc: "94.02% ± 1.81%",
    closeRej: "85.25% ± 3.89%",
    auroc: "0.8940 ± 0.0188",
    unseenRel: "44.40% ± 10.69%",
    highlight: true,
  },
  {
    model: "ProtoDhoni Hardened (Web Demo, Fold 0)",
    params: "695,745",
    seenAcc: "93.57%",
    closeRej: "82.10%",
    auroc: "0.8315",
    unseenRel: "43.31%",
    highlight: true,
  },
  {
    model: "ProtoDhoni Baseline (Fold 0)",
    params: "695,745",
    seenAcc: "91.87%",
    closeRej: "88.27%",
    auroc: "0.8679",
    unseenRel: "40.94%",
  },
  {
    model: "ResNet-18 (2D Log-Mel, Fold 0)",
    params: "2,818,365",
    seenAcc: "87.86%",
    closeRej: "96.30%",
    auroc: "0.9375",
    unseenRel: "37.80%",
  },
  {
    model: "MatchboxNet (Fold 0)",
    params: "221,277",
    seenAcc: "85.07%",
    closeRej: "92.59%",
    auroc: "0.9010",
    unseenRel: "36.22%",
  },
  {
    model: "DS-CNN (Fold 0)",
    params: "105,693",
    seenAcc: "76.82%",
    closeRej: "95.06%",
    auroc: "0.8163",
    unseenRel: "18.90%",
  },
  {
    model: "BC-ResNet-4 (Fold 0)",
    params: "164,029",
    seenAcc: "74.15%",
    closeRej: "90.74%",
    auroc: "0.8735",
    unseenRel: "29.92%",
  },
  {
    model: "Whisper-small (SSL Adapter, Fold 0)",
    params: "89,469,662",
    seenAcc: "99.39%",
    closeRej: "92.59%",
    auroc: "0.9841",
    unseenRel: "83.46%",
  },
];

export function ResearchDetails() {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    await navigator.clipboard.writeText(BIBTEX_ENTRY);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div className="space-y-5">
      {/* Architecture Pipeline */}
      <div className="rounded-xl border border-line bg-surface p-5">
        <h2 className="font-display text-base font-bold text-ink">
          Architecture (100% From-Scratch, Zero Pretrained Weights)
        </h2>
        <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="border-t-2 border-accent pt-3">
            <p className="font-mono text-[11px] text-muted">01 / FRONTEND</p>
            <h3 className="mt-1 text-sm font-bold text-ink">Parametric Gabor Filterbank</h3>
            <p className="mt-1 text-xs leading-relaxed text-muted">
              64 learnable bandpass filters parameterized by center frequency fc in [50, 7600] Hz
              and width sigma in [1.5, 12] ms on 16 kHz waveforms.
            </p>
          </div>
          <div className="border-t-2 border-accent pt-3">
            <p className="font-mono text-[11px] text-muted">02 / ENCODER</p>
            <h3 className="mt-1 text-sm font-bold text-ink">Multi-Scale MIL Scanner</h3>
            <p className="mt-1 text-xs leading-relaxed text-muted">
              Dilated depthwise blocks (d in 1, 2, 4) split into a global word vector and Top-K
              (K=8) sub-word frames for local root scanning.
            </p>
          </div>
          <div className="border-t-2 border-accent pt-3">
            <p className="font-mono text-[11px] text-muted">03 / HYPERSPHERES</p>
            <h3 className="mt-1 text-sm font-bold text-ink">Dual Prototypes & Repulsion</h3>
            <p className="mt-1 text-xs leading-relaxed text-muted">
              ArcFace word clusters + 12 Bangla phonetic-root prototypes trained with Close-Word
              Repulsion loss to separate benign minimal pairs.
            </p>
          </div>
          <div className="border-t-2 border-accent pt-3">
            <p className="font-mono text-[11px] text-muted">04 / CALIBRATION</p>
            <h3 className="mt-1 text-sm font-bold text-ink">Weibull EVT Tri-State JSON</h3>
            <p className="mt-1 text-xs leading-relaxed text-muted">
              Tail Weibull boundaries classify clips into ABUSIVE, SUSPECTED_UNSEEN (with root), or
              NON_ABUSIVE in 0.465 ms on CPU.
            </p>
          </div>
        </div>
      </div>

      {/* Single Unified Benchmark Table */}
      <div className="rounded-xl border border-line bg-surface p-5">
        <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="font-display text-base font-bold text-ink">
            Verified BAAD-Clean Benchmarks
          </h2>
          <p className="font-mono text-[11px] text-muted">
            Fold 0 McNemar vs. ResNet-18: p = 6.10e-4 · FLEURS-50 Hardened: 0.00 ABUSIVE FAPM, 0 dB
            +18.45 pp
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[640px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-line font-mono text-[11px] uppercase text-muted">
                <th className="py-2 pr-3">Model / Protocol</th>
                <th className="px-3 py-2 text-right">Params</th>
                <th className="px-3 py-2 text-right">Seen Acc</th>
                <th className="px-3 py-2 text-right">Close Reject</th>
                <th className="px-3 py-2 text-right">AUROC</th>
                <th className="py-2 pl-3 text-right">Unseen Rel</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {RESULTS_ROWS.map((row) => (
                <tr
                  key={row.model}
                  className={row.highlight ? "bg-accent-soft/45 font-semibold text-ink" : "text-ink"}
                >
                  <td className="py-2 pr-3">{row.model}</td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums">{row.params}</td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums">{row.seenAcc}</td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums">{row.closeRej}</td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums">{row.auroc}</td>
                  <td className="py-2 pl-3 text-right font-mono tabular-nums">{row.unseenRel}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Audit & Citation */}
      <div className="grid gap-5 lg:grid-cols-2">
        <div className="rounded-xl border border-line bg-surface p-5">
          <h3 className="font-display text-sm font-bold text-ink">
            BAAD-Clean Audit (6 Anomalies Resolved)
          </h3>
          <ul className="mt-2.5 space-y-1.5 text-xs leading-relaxed text-muted">
            <li>• Recovered 15 missing WAV clips directly from BAAD.zip (5,277 total abusive).</li>
            <li>• Unicode-NFC normalized 114 raw folders into 112 unique slang classes.</li>
            <li>• Excluded duplicate 824-clip mirror subtree and overlapping bolod class (40 close words).</li>
            <li>• Disjoint speaker prefixes (a1..a60, c1..c23) and unified 16 kHz mono sampling.</li>
          </ul>
        </div>

        <div className="rounded-xl border border-line bg-surface p-5">
          <div className="flex items-center justify-between gap-2">
            <h3 className="font-display text-sm font-bold text-ink">Citation & License</h3>
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1.5 rounded-md border border-line bg-canvas px-2.5 py-1 font-mono text-[11px] font-medium text-ink transition hover:border-accent hover:text-accent"
            >
              {copied ? <Check className="h-3 w-3 text-accent" /> : <Copy className="h-3 w-3" />}
              {copied ? "Copied" : "Copy BibTeX"}
            </button>
          </div>
          <pre className="mt-2.5 overflow-x-auto rounded-lg border border-line bg-ink p-3 font-mono text-[11px] leading-relaxed text-canvas">
            {BIBTEX_ENTRY}
          </pre>
        </div>
      </div>
    </div>
  );
}
