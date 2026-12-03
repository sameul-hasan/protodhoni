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
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(BIBTEX_ENTRY);
      } else {
        throw new Error("Clipboard API unavailable");
      }
    } catch {
      const ta = document.createElement("textarea");
      ta.value = BIBTEX_ENTRY;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
    }
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div className="min-w-0 space-y-4 sm:space-y-5">
      {/* Architecture Pipeline */}
      <div className="surface-card min-w-0 overflow-hidden rounded-xl p-4 sm:p-5">
        <h2 className="font-display text-base font-bold text-ink">
          Architecture (100% From-Scratch, Zero Pretrained Weights)
        </h2>
        <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="min-w-0 border-t-2 border-accent pt-3">
            <p className="font-mono text-[11px] text-muted">01 / FRONTEND</p>
            <h3 className="mt-1 text-sm font-bold text-ink">Parametric Gabor Filterbank</h3>
            <p className="mt-1 text-xs leading-relaxed text-muted">
              64 learnable bandpass filters parameterized by center frequency fc in [50, 7600] Hz
              and width sigma in [1.5, 12] ms on 16 kHz waveforms.
            </p>
          </div>
          <div className="min-w-0 border-t-2 border-accent pt-3">
            <p className="font-mono text-[11px] text-muted">02 / ENCODER</p>
            <h3 className="mt-1 text-sm font-bold text-ink">Multi-Scale MIL Scanner</h3>
            <p className="mt-1 text-xs leading-relaxed text-muted">
              Dilated depthwise blocks (d in 1, 2, 4) split into a global word vector and Top-K
              (K=8) sub-word frames for local root scanning.
            </p>
          </div>
          <div className="min-w-0 border-t-2 border-accent pt-3">
            <p className="font-mono text-[11px] text-muted">03 / HYPERSPHERES</p>
            <h3 className="mt-1 text-sm font-bold text-ink">Dual Prototypes & Repulsion</h3>
            <p className="mt-1 text-xs leading-relaxed text-muted">
              ArcFace word clusters + 12 Bangla phonetic-root prototypes trained with Close-Word
              Repulsion loss to separate benign minimal pairs.
            </p>
          </div>
          <div className="min-w-0 border-t-2 border-accent pt-3">
            <p className="font-mono text-[11px] text-muted">04 / CALIBRATION</p>
            <h3 className="mt-1 text-sm font-bold text-ink">Weibull EVT Tri-State JSON</h3>
            <p className="mt-1 text-xs leading-relaxed text-muted">
              Tail Weibull boundaries classify clips into ABUSIVE, SUSPECTED_UNSEEN (with root), or
              NON_ABUSIVE in 0.465 ms on CPU.
            </p>
          </div>
        </div>
      </div>

      {/* Single Unified Benchmark Section (Mobile Cards + Desktop Table) */}
      <div className="surface-card min-w-0 overflow-hidden rounded-xl p-4 sm:p-5">
        <div className="mb-3.5 flex flex-col gap-1 md:flex-row md:items-baseline md:justify-between">
          <h2 className="font-display text-base font-bold text-ink">
            Verified BAAD-Clean Benchmarks
          </h2>
          <p className="font-mono text-[11px] text-muted">
            McNemar vs. ResNet-18: p = 6.10e-4 · Hardened FLEURS-50: 0.00 ABUSIVE FAPM, 0 dB +18.45
            pp
          </p>
        </div>

        {/* Mobile Stacked Benchmark Cards (< 768px) */}
        <div className="space-y-2.5 md:hidden">
          {RESULTS_ROWS.map((row) => (
            <div
              key={row.model}
              className={`rounded-lg border p-3 ${
                row.highlight
                  ? "border-accent/35 bg-accent-soft/45"
                  : "border-line bg-canvas/50"
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <p className="text-xs font-semibold text-ink">{row.model}</p>
                <span className="shrink-0 rounded border border-line bg-surface px-1.5 py-0.5 font-mono text-[10px] tabular-nums text-muted">
                  {row.params}
                </span>
              </div>
              <div className="mt-2.5 grid grid-cols-2 gap-x-3 gap-y-2 border-t border-line/70 pt-2 text-[11px]">
                <div>
                  <span className="block text-muted">Seen Acc</span>
                  <span className="font-mono font-semibold tabular-nums text-ink">
                    {row.seenAcc}
                  </span>
                </div>
                <div>
                  <span className="block text-muted">Close Reject</span>
                  <span className="font-mono font-semibold tabular-nums text-ink">
                    {row.closeRej}
                  </span>
                </div>
                <div>
                  <span className="block text-muted">Binary AUROC</span>
                  <span className="font-mono font-semibold tabular-nums text-ink">
                    {row.auroc}
                  </span>
                </div>
                <div>
                  <span className="block text-muted">Unseen Rel</span>
                  <span className="font-mono font-semibold tabular-nums text-ink">
                    {row.unseenRel}
                  </span>
                </div>
              </div>
            </div>
          ))}
        </div>

        {/* Desktop / Tablet Full Table (>= 768px) */}
        <div
          tabIndex={0}
          role="region"
          aria-label="Verified BAAD-Clean benchmark comparison table"
          className="hidden overflow-x-auto rounded-lg border border-line/70 md:block"
        >
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-line bg-canvas font-mono text-[11px] uppercase text-muted">
                <th className="px-3 py-2.5">Model / Protocol</th>
                <th className="px-3 py-2.5 text-right">Params</th>
                <th className="px-3 py-2.5 text-right">Seen Acc</th>
                <th className="px-3 py-2.5 text-right">Close Reject</th>
                <th className="px-3 py-2.5 text-right">AUROC</th>
                <th className="px-3 py-2.5 text-right">Unseen Rel</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {RESULTS_ROWS.map((row) => (
                <tr
                  key={row.model}
                  className={row.highlight ? "bg-accent-soft/45 font-semibold text-ink" : "text-ink"}
                >
                  <td className="px-3 py-2.5">{row.model}</td>
                  <td className="px-3 py-2.5 text-right font-mono tabular-nums">{row.params}</td>
                  <td className="px-3 py-2.5 text-right font-mono tabular-nums">{row.seenAcc}</td>
                  <td className="px-3 py-2.5 text-right font-mono tabular-nums">{row.closeRej}</td>
                  <td className="px-3 py-2.5 text-right font-mono tabular-nums">{row.auroc}</td>
                  <td className="px-3 py-2.5 text-right font-mono tabular-nums">{row.unseenRel}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Audit & Citation */}
      <div className="grid min-w-0 gap-4 lg:grid-cols-2">
        <div className="surface-card min-w-0 overflow-hidden rounded-xl p-4 sm:p-5">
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

        <div className="surface-card min-w-0 overflow-hidden rounded-xl p-4 sm:p-5">
          <div className="flex items-center justify-between gap-2">
            <h3 className="font-display text-sm font-bold text-ink">Citation & License</h3>
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex min-h-[36px] items-center gap-1.5 rounded-md border border-line bg-canvas px-2.5 py-1 font-mono text-[11px] font-medium text-ink transition hover:border-accent hover:text-accent"
            >
              {copied ? (
                <Check className="h-3 w-3 text-accent" aria-hidden="true" />
              ) : (
                <Copy className="h-3 w-3" aria-hidden="true" />
              )}
              {copied ? "Copied" : "Copy BibTeX"}
            </button>
          </div>
          <pre className="mt-2.5 max-w-full overflow-x-auto whitespace-pre-wrap break-words rounded-lg border border-line bg-ink p-3 font-mono text-[11px] leading-relaxed text-canvas">
            {BIBTEX_ENTRY}
          </pre>
        </div>
      </div>
    </div>
  );
}
