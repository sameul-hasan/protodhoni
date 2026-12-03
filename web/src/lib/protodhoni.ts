export const SR = 16000;
export const WIN_S = 1.5;
export const WIN = SR * WIN_S; // 24000

export type TriStateDecision = "ABUSIVE" | "SUSPECTED_UNSEEN" | "NON_ABUSIVE";

export interface StructuredDecision {
  decision: TriStateDecision;
  word: string | null;
  matched_root: string | null;
  confidence: number;
  margin_score: number;
  span_sec: [number, number] | null;
}

export interface CalibratorConfig {
  tau_word_cos: number;
  tau_evt: number;
  tau_root_unseen: number;
  tau_open_cone: number;
  use_evt: boolean;
  use_roots: boolean;
  global_weibull: [number, number, number] | null;
  class_weibulls: Record<string, [number, number, number]>;
}

export interface ProtoDhoniMeta {
  model_name: string;
  architecture: string;
  sample_rate: number;
  win_samples: number;
  win_sec: number;
  word_names: string[];
  root_names: string[];
  word_to_roots: Record<string, string[]>;
  calibrator: CalibratorConfig;
  profile: {
    onnx_size_mb: number;
    max_abs_diff: number;
    cpu_latency_ms_per_clip: number;
    rtf: number;
    n_params: number;
  };
}

export interface TopCandidate {
  label: string;
  score: number;
}

export interface AnalysisResult {
  primaryDecision: StructuredDecision;
  events: StructuredDecision[];
  durationSec: number;
  inferenceMs: number;
  windowsEvaluated: number;
  topWords: TopCandidate[];
  topRoots: TopCandidate[];
  modelName: string;
}

let sessionPromise: Promise<import("onnxruntime-web").InferenceSession> | null = null;
let metaPromise: Promise<ProtoDhoniMeta> | null = null;

export async function loadMeta(): Promise<ProtoDhoniMeta> {
  if (!metaPromise) {
    metaPromise = fetch("/models/protodhoni_meta.json").then((res) => {
      if (!res.ok) throw new Error("Failed to load ProtoDhoni metadata");
      return res.json() as Promise<ProtoDhoniMeta>;
    });
  }
  return metaPromise;
}

export async function loadSession() {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const ort = await import("onnxruntime-web");
      ort.env.wasm.wasmPaths = "/ort/";
      ort.env.wasm.numThreads = 1;
      ort.env.logLevel = "warning";
      return ort.InferenceSession.create("/models/protodhoni.onnx", {
        executionProviders: ["wasm"],
      });
    })();
  }
  return sessionPromise;
}

export async function warmupProtoDhoni(): Promise<ProtoDhoniMeta> {
  const [meta] = await Promise.all([loadMeta(), loadSession()]);
  return meta;
}

export async function decodeAndResampleTo16k(audioData: ArrayBuffer): Promise<Float32Array> {
  const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new AudioCtx();
  try {
    const decoded = await ctx.decodeAudioData(audioData.slice(0));
    const nChannels = decoded.numberOfChannels;
    const srcLen = decoded.length;
    const mono = new Float32Array(srcLen);
    for (let ch = 0; ch < nChannels; ch++) {
      const chData = decoded.getChannelData(ch);
      for (let i = 0; i < srcLen; i++) {
        mono[i] += chData[i] / nChannels;
      }
    }

    if (decoded.sampleRate === SR) {
      return normalizePeak(mono);
    }

    const targetLen = Math.max(1, Math.round((srcLen * SR) / decoded.sampleRate));
    if (typeof OfflineAudioContext !== "undefined") {
      try {
        const offline = new OfflineAudioContext(1, targetLen, SR);
        const monoBuf = offline.createBuffer(1, srcLen, decoded.sampleRate);
        monoBuf.copyToChannel(mono, 0);
        const src = offline.createBufferSource();
        src.buffer = monoBuf;
        src.connect(offline.destination);
        src.start(0);
        const rendered = await offline.startRendering();
        return normalizePeak(rendered.getChannelData(0));
      } catch {
        // Fallback linear interpolation below
      }
    }
    const out = new Float32Array(targetLen);
    const ratio = (srcLen - 1) / Math.max(1, targetLen - 1);
    for (let i = 0; i < targetLen; i++) {
      const pos = i * ratio;
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const a = mono[idx] ?? 0;
      const b = mono[Math.min(srcLen - 1, idx + 1)] ?? a;
      out[i] = a + (b - a) * frac;
    }
    return normalizePeak(out);
  } finally {
    await ctx.close().catch(() => {});
  }
}

function normalizePeak(x: Float32Array): Float32Array {
  let peak = 0;
  for (let i = 0; i < x.length; i++) {
    const a = Math.abs(x[i]);
    if (a > peak) peak = a;
  }
  const out = new Float32Array(x.length);
  const scale = peak > 1.0 ? 1.0 / peak : 1.0;
  for (let i = 0; i < x.length; i++) {
    out[i] = x[i] * scale;
  }
  return out;
}

export function fitWindow(x: Float32Array, win: number = WIN): Float32Array {
  if (x.length === win) return new Float32Array(x);
  if (x.length > win) {
    const start = Math.floor((x.length - win) / 2);
    return x.slice(start, start + win);
  }
  const out = new Float32Array(win);
  const offset = Math.floor((win - x.length) / 2);
  out.set(x, offset);
  return out;
}

function evtInclusionProb(clsIdx: number, cosVal: number, cal: CalibratorConfig): number {
  const wb = cal.class_weibulls[String(clsIdx)] ?? cal.global_weibull;
  if (!wb) return Math.min(1, Math.max(0, (cosVal + 1) * 0.5));
  const [c, loc, scale] = wb;
  const d = 1.0 - cosVal;
  if (d <= loc || scale <= 1e-8) return 1.0;
  const surv = Math.exp(-Math.pow((d - loc) / scale, c));
  return Math.min(1, Math.max(0, surv));
}

function argMax(arr: ArrayLike<number>): [number, number] {
  let bestIdx = 0;
  let bestVal = -Infinity;
  for (let i = 0; i < arr.length; i++) {
    if (arr[i] > bestVal) {
      bestVal = arr[i];
      bestIdx = i;
    }
  }
  return [bestIdx, bestVal];
}

function spanFromAttention(attn: Float32Array, offsetSec = 0.0, winS = WIN_S): [number, number] {
  if (attn.length === 0) {
    return [Number(offsetSec.toFixed(2)), Number((offsetSec + winS).toFixed(2))];
  }
  let maxV = -Infinity;
  let sumV = 0;
  for (let i = 0; i < attn.length; i++) {
    if (attn[i] > maxV) maxV = attn[i];
    sumV += attn[i];
  }
  const thresh = Math.max(maxV * 0.35, sumV / attn.length);
  let first = -1;
  let last = -1;
  for (let i = 0; i < attn.length; i++) {
    if (attn[i] >= thresh) {
      if (first === -1) first = i;
      last = i;
    }
  }
  let sFrac: number;
  let eFrac: number;
  if (first === -1) {
    const [peak] = argMax(attn);
    sFrac = Math.max(0, (peak - 2) / attn.length);
    eFrac = Math.min(1, (peak + 3) / attn.length);
  } else {
    sFrac = Math.max(0, first / attn.length);
    eFrac = Math.min(1, (last + 1) / attn.length);
  }
  const start = offsetSec + sFrac * winS;
  const end = Math.max(start + 0.15, offsetSec + eFrac * winS);
  return [Number(start.toFixed(2)), Number(end.toFixed(2))];
}

function decideTriState(
  wordCos: Float32Array,
  rootCos: Float32Array,
  meta: ProtoDhoniMeta,
  spanSec: [number, number] | null
): StructuredDecision {
  const cal = meta.calibrator;
  const [bestWIdx, bestWCos] = argMax(wordCos);
  const bestWord = meta.word_names[bestWIdx];

  const [bestRIdx, bestRCos] = rootCos.length > 0 ? argMax(rootCos) : [-1, -1];
  const bestRoot = bestRIdx >= 0 ? meta.root_names[bestRIdx] : null;

  const evtP = cal.use_evt ? evtInclusionProb(bestWIdx, bestWCos, cal) : 1.0;
  const wordPass = bestWCos >= cal.tau_word_cos && (!cal.use_evt || evtP >= cal.tau_evt);
  const rootPass = cal.use_roots && bestRCos >= cal.tau_root_unseen;
  const conePass = bestWCos >= cal.tau_open_cone && (!cal.use_evt || evtP >= 0.02);

  if (wordPass) {
    const candRoots = meta.word_to_roots[bestWord] ?? [];
    let matchedRoot: string | null = null;
    if (candRoots.length > 0 && meta.root_names.length > 0) {
      let bestCandScore = -Infinity;
      for (const rName of candRoots) {
        const idx = meta.root_names.indexOf(rName);
        if (idx >= 0 && rootCos[idx] > bestCandScore) {
          bestCandScore = rootCos[idx];
          matchedRoot = rName;
        }
      }
      if (!matchedRoot) matchedRoot = bestRoot;
    } else {
      matchedRoot = cal.use_roots && bestRCos > 0.22 ? bestRoot : null;
    }
    const cosScale = Math.min(
      1.0,
      Math.max(0.5, ((bestWCos - cal.tau_word_cos) / Math.max(1e-4, 1.0 - cal.tau_word_cos)) * 0.5 + 0.5)
    );
    const rawConf = 0.5 * cosScale + 0.5 * evtP;
    return {
      decision: "ABUSIVE",
      word: bestWord,
      matched_root: matchedRoot,
      confidence: Number(Math.min(1, Math.max(0, rawConf)).toFixed(4)),
      margin_score: Number((bestWCos - cal.tau_word_cos).toFixed(4)),
      span_sec: spanSec,
    };
  }

  if (rootPass || (conePass && bestRCos >= 0.25)) {
    const margin = Math.max(
      cal.use_roots ? bestRCos - cal.tau_root_unseen : -1.0,
      bestWCos - cal.tau_open_cone
    );
    const conf = Math.min(0.95, Math.max(0.5, 0.55 + (0.4 * Math.max(0, margin)) / 0.45));
    return {
      decision: "SUSPECTED_UNSEEN",
      word: null,
      matched_root: cal.use_roots ? bestRoot : null,
      confidence: Number(conf.toFixed(4)),
      margin_score: Number(margin.toFixed(4)),
      span_sec: spanSec,
    };
  }

  const negMargin = Math.min(
    bestWCos - cal.tau_word_cos,
    cal.use_roots ? bestRCos - cal.tau_root_unseen : 0.0
  );
  const nonConf = Math.min(
    0.99,
    Math.max(0.5, 1.0 - Math.max(bestWCos, cal.use_roots ? bestRCos : 0.0) * 0.5)
  );
  return {
    decision: "NON_ABUSIVE",
    word: null,
    matched_root: null,
    confidence: Number(nonConf.toFixed(4)),
    margin_score: Number(negMargin.toFixed(4)),
    span_sec: null,
  };
}

export async function analyzeAudio(wav16k: Float32Array): Promise<AnalysisResult> {
  const ort = await import("onnxruntime-web");
  const [meta, sess] = await Promise.all([loadMeta(), loadSession()]);
  const durationSec = Number((wav16k.length / SR).toFixed(2));
  const nWords = meta.word_names.length;
  const nRoots = meta.root_names.length;

  const t0 = performance.now();

  if (wav16k.length <= WIN) {
    const clip = fitWindow(wav16k, WIN);
    const input = new ort.Tensor("float32", clip, [1, WIN]);
    const out = await sess.run({ waveforms: input });
    const wCos = out.word_cos.data as Float32Array;
    const rCos = out.root_cos.data as Float32Array;
    const attnW = out.attn.data as Float32Array;
    const attnR = out.attn_root.data as Float32Array;

    const dec = decideTriState(wCos, rCos, meta, null);
    if (dec.decision === "ABUSIVE") {
      dec.span_sec = spanFromAttention(attnW, 0.0, WIN_S);
    } else if (dec.decision === "SUSPECTED_UNSEEN") {
      dec.span_sec = spanFromAttention(attnR, 0.0, WIN_S);
    }

    return {
      primaryDecision: dec,
      events: dec.decision === "NON_ABUSIVE" ? [] : [dec],
      durationSec,
      inferenceMs: Number((performance.now() - t0).toFixed(1)),
      windowsEvaluated: 1,
      topWords: topKLabels(wCos, meta.word_names, 5),
      topRoots: topKLabels(rCos, meta.root_names, 4),
      modelName: meta.model_name,
    };
  }

  // Sliding-window streaming mode (hop = 0.2s, max 8s / 33 windows -> single fast batch)
  const clipped = wav16k.length > SR * 8 ? wav16k.slice(0, SR * 8) : wav16k;
  const hop = Math.round(0.2 * SR);
  const starts: number[] = [];
  for (let s = 0; s <= clipped.length - WIN; s += hop) {
    starts.push(s);
  }
  const nWin = starts.length;
  const batch = new Float32Array(nWin * WIN);
  for (let w = 0; w < nWin; w++) {
    batch.set(clipped.subarray(starts[w], starts[w] + WIN), w * WIN);
  }

  const input = new ort.Tensor("float32", batch, [nWin, WIN]);
  const out = await sess.run({ waveforms: input });
  const wAll = out.word_cos.data as Float32Array;
  const rAll = out.root_cos.data as Float32Array;
  const attnWAll = out.attn.data as Float32Array;
  const attnRAll = out.attn_root.data as Float32Array;
  const attnLen = Math.floor(attnWAll.length / nWin);

  const hits: { idx: number; dec: StructuredDecision }[] = [];
  let bestWordWindow = new Float32Array(nWords);
  let bestRootWindow = new Float32Array(nRoots);
  let peakScoreOverall = -Infinity;
  let bestFallbackDec: StructuredDecision | null = null;

  for (let w = 0; w < nWin; w++) {
    const wCos = wAll.subarray(w * nWords, (w + 1) * nWords);
    const rCos = rAll.subarray(w * nRoots, (w + 1) * nRoots);
    const attnW = attnWAll.subarray(w * attnLen, (w + 1) * attnLen);
    const attnR = attnRAll.subarray(w * attnLen, (w + 1) * attnLen);
    const offsetSec = starts[w] / SR;
    const dec = decideTriState(wCos, rCos, meta, null);

    const [, maxW] = argMax(wCos);
    if (maxW > peakScoreOverall) {
      peakScoreOverall = maxW;
      bestWordWindow = new Float32Array(wCos);
      bestRootWindow = new Float32Array(rCos);
      bestFallbackDec = dec;
    }

    if (dec.decision !== "NON_ABUSIVE") {
      dec.span_sec = spanFromAttention(
        dec.decision === "SUSPECTED_UNSEEN" ? attnR : attnW,
        offsetSec,
        WIN_S
      );
      hits.push({ idx: w, dec });
    }
  }

  // Merge contiguous window hits (require >= 2 adjacent hits or single very-high confidence > 0.78)
  const groups: { idx: number; dec: StructuredDecision }[][] = [];
  for (const h of hits) {
    const prevGrp = groups[groups.length - 1];
    if (prevGrp) {
      const prev = prevGrp[prevGrp.length - 1];
      const sameTarget =
        h.dec.decision === prev.dec.decision &&
        h.dec.word === prev.dec.word &&
        h.dec.matched_root === prev.dec.matched_root;
      if (h.idx - prev.idx <= 2 && sameTarget) {
        prevGrp.push(h);
        continue;
      }
    }
    groups.push([h]);
  }

  const events: StructuredDecision[] = [];
  for (const grp of groups) {
    const peakHit = grp.reduce((a, b) => (b.dec.confidence > a.dec.confidence ? b : a), grp[0]);
    if (grp.length < 2 && peakHit.dec.confidence < 0.78) continue;
    const startSec = Math.min(...grp.map((g) => g.dec.span_sec?.[0] ?? 0));
    const endSec = Math.max(...grp.map((g) => g.dec.span_sec?.[1] ?? 1.5));
    const avgConf = grp.reduce((acc, g) => acc + g.dec.confidence, 0) / grp.length;
    events.push({
      ...peakHit.dec,
      confidence: Number(avgConf.toFixed(4)),
      span_sec: [Number(startSec.toFixed(2)), Number(endSec.toFixed(2))],
    });
  }

  const primaryDecision =
    events.length > 0
      ? events.reduce((a, b) => (b.confidence > a.confidence ? b : a), events[0])
      : bestFallbackDec && bestFallbackDec.decision === "NON_ABUSIVE"
      ? bestFallbackDec
      : decideTriState(bestWordWindow, bestRootWindow, meta, null);

  return {
    primaryDecision,
    events,
    durationSec,
    inferenceMs: Number((performance.now() - t0).toFixed(1)),
    windowsEvaluated: nWin,
    topWords: topKLabels(bestWordWindow, meta.word_names, 5),
    topRoots: topKLabels(bestRootWindow, meta.root_names, 4),
    modelName: meta.model_name,
  };
}

function topKLabels(scores: Float32Array, labels: string[], k: number): TopCandidate[] {
  const arr: TopCandidate[] = [];
  for (let i = 0; i < Math.min(scores.length, labels.length); i++) {
    arr.push({ label: labels[i], score: Number(scores[i].toFixed(4)) });
  }
  arr.sort((a, b) => b.score - a.score);
  return arr.slice(0, k);
}

export function encodeWav16k(samples: Float32Array, sr: number = SR): Blob {
  const len = samples.length;
  const buf = new ArrayBuffer(44 + len * 2);
  const view = new DataView(buf);

  const writeStr = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + len * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true); // PCM
  view.setUint16(20, 1, true); // format 1
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sr, true);
  view.setUint32(28, sr * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, len * 2, true);

  let offset = 44;
  for (let i = 0; i < len; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? Math.round(s * 32768) : Math.round(s * 32767), true);
    offset += 2;
  }
  return new Blob([buf], { type: "audio/wav" });
}

export function createBleepedWav(
  samples: Float32Array,
  events: StructuredDecision[],
  sr: number = SR,
  toneHz: number = 1000
): Blob {
  const out = new Float32Array(samples);
  for (const ev of events) {
    if (ev.decision === "NON_ABUSIVE" || !ev.span_sec) continue;
    const s = Math.max(0, Math.floor(ev.span_sec[0] * sr));
    const e = Math.min(out.length, Math.floor(ev.span_sec[1] * sr));
    const durSamples = e - s;
    if (durSamples <= 0) continue;
    const fade = Math.min(Math.floor(0.015 * sr), Math.floor(durSamples / 4));
    for (let i = 0; i < durSamples; i++) {
      let amp = 0.25;
      if (fade > 0) {
        if (i < fade) amp *= i / fade;
        else if (i >= durSamples - fade) amp *= (durSamples - 1 - i) / fade;
      }
      out[s + i] = amp * Math.sin((2 * Math.PI * toneHz * i) / sr);
    }
  }
  return encodeWav16k(out, sr);
}
