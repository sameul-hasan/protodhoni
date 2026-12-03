"use client";

import { useEffect, useRef, useState } from "react";
import { Download, Loader2, Mic, RotateCcw, Square, Upload } from "lucide-react";
import {
  analyzeAudio,
  createBleepedWav,
  decodeAndResampleTo16k,
  encodeWav16k,
  warmupProtoDhoni,
  type AnalysisResult,
} from "@/lib/protodhoni";

interface LiveTesterProps {
  onAnalyzed: (result: AnalysisResult | null, wav16k: Float32Array | null) => void;
}

export function LiveTester({ onAnalyzed }: LiveTesterProps) {
  const [modelReady, setModelReady] = useState(false);
  const [modelError, setModelError] = useState<string | null>(null);
  const [recording, setRecording] = useState(false);
  const [recSeconds, setRecSeconds] = useState(0);
  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [origUrl, setOrigUrl] = useState<string | null>(null);
  const [bleepUrl, setBleepUrl] = useState<string | null>(null);
  const [audioTab, setAudioTab] = useState<"original" | "bleeped">("original");
  const [showJson, setShowJson] = useState(false);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const animFrameRef = useRef<number | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);

  useEffect(() => {
    warmupProtoDhoni()
      .then(() => setModelReady(true))
      .catch((err) => {
        setModelError(err instanceof Error ? err.message : "Failed to initialize ONNX model");
      });

    return () => {
      stopRecordingCleanup();
    };
  }, []);

  useEffect(() => {
    return () => {
      if (origUrl) URL.revokeObjectURL(origUrl);
      if (bleepUrl) URL.revokeObjectURL(bleepUrl);
    };
  }, [origUrl, bleepUrl]);

  function stopRecordingCleanup() {
    if (timerRef.current) clearInterval(timerRef.current);
    if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current);
    streamRef.current?.getTracks().forEach((t) => t.stop());
    audioCtxRef.current?.close().catch(() => {});
    timerRef.current = null;
    animFrameRef.current = null;
    streamRef.current = null;
    audioCtxRef.current = null;
  }

  function clearSample() {
    if (origUrl) URL.revokeObjectURL(origUrl);
    if (bleepUrl) URL.revokeObjectURL(bleepUrl);
    setOrigUrl(null);
    setBleepUrl(null);
    setResult(null);
    setError(null);
    setShowJson(false);
    setAudioTab("original");
    const canvas = canvasRef.current;
    if (canvas) {
      const c = canvas.getContext("2d");
      c?.clearRect(0, 0, canvas.width, canvas.height);
    }
    onAnalyzed(null, null);
  }

  async function processAudioBuffer(arrayBuf: ArrayBuffer) {
    setAnalyzing(true);
    setError(null);
    try {
      const wav16k = await decodeAndResampleTo16k(arrayBuf);
      if (wav16k.length < 1600) {
        throw new Error("Audio clip is too short (< 0.1s). Please provide at least 0.5s.");
      }
      const res = await analyzeAudio(wav16k);
      const oBlob = encodeWav16k(wav16k);
      const bBlob = createBleepedWav(wav16k, res.events);

      setOrigUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return URL.createObjectURL(oBlob);
      });
      setBleepUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return URL.createObjectURL(bBlob);
      });
      setAudioTab(res.events.length > 0 ? "bleeped" : "original");
      setResult(res);
      onAnalyzed(res, wav16k);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not analyze audio.");
    } finally {
      setAnalyzing(false);
    }
  }

  async function startRecording() {
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;

      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtx();
      audioCtxRef.current = ctx;
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      const source = ctx.createMediaStreamSource(stream);
      source.connect(analyser);

      const drawWave = () => {
        const canvas = canvasRef.current;
        if (canvas) {
          const c = canvas.getContext("2d");
          if (c) {
            const data = new Uint8Array(analyser.frequencyBinCount);
            analyser.getByteTimeDomainData(data);
            c.clearRect(0, 0, canvas.width, canvas.height);
            c.strokeStyle = "#0D6659";
            c.lineWidth = 2;
            c.beginPath();
            const step = canvas.width / data.length;
            for (let i = 0; i < data.length; i++) {
              const y = (data[i] / 128.0) * (canvas.height / 2);
              if (i === 0) c.moveTo(0, y);
              else c.lineTo(i * step, y);
            }
            c.stroke();
          }
        }
        animFrameRef.current = requestAnimationFrame(drawWave);
      };
      drawWave();

      const recorder = new MediaRecorder(stream);
      mediaRecorderRef.current = recorder;
      chunksRef.current = [];
      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };
      recorder.onstop = async () => {
        stopRecordingCleanup();
        setRecording(false);
        const blob = new Blob(chunksRef.current, { type: recorder.mimeType || "audio/webm" });
        const buf = await blob.arrayBuffer();
        await processAudioBuffer(buf);
      };

      recorder.start();
      setRecording(true);
      setRecSeconds(0);
      timerRef.current = setInterval(() => {
        setRecSeconds((s) => {
          if (s + 0.2 >= 8.0) {
            mediaRecorderRef.current?.stop();
            return 8.0;
          }
          return Number((s + 0.2).toFixed(1));
        });
      }, 200);
    } catch {
      setError("Microphone permission denied or unavailable in this browser.");
    }
  }

  function stopRecording() {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current.stop();
    }
  }

  async function handleFileUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    if (file.size > 10 * 1024 * 1024) {
      setError("Please upload an audio file smaller than 10 MB.");
      return;
    }
    const buf = await file.arrayBuffer();
    await processAudioBuffer(buf);
    e.target.value = "";
  }

  const dec = result?.primaryDecision;
  const badgeClasses =
    dec?.decision === "ABUSIVE"
      ? "border-danger/30 bg-danger-soft text-danger"
      : dec?.decision === "SUSPECTED_UNSEEN"
      ? "border-warn/30 bg-warn-soft text-warn"
      : "border-accent/30 bg-accent-soft text-accent";

  const confBarColor =
    dec?.decision === "ABUSIVE"
      ? "bg-danger"
      : dec?.decision === "SUSPECTED_UNSEEN"
      ? "bg-warn"
      : "bg-accent";

  return (
    <div className="space-y-4">
      {/* Compact 2-Step Progress Strip */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-2">
          <span
            className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 font-medium ${
              !result ? "bg-accent-soft text-accent" : "bg-surface text-muted ring-1 ring-line"
            }`}
          >
            <span className="font-mono text-[11px]">01</span>
            Audio Input
          </span>
          <span className="text-muted">/</span>
          <span
            className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 font-medium ${
              result ? "bg-accent-soft text-accent" : "bg-surface text-muted ring-1 ring-line"
            }`}
          >
            <span className="font-mono text-[11px]">02</span>
            Tri-State Output & Verify
          </span>
        </div>

        <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-muted">
          <span
            className={`h-2 w-2 rounded-full ${
              modelError
                ? "bg-danger"
                : modelReady
                ? "bg-accent"
                : "bg-neutral-400 animate-pulse"
            }`}
          />
          {modelError ? "Model Error" : modelReady ? "ONNX Ready" : "Loading ONNX"}
        </span>
      </div>

      <div className="grid min-w-0 gap-4 lg:grid-cols-12">
        {/* Input Column */}
        <div className="surface-card min-w-0 overflow-hidden rounded-xl p-4 sm:p-5 lg:col-span-5">
          <div className="flex items-center justify-between gap-2">
            <h2 className="font-display text-base font-bold text-ink">1. Audio Input</h2>
            {origUrl && (
              <button
                type="button"
                onClick={clearSample}
                className="inline-flex min-h-[32px] items-center gap-1 rounded-md border border-line bg-canvas px-2 py-1 text-[11px] font-medium text-muted transition hover:text-ink"
              >
                <RotateCcw className="h-3 w-3" aria-hidden="true" />
                Reset
              </button>
            )}
          </div>

          <p className="mt-1 font-bangla text-xs text-muted">
            বাংলায় যেকোনো শব্দ বা ছোট বাক্য বলুন — 100% browser-এ প্রসেস হয় (সর্বোচ্চ 8s)।
          </p>

          {/* Waveform + Recording Progress */}
          <div className="mt-3.5 rounded-lg border border-line bg-canvas p-3">
            <canvas ref={canvasRef} width={400} height={64} className="h-[64px] w-full" />
            {recording && (
              <div className="mt-2 h-1 overflow-hidden rounded-full bg-line">
                <div
                  className="h-full bg-danger transition-all duration-150"
                  style={{ width: `${Math.min(100, (recSeconds / 8.0) * 100)}%` }}
                />
              </div>
            )}
            <div className="mt-2 flex items-center justify-between font-mono text-[11px] tabular-nums text-muted">
              <span className="inline-flex items-center gap-1.5">
                {recording && (
                  <span className="h-2 w-2 rounded-full bg-danger animate-pulse" />
                )}
                {recording
                  ? `Recording ${recSeconds.toFixed(1)}s / 8.0s`
                  : "16 kHz · Gabor ONNX"}
              </span>
              <span>
                {analyzing ? "Running..." : result ? `${result.inferenceMs} ms` : "Idle"}
              </span>
            </div>
          </div>

          {/* Touch-Friendly Controls */}
          <div className="mt-3.5 grid grid-cols-1 gap-2.5 sm:grid-cols-2">
            {!recording ? (
              <button
                type="button"
                onClick={startRecording}
                disabled={analyzing || !!modelError}
                className="inline-flex min-h-[48px] items-center justify-center gap-2 rounded-lg bg-accent px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-accent/90 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <Mic className="h-4 w-4" aria-hidden="true" />
                Record Mic
              </button>
            ) : (
              <button
                type="button"
                onClick={stopRecording}
                className="inline-flex min-h-[48px] items-center justify-center gap-2 rounded-lg bg-danger px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-danger/90"
              >
                <Square className="h-3.5 w-3.5 fill-current" aria-hidden="true" />
                Stop ({recSeconds.toFixed(1)}s)
              </button>
            )}

            <label className="inline-flex min-h-[48px] cursor-pointer items-center justify-center gap-2 rounded-lg border border-line bg-surface px-4 py-2.5 text-sm font-semibold text-ink transition hover:border-accent hover:text-accent">
              <Upload className="h-4 w-4" aria-hidden="true" />
              <span>Upload Audio</span>
              <input
                type="file"
                accept="audio/*"
                onChange={handleFileUpload}
                disabled={recording || analyzing}
                className="sr-only"
              />
            </label>
          </div>

          {(error || modelError) && (
            <p className="mt-3 rounded-lg border border-danger/30 bg-danger-soft px-3 py-2 text-xs text-danger">
              {error || modelError}
            </p>
          )}

          {/* Tabbed Audio Player (clean & compact on mobile) */}
          {origUrl && (
            <div className="mt-4 border-t border-line pt-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="inline-flex rounded-lg border border-line bg-canvas p-0.5 text-xs font-medium">
                  <button
                    type="button"
                    onClick={() => setAudioTab("original")}
                    className={`rounded-md px-2.5 py-1 transition ${
                      audioTab === "original" ? "bg-surface text-ink shadow-sm" : "text-muted"
                    }`}
                  >
                    Original WAV
                  </button>
                  {bleepUrl && (
                    <button
                      type="button"
                      onClick={() => setAudioTab("bleeped")}
                      className={`rounded-md px-2.5 py-1 transition ${
                        audioTab === "bleeped" ? "bg-surface text-ink shadow-sm" : "text-muted"
                      }`}
                    >
                      Auto-Bleeped
                    </button>
                  )}
                </div>

                {audioTab === "bleeped" && bleepUrl && (
                  <a
                    href={bleepUrl}
                    download="protodhoni-bleeped.wav"
                    className="inline-flex items-center gap-1 font-mono text-[11px] font-medium text-accent hover:underline"
                  >
                    <Download className="h-3 w-3" aria-hidden="true" />
                    Save WAV
                  </a>
                )}
              </div>

              <audio
                key={audioTab === "bleeped" && bleepUrl ? bleepUrl : origUrl}
                controls
                src={audioTab === "bleeped" && bleepUrl ? bleepUrl : origUrl}
                className="mt-2.5 h-10 w-full"
              />
            </div>
          )}
        </div>

        {/* Prediction Column */}
        <div className="surface-card min-w-0 overflow-hidden rounded-xl p-4 sm:p-5 lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="font-display text-base font-bold text-ink">2. Tri-State Prediction</h2>
            {result && (
              <span className="font-mono text-[11px] tabular-nums text-muted">
                {result.durationSec.toFixed(2)}s · {result.windowsEvaluated} window
                {result.windowsEvaluated > 1 ? "s" : ""} · {result.inferenceMs} ms
              </span>
            )}
          </div>

          {analyzing ? (
            <div className="flex min-h-[240px] flex-col items-center justify-center gap-2.5 text-muted">
              <Loader2 className="h-6 w-6 animate-spin text-accent" />
              <p className="text-xs font-medium">Running Gabor ONNX + Weibull EVT inference...</p>
            </div>
          ) : !result || !dec ? (
            <div className="mt-4 flex min-h-[230px] flex-col items-center justify-center rounded-lg border border-dashed border-line bg-canvas/70 p-6 text-center">
              <p className="font-display text-sm font-semibold text-ink">Ready for Audio Test</p>
              <p className="mt-1 max-w-sm text-xs leading-relaxed text-muted">
                Record your voice or upload a clip to inspect the tri-state verdict (
                <span className="font-mono">ABUSIVE</span> /{" "}
                <span className="font-mono">SUSPECTED_UNSEEN</span> /{" "}
                <span className="font-mono">NON_ABUSIVE</span>), phonetic roots, and auto-bleeped
                audio.
              </p>
            </div>
          ) : (
            <div className="mt-4 space-y-4">
              {/* Primary Verdict Card with Confidence Bar */}
              <div className={`rounded-lg border px-4 py-3.5 ${badgeClasses}`}>
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="min-w-0">
                    <span className="font-mono text-[11px] font-semibold uppercase tracking-wider">
                      {dec.decision}
                    </span>
                    <p className="mt-0.5 truncate font-bangla text-lg font-bold text-ink sm:text-xl">
                      {dec.word
                        ? `Word: ${dec.word}`
                        : dec.matched_root
                        ? `Matched Root: ${dec.matched_root}`
                        : "Non-Abusive / Clean Speech"}
                    </p>
                  </div>
                  <div className="text-right font-mono tabular-nums">
                    <div className="text-lg font-bold sm:text-xl">
                      {(dec.confidence * 100).toFixed(1)}%
                    </div>
                    <div className="text-[11px] opacity-80">
                      margin {dec.margin_score >= 0 ? "+" : ""}
                      {dec.margin_score.toFixed(3)}
                    </div>
                  </div>
                </div>
                <div className="mt-2.5 h-1.5 overflow-hidden rounded-full bg-surface/80">
                  <div
                    className={`h-full transition-all duration-300 ${confBarColor}`}
                    style={{ width: `${Math.round(dec.confidence * 100)}%` }}
                  />
                </div>
              </div>

              {/* Root Activations & Events */}
              <div className="grid gap-3.5 sm:grid-cols-2">
                <div className="rounded-lg border border-line bg-canvas/55 p-3.5">
                  <p className="font-mono text-[11px] font-medium uppercase text-muted">
                    Phonetic Root Scores
                  </p>
                  <div className="mt-2.5 space-y-2">
                    {result.topRoots.map((rt) => (
                      <div key={rt.label} className="space-y-1">
                        <div className="flex justify-between text-xs">
                          <span className="font-bangla font-semibold text-ink">{rt.label}</span>
                          <span className="font-mono tabular-nums text-muted">
                            {rt.score.toFixed(3)}
                          </span>
                        </div>
                        <div className="h-1.5 overflow-hidden rounded-full bg-line">
                          <div
                            className="h-full bg-accent"
                            style={{
                              width: `${Math.max(4, Math.min(100, ((rt.score + 0.2) / 1.0) * 100))}%`,
                            }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="rounded-lg border border-line bg-canvas/55 p-3.5">
                  <p className="font-mono text-[11px] font-medium uppercase text-muted">
                    Detected Spans
                  </p>
                  {result.events.length > 0 ? (
                    <ul className="mt-2.5 space-y-1.5 text-xs">
                      {result.events.map((ev, i) => (
                        <li
                          key={i}
                          className="flex items-center justify-between rounded-md border border-line bg-surface px-2.5 py-1.5"
                        >
                          <span className="font-bangla font-semibold text-ink">
                            {ev.word || `root:${ev.matched_root}`}
                          </span>
                          <span className="font-mono tabular-nums text-[11px] text-muted">
                            {ev.span_sec ? `${ev.span_sec[0]}s - ${ev.span_sec[1]}s` : "--"}
                          </span>
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p className="mt-3 text-xs text-muted">
                      No abusive time-spans detected in this recording.
                    </p>
                  )}
                </div>
              </div>

              {/* Raw JSON Toggle */}
              <div>
                <button
                  type="button"
                  onClick={() => setShowJson((s) => !s)}
                  className="min-h-[36px] font-mono text-xs text-muted hover:text-ink"
                >
                  {showJson ? "Hide structured JSON" : "Show structured JSON"}
                </button>
                {showJson && (
                  <pre className="mt-2 max-w-full overflow-x-auto whitespace-pre-wrap break-words rounded-lg border border-line bg-ink p-3.5 font-mono text-xs text-canvas">
                    {JSON.stringify(dec, null, 2)}
                  </pre>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
