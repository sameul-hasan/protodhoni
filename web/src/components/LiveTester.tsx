"use client";

import { useEffect, useRef, useState } from "react";
import { Download, Loader2, Mic, Square, Upload } from "lucide-react";
import {
  analyzeAudio,
  createBleepedWav,
  decodeAndResampleTo16k,
  encodeWav16k,
  warmupProtoDhoni,
  type AnalysisResult,
} from "@/lib/protodhoni";

interface LiveTesterProps {
  onAnalyzed: (result: AnalysisResult, wav16k: Float32Array) => void;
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
            c.strokeStyle = "#0F6658";
            c.lineWidth = 1.75;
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

  return (
    <div className="grid gap-5 lg:grid-cols-12">
      {/* Input Column */}
      <div className="rounded-xl border border-line bg-surface p-5 lg:col-span-5">
        <div className="flex items-center justify-between gap-2">
          <h2 className="font-display text-base font-bold text-ink">Audio Input</h2>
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

        <p className="mt-1 text-xs text-muted">
          Record up to 8s or upload WAV/MP3/M4A. Resampled locally in browser to 16 kHz mono.
        </p>

        {/* Waveform */}
        <div className="mt-4 rounded-lg border border-line bg-canvas p-3">
          <canvas
            ref={canvasRef}
            width={400}
            height={68}
            className="h-[68px] w-full"
          />
          <div className="mt-1.5 flex items-center justify-between font-mono text-[11px] text-muted">
            <span>
              {recording ? `Recording ${recSeconds.toFixed(1)}s / 8.0s` : "16 kHz · Gabor ONNX"}
            </span>
            <span>{analyzing ? "Running..." : result ? `${result.inferenceMs} ms` : "Idle"}</span>
          </div>
        </div>

        {/* Actions */}
        <div className="mt-3.5 grid grid-cols-2 gap-2.5">
          {!recording ? (
            <button
              type="button"
              onClick={startRecording}
              disabled={analyzing || !!modelError}
              className="inline-flex items-center justify-center gap-2 rounded-lg bg-accent px-3.5 py-2.5 text-xs font-semibold text-white transition hover:bg-accent/90 disabled:cursor-not-allowed disabled:opacity-50 sm:text-sm"
            >
              <Mic className="h-4 w-4" />
              Record Mic
            </button>
          ) : (
            <button
              type="button"
              onClick={stopRecording}
              className="inline-flex items-center justify-center gap-2 rounded-lg bg-danger px-3.5 py-2.5 text-xs font-semibold text-white transition hover:bg-danger/90 sm:text-sm"
            >
              <Square className="h-3.5 w-3.5 fill-current" />
              Stop ({recSeconds.toFixed(1)}s)
            </button>
          )}

          <label className="inline-flex cursor-pointer items-center justify-center gap-2 rounded-lg border border-line bg-surface px-3.5 py-2.5 text-xs font-semibold text-ink transition hover:border-accent hover:text-accent sm:text-sm">
            <Upload className="h-4 w-4" />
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

        {/* Playback & Auto-Bleep */}
        {origUrl && (
          <div className="mt-4 space-y-3 border-t border-line pt-4">
            <div>
              <p className="mb-1 text-xs font-medium text-muted">Original Audio (16 kHz WAV)</p>
              <audio controls src={origUrl} className="h-9 w-full" />
            </div>

            {bleepUrl && (
              <div>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <span className="font-medium text-muted">Auto-Bleeped Output (1 kHz)</span>
                  <a
                    href={bleepUrl}
                    download="protodhoni-bleeped.wav"
                    className="inline-flex items-center gap-1 font-mono text-[11px] font-medium text-accent hover:underline"
                  >
                    <Download className="h-3 w-3" />
                    Download WAV
                  </a>
                </div>
                <audio controls src={bleepUrl} className="h-9 w-full" />
              </div>
            )}
          </div>
        )}
      </div>

      {/* Prediction Column */}
      <div className="rounded-xl border border-line bg-surface p-5 lg:col-span-7">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="font-display text-base font-bold text-ink">Tri-State Inference</h2>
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
          <div className="mt-4 flex min-h-[240px] flex-col items-center justify-center rounded-lg border border-dashed border-line bg-canvas/70 p-6 text-center">
            <p className="font-display text-sm font-semibold text-ink">Awaiting Audio Clip</p>
            <p className="mt-1 max-w-sm text-xs leading-relaxed text-muted">
              Record a phrase or upload an audio clip to inspect the tri-state verdict (
              <span className="font-mono">ABUSIVE</span> /{" "}
              <span className="font-mono">SUSPECTED_UNSEEN</span> /{" "}
              <span className="font-mono">NON_ABUSIVE</span>), phonetic root activations, and
              bleeped output.
            </p>
          </div>
        ) : (
          <div className="mt-4 space-y-4">
            {/* Primary Verdict */}
            <div className={`rounded-lg border px-4 py-3.5 ${badgeClasses}`}>
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <span className="font-mono text-[11px] font-semibold uppercase tracking-wider">
                    {dec.decision}
                  </span>
                  <p className="mt-0.5 font-bangla text-lg font-bold text-ink">
                    {dec.word
                      ? `Word: ${dec.word}`
                      : dec.matched_root
                      ? `Matched Root: ${dec.matched_root}`
                      : "Non-Abusive / Clean Speech"}
                  </p>
                </div>
                <div className="text-right font-mono tabular-nums">
                  <div className="text-lg font-bold">{(dec.confidence * 100).toFixed(1)}%</div>
                  <div className="text-[11px] opacity-80">
                    margin {dec.margin_score >= 0 ? "+" : ""}
                    {dec.margin_score.toFixed(3)}
                  </div>
                </div>
              </div>
            </div>

            {/* Root Activations & Events */}
            <div className="grid gap-4 sm:grid-cols-2">
              <div className="rounded-lg border border-line bg-canvas/50 p-3.5">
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

              <div className="rounded-lg border border-line bg-canvas/50 p-3.5">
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
                className="font-mono text-xs text-muted hover:text-ink"
              >
                {showJson ? "Hide structured JSON" : "Show structured JSON"}
              </button>
              {showJson && (
                <pre className="mt-2 overflow-x-auto rounded-lg border border-line bg-ink p-3.5 font-mono text-xs text-canvas">
                  {JSON.stringify(dec, null, 2)}
                </pre>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
