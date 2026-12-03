"use client";

import { useEffect, useState } from "react";
import { LogIn, Send } from "lucide-react";
import type { AuthUser } from "@/lib/auth";
import { BANGLADESH_DISTRICTS } from "@/lib/constants";
import { encodeWav16k, type AnalysisResult } from "@/lib/protodhoni";
import type { EnvironmentType, FeedbackVerdict } from "@/lib/storage";

interface ContributionFormProps {
  user: AuthUser | null;
  latestResult: AnalysisResult | null;
  latestWav: Float32Array | null;
  onOpenAuth: (mode: "login" | "signup") => void;
  onSubmitted: () => void;
}

function arrayBufferToBase64(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  let binary = "";
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

const VERDICT_OPTIONS: { value: FeedbackVerdict; label: string; hint: string }[] = [
  { value: "correct", label: "Accurate", hint: "Prediction matched" },
  { value: "false_alarm", label: "False Alarm", hint: "Clean marked abusive" },
  { value: "missed_abusive", label: "Missed Abusive", hint: "Slur marked safe" },
  { value: "wrong_word", label: "Wrong Word", hint: "Wrong word or root" },
];

export function ContributionForm({
  user,
  latestResult,
  latestWav,
  onOpenAuth,
  onSubmitted,
}: ContributionFormProps) {
  const [verdict, setVerdict] = useState<FeedbackVerdict>("correct");
  const [district, setDistrict] = useState("Dhaka");
  const [environment, setEnvironment] = useState<EnvironmentType>("quiet");
  const [actualWord, setActualWord] = useState("");
  const [notes, setNotes] = useState("");
  const [donateAudio, setDonateAudio] = useState(false); // Strictly OFF by default
  const [submitting, setSubmitting] = useState(false);
  const [statusMsg, setStatusMsg] = useState<{ ok: boolean; text: string } | null>(null);

  useEffect(() => {
    if (user?.defaultDistrict) {
      setDistrict(user.defaultDistrict);
    }
  }, [user?.defaultDistrict]);

  // State A: No audio clip analyzed yet
  if (!latestResult || !latestWav) {
    return (
      <div className="rounded-xl border border-line bg-surface px-5 py-4 text-xs text-muted">
        <strong className="font-semibold text-ink">Step 2 — Verify & Contribute:</strong> Record
        or upload an audio clip above to verify the prediction and log feedback (signed-in or
        anonymously).
      </div>
    );
  }

  const potentialPoints = 10 + (donateAudio ? 25 : 0) + (district !== "Dhaka" ? 5 : 0);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!latestResult || !latestWav) return;
    setStatusMsg(null);
    setSubmitting(true);

    try {
      let audioBase64: string | null = null;
      if (donateAudio) {
        const maxSamples = Math.min(latestWav.length, 16000 * 8);
        const wavBlob = encodeWav16k(latestWav.subarray(0, maxSamples));
        const buf = await wavBlob.arrayBuffer();
        audioBase64 = arrayBufferToBase64(buf);
      }

      const dec = latestResult.primaryDecision;
      const res = await fetch("/api/contributions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          verdict,
          modelDecision: dec.decision,
          predictedWord: dec.word,
          matchedRoot: dec.matched_root,
          actualWord: actualWord.trim() || null,
          district,
          environment,
          durationSec: latestResult.durationSec,
          confidence: dec.confidence,
          marginScore: dec.margin_score,
          audioBase64,
          notes: notes.trim() || null,
        }),
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || "Failed to submit feedback.");
      }

      setActualWord("");
      setNotes("");
      setDonateAudio(false);
      setStatusMsg({
        ok: true,
        text: data.isAnonymous
          ? "Anonymous feedback saved for ProtoDhoni research. Sign in anytime to earn leaderboard points."
          : `Logged as @${data.contributorHandle} (+${data.pointsAwarded} pts added to leaderboard).`,
      });
      onSubmitted();
    } catch (err) {
      setStatusMsg({
        ok: false,
        text: err instanceof Error ? err.message : "Could not submit feedback.",
      });
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="rounded-xl border border-line bg-surface p-5">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line pb-3.5">
        <div>
          <h3 className="font-display text-base font-bold text-ink">
            Verify Prediction & Log Contribution
          </h3>
          {user ? (
            <p className="text-xs text-muted">
              Signed in as <span className="font-mono text-ink">@{user.username}</span> · Tested
              clip: <span className="font-mono text-ink">{latestResult.primaryDecision.decision}</span>
            </p>
          ) : (
            <p className="text-xs text-muted">
              Guest Mode (Anonymous — not counted on leaderboard) · Tested clip:{" "}
              <span className="font-mono text-ink">{latestResult.primaryDecision.decision}</span>
            </p>
          )}
        </div>

        {user ? (
          <span className="rounded-lg border border-line bg-canvas px-3 py-1 font-mono text-xs font-semibold text-accent tabular-nums">
            +{potentialPoints} pts
          </span>
        ) : (
          <button
            type="button"
            onClick={() => onOpenAuth("login")}
            className="inline-flex items-center gap-1.5 rounded-lg border border-line bg-canvas px-3 py-1.5 text-xs font-semibold text-ink transition hover:border-accent hover:text-accent"
          >
            <LogIn className="h-3.5 w-3.5" />
            Sign in to earn +{potentialPoints} pts
          </button>
        )}
      </div>

      <form onSubmit={handleSubmit} className="mt-4 space-y-4">
        <div>
          <p className="mb-1.5 text-xs font-medium text-ink">Model Prediction Verdict *</p>
          <div className="grid gap-2 sm:grid-cols-4">
            {VERDICT_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                onClick={() => setVerdict(opt.value)}
                className={`rounded-lg border px-3 py-2 text-left transition ${
                  verdict === opt.value
                    ? "border-accent bg-accent-soft ring-1 ring-accent"
                    : "border-line bg-canvas/40 hover:border-accent/50"
                }`}
              >
                <div className="text-xs font-semibold text-ink">{opt.label}</div>
                <div className="text-[11px] text-muted">{opt.hint}</div>
              </button>
            ))}
          </div>
        </div>

        <div className="grid gap-3 sm:grid-cols-4">
          <div>
            <label htmlFor="contrib-district" className="block text-xs font-medium text-ink">
              Dialect / District
            </label>
            <select
              id="contrib-district"
              value={district}
              onChange={(e) => setDistrict(e.target.value)}
              className="mt-1 w-full rounded-lg border border-line bg-surface px-3 py-2 text-xs text-ink outline-none focus:border-accent"
            >
              {BANGLADESH_DISTRICTS.map((d) => (
                <option key={d} value={d}>
                  {d}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label htmlFor="contrib-env" className="block text-xs font-medium text-ink">
              Noise Environment
            </label>
            <select
              id="contrib-env"
              value={environment}
              onChange={(e) => setEnvironment(e.target.value as EnvironmentType)}
              className="mt-1 w-full rounded-lg border border-line bg-surface px-3 py-2 text-xs text-ink outline-none focus:border-accent"
            >
              <option value="quiet">Quiet Room</option>
              <option value="moderate_noise">Moderate Noise</option>
              <option value="loud_street">Loud Street / Crowd</option>
            </select>
          </div>

          <div>
            <label htmlFor="contrib-actual" className="block text-xs font-medium text-ink">
              Actual Word (Optional)
            </label>
            <input
              id="contrib-actual"
              type="text"
              maxLength={80}
              placeholder="e.g. শুকর"
              value={actualWord}
              onChange={(e) => setActualWord(e.target.value)}
              className="mt-1 w-full rounded-lg border border-line bg-surface px-3 py-2 font-bangla text-xs text-ink outline-none focus:border-accent"
            />
          </div>

          <div>
            <label htmlFor="contrib-notes" className="block text-xs font-medium text-ink">
              Notes (Optional)
            </label>
            <input
              id="contrib-notes"
              type="text"
              maxLength={280}
              placeholder="Accent or noise note"
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              className="mt-1 w-full rounded-lg border border-line bg-surface px-3 py-2 text-xs text-ink outline-none focus:border-accent"
            />
          </div>
        </div>

        <div className="rounded-lg border border-line bg-canvas/60 px-3.5 py-2.5">
          <label className="flex cursor-pointer items-start gap-2.5">
            <input
              type="checkbox"
              checked={donateAudio}
              onChange={(e) => setDonateAudio(e.target.checked)}
              className="mt-0.5 h-4 w-4 rounded border-line text-accent focus:ring-accent"
            />
            <span className="text-xs text-muted">
              <strong className="font-semibold text-ink">
                Opt-in anonymous 16 kHz WAV clip donation{user ? " (+25 bonus pts)" : ""}:
              </strong>{" "}
              Store this audio clip privately to improve ProtoDhoni dialect and noise robustness.
            </span>
          </label>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3">
          <div aria-live="polite" className="text-xs font-medium">
            {statusMsg && (
              <span className={statusMsg.ok ? "text-accent" : "text-danger"}>
                {statusMsg.text}
              </span>
            )}
          </div>

          <button
            type="submit"
            disabled={submitting}
            className="inline-flex items-center gap-2 rounded-lg bg-ink px-4 py-2 text-xs font-semibold text-white transition hover:bg-accent disabled:opacity-50"
          >
            <Send className="h-3.5 w-3.5" />
            {submitting
              ? "Submitting..."
              : user
              ? "Submit Feedback"
              : "Submit Anonymously"}
          </button>
        </div>
      </form>
    </div>
  );
}
