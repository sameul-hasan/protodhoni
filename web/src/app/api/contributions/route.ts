import { NextRequest, NextResponse } from "next/server";
import { getSessionUser } from "@/lib/auth";
import {
  checkRateLimit,
  saveContribution,
  type EnvironmentType,
  type FeedbackVerdict,
  type ModelDecisionType,
} from "@/lib/storage";

const VALID_VERDICTS = new Set<FeedbackVerdict>(["correct", "false_alarm", "missed_abusive", "wrong_word"]);
const VALID_ENVS = new Set<EnvironmentType>(["quiet", "moderate_noise", "loud_street"]);
const VALID_DECISIONS = new Set<ModelDecisionType>(["ABUSIVE", "SUSPECTED_UNSEEN", "NON_ABUSIVE"]);

export async function POST(req: NextRequest) {
  try {
    const user = await getSessionUser(req);
    const ip = req.headers.get("x-forwarded-for")?.split(",")[0]?.trim() || "local";
    const rateKey = user ? `${user.id}:${ip}` : `anon:${ip}`;
    const rateCap = user ? 40 : 20;

    if (!checkRateLimit(rateKey, rateCap)) {
      return NextResponse.json(
        { error: `Rate limit exceeded (max ${rateCap} submissions per hour).` },
        { status: 429 }
      );
    }

    const body = (await req.json()) as Record<string, unknown>;
    const verdict = String(body.verdict ?? "") as FeedbackVerdict;
    const modelDecision = String(body.modelDecision ?? "") as ModelDecisionType;
    const environment = String(body.environment ?? "quiet") as EnvironmentType;

    if (!VALID_VERDICTS.has(verdict)) {
      return NextResponse.json({ error: "Invalid feedback verdict." }, { status: 400 });
    }
    if (!VALID_DECISIONS.has(modelDecision)) {
      return NextResponse.json({ error: "Invalid model decision." }, { status: 400 });
    }
    if (!VALID_ENVS.has(environment)) {
      return NextResponse.json({ error: "Invalid environment type." }, { status: 400 });
    }

    const district =
      String(body.district ?? user?.defaultDistrict ?? "Dhaka").trim().slice(0, 48) || "Dhaka";
    const predictedWord = body.predictedWord ? String(body.predictedWord).trim().slice(0, 80) : null;
    const matchedRoot = body.matchedRoot ? String(body.matchedRoot).trim().slice(0, 80) : null;
    const actualWord = body.actualWord ? String(body.actualWord).trim().slice(0, 80) : null;
    const notes = body.notes ? String(body.notes).trim().slice(0, 280) : null;

    const durationSec = Math.min(15, Math.max(0.2, Number(body.durationSec ?? 1.5) || 1.5));
    const confidence = Math.min(1, Math.max(0, Number(body.confidence ?? 0) || 0));
    const marginScore = Math.min(2, Math.max(-2, Number(body.marginScore ?? 0) || 0));

    let audioBase64: string | null = null;
    if (body.audioBase64 && typeof body.audioBase64 === "string") {
      const cleaned = body.audioBase64.replace(/^data:audio\/[\w+.-]+;base64,/, "");
      const decodedBytes = Buffer.byteLength(cleaned, "base64");
      if (decodedBytes > 512 * 1024) {
        return NextResponse.json(
          { error: "Donated WAV audio must be 512 KB or smaller (<= 8s at 16 kHz)." },
          { status: 400 }
        );
      }
      audioBase64 = cleaned;
    }

    // Ignore any client-sent handle; use verified username when signed in or "anonymous" in guest mode
    const { record, storageMode } = await saveContribution({
      userId: user ? user.id : null,
      contributorHandle: user ? user.username : "anonymous",
      verdict,
      modelDecision,
      predictedWord,
      matchedRoot,
      actualWord,
      district,
      environment,
      durationSec,
      confidence,
      marginScore,
      audioBase64,
      notes,
    });

    return NextResponse.json({
      ok: true,
      id: record.id,
      contributorHandle: record.contributor_handle,
      isAnonymous: record.is_anonymous,
      pointsAwarded: record.points_awarded,
      audioDonated: record.audio_donated,
      storageMode,
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : "Failed to save contribution";
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
