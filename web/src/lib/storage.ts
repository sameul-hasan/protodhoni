import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { randomUUID } from "node:crypto";
import { createClient, type SupabaseClient } from "@supabase/supabase-js";

export type FeedbackVerdict = "correct" | "false_alarm" | "missed_abusive" | "wrong_word";
export type EnvironmentType = "quiet" | "moderate_noise" | "loud_street";
export type ModelDecisionType = "ABUSIVE" | "SUSPECTED_UNSEEN" | "NON_ABUSIVE";

export interface ContributionInput {
  userId: string | null;
  contributorHandle: string;
  verdict: FeedbackVerdict;
  modelDecision: ModelDecisionType;
  predictedWord: string | null;
  matchedRoot: string | null;
  actualWord: string | null;
  district: string;
  environment: EnvironmentType;
  durationSec: number;
  confidence: number;
  marginScore: number;
  audioBase64?: string | null;
  notes?: string | null;
}

export interface ContributionRecord {
  id: string;
  created_at: string;
  user_id: string | null;
  is_anonymous: boolean;
  contributor_handle: string;
  verdict: FeedbackVerdict;
  model_decision: ModelDecisionType;
  predicted_word: string | null;
  matched_root: string | null;
  actual_word: string | null;
  district: string;
  environment: EnvironmentType;
  duration_sec: number;
  confidence: number;
  margin_score: number;
  audio_donated: boolean;
  audio_path: string | null;
  points_awarded: number;
  notes: string | null;
}

export type ContributorTier = "Core" | "Scout" | "Regular" | "New";

export interface LeaderboardEntry {
  rank: number;
  user_id: string;
  contributor_handle: string;
  total_points: number;
  total_reviews: number;
  audio_clips_donated: number;
  corrections_submitted: number;
  districts_covered: string[];
  tier: ContributorTier;
  last_active_at: string;
}

export interface LeaderboardPayload {
  leaderboard: LeaderboardEntry[];
  currentUserRank: LeaderboardEntry | null;
  stats: {
    totalContributions: number;
    totalAudioClips: number;
    uniqueContributors: number;
    uniqueDistricts: number;
  };
  storageMode: "supabase" | "local" | "memory";
}

const LOCAL_DIR = join(process.cwd(), ".local_data");
const LOCAL_JSON = join(LOCAL_DIR, "contributions.json");
const LOCAL_AUDIO_DIR = join(LOCAL_DIR, "audio");

const globalState = globalThis as unknown as {
  __protodhoniMemory?: ContributionRecord[];
  __protodhoniRate?: Map<string, number[]>;
};
if (!globalState.__protodhoniMemory) globalState.__protodhoniMemory = [];
if (!globalState.__protodhoniRate) globalState.__protodhoniRate = new Map();

function getSupabaseAdmin(): SupabaseClient | null {
  const url = process.env.SUPABASE_URL;
  const key = process.env.SUPABASE_SERVICE_ROLE_KEY;
  if (!url || !key) return null;
  return createClient(url, key, {
    auth: { persistSession: false, autoRefreshToken: false },
  });
}

export function checkRateLimit(key: string, maxPerHour = 30): boolean {
  const now = Date.now();
  const windowMs = 3600_000;
  const map = globalState.__protodhoniRate!;
  const arr = (map.get(key) ?? []).filter((t) => now - t < windowMs);
  if (arr.length >= maxPerHour) {
    map.set(key, arr);
    return false;
  }
  arr.push(now);
  map.set(key, arr);
  return true;
}

export function computePoints(input: { audioDonated: boolean; district: string }): number {
  let pts = 10;
  if (input.audioDonated) pts += 25;
  if (input.district && input.district !== "Dhaka") pts += 5;
  return pts;
}

function assignTier(pts: number, districtsCount: number): ContributorTier {
  if (pts >= 250) return "Core";
  if (pts >= 100) return "Scout";
  if (districtsCount >= 3 || pts >= 50) return "Regular";
  return "New";
}

function aggregateRecords(
  records: ContributionRecord[],
  currentUserId: string | null
): {
  leaderboard: LeaderboardEntry[];
  currentUserRank: LeaderboardEntry | null;
  stats: LeaderboardPayload["stats"];
} {
  const byUser = new Map<
    string,
    {
      userId: string;
      handle: string;
      pts: number;
      reviews: number;
      audio: number;
      corrections: number;
      districts: Set<string>;
      lastActive: string;
    }
  >();
  const allDistricts = new Set<string>();
  let totalAudio = 0;

  for (const r of records) {
    allDistricts.add(r.district);
    if (r.audio_donated) totalAudio += 1;
    if (!r.user_id || r.is_anonymous) continue;
    const key = r.user_id;
    const cur = byUser.get(key) ?? {
      userId: r.user_id,
      handle: r.contributor_handle,
      pts: 0,
      reviews: 0,
      audio: 0,
      corrections: 0,
      districts: new Set<string>(),
      lastActive: r.created_at,
    };
    cur.pts += r.points_awarded;
    cur.reviews += 1;
    if (r.audio_donated) cur.audio += 1;
    if (r.verdict !== "correct") cur.corrections += 1;
    cur.districts.add(r.district);
    if (r.created_at > cur.lastActive) {
      cur.lastActive = r.created_at;
      cur.handle = r.contributor_handle;
    }
    byUser.set(key, cur);
  }

  const rankedAll: LeaderboardEntry[] = Array.from(byUser.values())
    .sort((a, b) => {
      if (b.pts !== a.pts) return b.pts - a.pts;
      if (b.audio !== a.audio) return b.audio - a.audio;
      return b.lastActive.localeCompare(a.lastActive);
    })
    .map((info, idx) => ({
      rank: idx + 1,
      user_id: info.userId,
      contributor_handle: info.handle,
      total_points: info.pts,
      total_reviews: info.reviews,
      audio_clips_donated: info.audio,
      corrections_submitted: info.corrections,
      districts_covered: Array.from(info.districts).sort(),
      tier: assignTier(info.pts, info.districts.size),
      last_active_at: info.lastActive,
    }));

  const currentUserRank = currentUserId
    ? rankedAll.find((e) => e.user_id === currentUserId) ?? null
    : null;

  return {
    leaderboard: rankedAll.slice(0, 50),
    currentUserRank,
    stats: {
      totalContributions: records.length,
      totalAudioClips: totalAudio,
      uniqueContributors: byUser.size,
      uniqueDistricts: allDistricts.size,
    },
  };
}

function readLocalRecords(): ContributionRecord[] {
  try {
    if (!existsSync(LOCAL_JSON)) return [];
    const raw = readFileSync(LOCAL_JSON, "utf-8");
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as ContributionRecord[]) : [];
  } catch {
    return [];
  }
}

export async function saveContribution(
  input: ContributionInput
): Promise<{ record: ContributionRecord; storageMode: "supabase" | "local" | "memory" }> {
  const id = randomUUID();
  const created_at = new Date().toISOString();
  const isAnonymous = !input.userId;
  const audioBuffer = input.audioBase64 ? Buffer.from(input.audioBase64, "base64") : null;
  const audioDonated = Boolean(audioBuffer && audioBuffer.byteLength > 44);
  const points_awarded = isAnonymous ? 0 : computePoints({ audioDonated, district: input.district });
  const contributorHandle = isAnonymous ? "anonymous" : input.contributorHandle;

  const supabase = getSupabaseAdmin();
  if (supabase) {
    let audioPath: string | null = null;
    if (audioDonated && audioBuffer) {
      const bucket = process.env.SUPABASE_AUDIO_BUCKET || "protodhoni-audio";
      const ownerFolder = input.userId || "anonymous";
      const filePath = `${new Date().toISOString().slice(0, 10)}/${ownerFolder}/${id}.wav`;
      const { error: uploadErr } = await supabase.storage
        .from(bucket)
        .upload(filePath, audioBuffer, { contentType: "audio/wav", upsert: false });
      if (uploadErr) {
        throw new Error(`Supabase storage upload failed: ${uploadErr.message}`);
      }
      audioPath = filePath;
    }

    const row: ContributionRecord = {
      id,
      created_at,
      user_id: input.userId,
      is_anonymous: isAnonymous,
      contributor_handle: contributorHandle,
      verdict: input.verdict,
      model_decision: input.modelDecision,
      predicted_word: input.predictedWord,
      matched_root: input.matchedRoot,
      actual_word: input.actualWord,
      district: input.district,
      environment: input.environment,
      duration_sec: input.durationSec,
      confidence: input.confidence,
      margin_score: input.marginScore,
      audio_donated: audioDonated,
      audio_path: audioPath,
      points_awarded,
      notes: input.notes ?? null,
    };

    const { error: dbErr } = await supabase.from("contributions").insert(row);
    if (dbErr) {
      throw new Error(`Supabase DB insert failed: ${dbErr.message}`);
    }
    return { record: row, storageMode: "supabase" };
  }

  const row: ContributionRecord = {
    id,
    created_at,
    user_id: input.userId,
    is_anonymous: isAnonymous,
    contributor_handle: contributorHandle,
    verdict: input.verdict,
    model_decision: input.modelDecision,
    predicted_word: input.predictedWord,
    matched_root: input.matchedRoot,
    actual_word: input.actualWord,
    district: input.district,
    environment: input.environment,
    duration_sec: input.durationSec,
    confidence: input.confidence,
    margin_score: input.marginScore,
    audio_donated: audioDonated,
    audio_path: null,
    points_awarded,
    notes: input.notes ?? null,
  };

  try {
    mkdirSync(LOCAL_DIR, { recursive: true });
    if (audioDonated && audioBuffer) {
      mkdirSync(LOCAL_AUDIO_DIR, { recursive: true });
      const wavName = `${id}.wav`;
      writeFileSync(join(LOCAL_AUDIO_DIR, wavName), audioBuffer);
      row.audio_path = `.local_data/audio/${wavName}`;
    }
    const existing = readLocalRecords();
    existing.push(row);
    writeFileSync(LOCAL_JSON, JSON.stringify(existing, null, 2) + "\n", "utf-8");
    return { record: row, storageMode: "local" };
  } catch {
    globalState.__protodhoniMemory!.push(row);
    return { record: row, storageMode: "memory" };
  }
}

export async function getLeaderboard(currentUserId: string | null = null): Promise<LeaderboardPayload> {
  const supabase = getSupabaseAdmin();
  if (supabase) {
    const { data, error } = await supabase
      .from("contributions")
      .select(
        "id, created_at, user_id, is_anonymous, contributor_handle, verdict, model_decision, predicted_word, matched_root, actual_word, district, environment, duration_sec, confidence, margin_score, audio_donated, audio_path, points_awarded, notes"
      )
      .order("created_at", { ascending: false })
      .limit(2000);
    if (error) {
      throw new Error(`Supabase leaderboard query failed: ${error.message}`);
    }
    const { leaderboard, currentUserRank, stats } = aggregateRecords(
      (data ?? []) as ContributionRecord[],
      currentUserId
    );
    return { leaderboard, currentUserRank, stats, storageMode: "supabase" };
  }

  const localRows = readLocalRecords();
  if (localRows.length > 0 || existsSync(LOCAL_JSON)) {
    const { leaderboard, currentUserRank, stats } = aggregateRecords(localRows, currentUserId);
    return { leaderboard, currentUserRank, stats, storageMode: "local" };
  }

  const memRows = globalState.__protodhoniMemory ?? [];
  const { leaderboard, currentUserRank, stats } = aggregateRecords(memRows, currentUserId);
  return {
    leaderboard,
    currentUserRank,
    stats,
    storageMode: memRows.length > 0 ? "memory" : "local",
  };
}
