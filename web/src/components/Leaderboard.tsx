"use client";

import { useCallback, useEffect, useState } from "react";
import { LogIn, RefreshCw } from "lucide-react";
import type { AuthUser } from "@/lib/auth";
import type { LeaderboardPayload } from "@/lib/storage";

interface LeaderboardProps {
  user: AuthUser | null;
  refreshSignal: number;
  onOpenAuth: (mode: "login" | "signup") => void;
}

const TIER_BADGE: Record<string, string> = {
  Core: "border-danger/30 bg-danger-soft text-danger",
  Scout: "border-accent/30 bg-accent-soft text-accent",
  Regular: "border-warn/30 bg-warn-soft text-warn",
  New: "border-line bg-canvas text-muted",
};

export function Leaderboard({ user, refreshSignal, onOpenAuth }: LeaderboardProps) {
  const [data, setData] = useState<LeaderboardPayload | null>(null);
  const [loading, setLoading] = useState(true);

  const loadLeaderboard = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetch("/api/leaderboard", { cache: "no-store" });
      if (res.ok) {
        const json = (await res.json()) as LeaderboardPayload;
        setData(json);
      }
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadLeaderboard();
  }, [loadLeaderboard, refreshSignal, user?.id]);

  const stats = data?.stats ?? {
    totalContributions: 0,
    totalAudioClips: 0,
    uniqueContributors: 0,
    uniqueDistricts: 0,
  };
  const myRank = data?.currentUserRank;

  return (
    <div className="space-y-4">
      {/* Compact 4-column metric strip */}
      <div className="grid grid-cols-2 divide-y divide-line rounded-xl border border-line bg-surface sm:grid-cols-4 sm:divide-x sm:divide-y-0">
        <div className="p-4">
          <p className="font-mono text-[11px] uppercase text-muted">Total Reviews</p>
          <p className="mt-1 font-display text-2xl font-bold tabular-nums text-ink">
            {stats.totalContributions}
          </p>
        </div>
        <div className="p-4">
          <p className="font-mono text-[11px] uppercase text-muted">Audio Clips</p>
          <p className="mt-1 font-display text-2xl font-bold tabular-nums text-ink">
            {stats.totalAudioClips}
          </p>
        </div>
        <div className="p-4">
          <p className="font-mono text-[11px] uppercase text-muted">Contributors</p>
          <p className="mt-1 font-display text-2xl font-bold tabular-nums text-ink">
            {stats.uniqueContributors}
          </p>
        </div>
        <div className="p-4">
          <p className="font-mono text-[11px] uppercase text-muted">Districts</p>
          <p className="mt-1 font-display text-2xl font-bold tabular-nums text-ink">
            {stats.uniqueDistricts}
          </p>
        </div>
      </div>

      {/* Signed-in Status / Auth CTA Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-line bg-surface px-4 py-3 text-xs">
        {user ? (
          myRank ? (
            <div className="flex flex-wrap items-center gap-3">
              <span className="font-mono font-semibold text-ink">@{user.username}</span>
              <span className="text-muted">
                Rank <strong className="font-mono text-ink">#{myRank.rank}</strong> ·{" "}
                <strong className="font-mono text-accent">{myRank.total_points} pts</strong> ·{" "}
                {myRank.total_reviews} reviews · {myRank.audio_clips_donated} clips
              </span>
            </div>
          ) : (
            <span className="text-muted">
              Signed in as <strong className="font-mono text-ink">@{user.username}</strong> — test
              an audio clip and submit feedback to appear on the standings.
            </span>
          )
        ) : (
          <div className="flex flex-wrap items-center gap-3">
            <span className="text-muted">
              Sign in with a contributor account to earn verified leaderboard points.
            </span>
            <button
              type="button"
              onClick={() => onOpenAuth("login")}
              className="inline-flex items-center gap-1.5 rounded-lg bg-accent px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-accent/90"
            >
              <LogIn className="h-3.5 w-3.5" />
              Sign in
            </button>
          </div>
        )}

        <div className="flex items-center gap-2">
          <span className="font-mono text-[11px] text-muted">
            store:{data?.storageMode ?? "local"}
          </span>
          <button
            type="button"
            onClick={loadLeaderboard}
            className="inline-flex items-center gap-1.5 rounded-lg border border-line bg-canvas px-2.5 py-1 text-xs font-medium text-ink transition hover:border-accent hover:text-accent"
          >
            <RefreshCw className={`h-3 w-3 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
        </div>
      </div>

      {/* Standings Table */}
      <div
        tabIndex={0}
        role="region"
        aria-labelledby="leaderboard-caption"
        className="leaderboard-table-wrap rounded-xl border border-line bg-surface"
      >
        {(!data || data.leaderboard.length === 0) && !loading ? (
          <div className="p-8 text-center">
            <p className="font-display text-sm font-semibold text-ink">
              No contributions recorded yet
            </p>
            <p className="mt-1 text-xs text-muted">
              Switch to Test & Contribute, analyze a clip, and submit feedback to claim rank #1.
            </p>
          </div>
        ) : (
          <table className="leaderboard-table text-left text-xs sm:text-sm">
            <caption id="leaderboard-caption" className="sr-only">
              ProtoDhoni authenticated contributor standings sorted by total points
            </caption>
            <thead>
              <tr className="border-b border-line font-mono text-[11px] uppercase text-muted">
                <th className="px-4 py-2.5">Rank</th>
                <th className="px-4 py-2.5">Contributor</th>
                <th className="px-4 py-2.5">Tier</th>
                <th className="px-4 py-2.5 text-right">Points</th>
                <th className="px-4 py-2.5 text-right">Reviews</th>
                <th className="px-4 py-2.5 text-right">Clips</th>
                <th className="px-4 py-2.5">Dialects</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {(data?.leaderboard ?? []).map((entry) => {
                const isSelf = user?.id === entry.user_id;
                return (
                  <tr
                    key={entry.user_id || entry.contributor_handle}
                    className={isSelf ? "bg-accent-soft/50" : "hover:bg-canvas/60"}
                  >
                    <td
                      data-label="Rank"
                      className="px-4 py-2.5 font-mono font-semibold tabular-nums text-ink"
                    >
                      {entry.rank}
                    </td>
                    <th
                      data-label="Contributor"
                      scope="row"
                      className="px-4 py-2.5 font-mono text-xs font-semibold text-ink"
                    >
                      @{entry.contributor_handle}
                      {isSelf ? " (you)" : ""}
                    </th>
                    <td data-label="Tier" className="px-4 py-2.5">
                      <span
                        className={`inline-block rounded-md border px-2 py-0.5 font-mono text-[11px] font-medium ${
                          TIER_BADGE[entry.tier] ?? TIER_BADGE.New
                        }`}
                      >
                        {entry.tier}
                      </span>
                    </td>
                    <td
                      data-label="Points"
                      className="px-4 py-2.5 text-right font-mono font-bold tabular-nums text-accent"
                    >
                      {entry.total_points}
                    </td>
                    <td
                      data-label="Reviews"
                      className="px-4 py-2.5 text-right font-mono tabular-nums text-ink"
                    >
                      {entry.total_reviews}
                    </td>
                    <td
                      data-label="Clips"
                      className="px-4 py-2.5 text-right font-mono tabular-nums text-ink"
                    >
                      {entry.audio_clips_donated}
                    </td>
                    <td data-label="Dialects" className="px-4 py-2.5 text-xs text-muted">
                      {entry.districts_covered.join(", ")}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
