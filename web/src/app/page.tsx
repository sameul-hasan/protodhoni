"use client";

import { useCallback, useEffect, useState } from "react";
import { AuthModal } from "@/components/AuthModal";
import { ContributionForm } from "@/components/ContributionForm";
import { Leaderboard } from "@/components/Leaderboard";
import { LiveTester } from "@/components/LiveTester";
import { Navbar } from "@/components/Navbar";
import { ResearchDetails } from "@/components/ResearchDetails";
import type { AuthUser } from "@/lib/auth";
import type { AppTab } from "@/lib/constants";
import type { AnalysisResult } from "@/lib/protodhoni";

export default function HomePage() {
  const [activeTab, setActiveTab] = useState<AppTab>("test");
  const [user, setUser] = useState<AuthUser | null>(null);
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [authModalMode, setAuthModalMode] = useState<"login" | "signup">("login");
  const [latestResult, setLatestResult] = useState<AnalysisResult | null>(null);
  const [latestWav, setLatestWav] = useState<Float32Array | null>(null);
  const [refreshSignal, setRefreshSignal] = useState(0);

  const loadSession = useCallback(async () => {
    try {
      const res = await fetch("/api/auth/me", { cache: "no-store" });
      if (res.ok) {
        const data = (await res.json()) as { user: AuthUser | null };
        setUser(data.user ?? null);
      }
    } catch {
      // Ignore network hiccup
    }
  }, []);

  useEffect(() => {
    loadSession();
  }, [loadSession]);

  const handleSelectTab = (tab: AppTab) => {
    setActiveTab(tab);
    if (typeof window !== "undefined") {
      window.scrollTo({ top: 0, behavior: "instant" });
    }
  };

  const handleOpenAuth = (mode: "login" | "signup") => {
    setAuthModalMode(mode);
    setAuthModalOpen(true);
  };

  const handleLogout = async () => {
    await fetch("/api/auth/logout", { method: "POST" }).catch(() => {});
    setUser(null);
    setRefreshSignal((s) => s + 1);
  };

  const handleAnalyzed = (res: AnalysisResult | null, wav16k: Float32Array | null) => {
    setLatestResult(res);
    setLatestWav(wav16k);
  };

  return (
    <div className="flex min-h-screen flex-col bg-canvas">
      <Navbar
        activeTab={activeTab}
        onSelectTab={handleSelectTab}
        user={user}
        onOpenAuth={handleOpenAuth}
        onLogout={handleLogout}
      />

      <main className="mx-auto w-full min-w-0 max-w-5xl flex-1 px-4 pb-24 pt-5 sm:px-6 md:pb-10 md:pt-6">
        {/* Concise Workspace Header */}
        <div className="mb-5 flex flex-wrap items-baseline justify-between gap-2 border-b border-line pb-3.5">
          <div>
            <h1 className="font-display text-xl font-bold tracking-tight text-ink sm:text-2xl">
              {activeTab === "test"
                ? "Bangla Speech Testing & Dialect Contribution"
                : activeTab === "leaderboard"
                ? "Contributor Leaderboard"
                : "Architecture, Benchmarks & BAAD-Clean Audit"}
            </h1>
            <p className="mt-0.5 text-xs text-muted">
              {activeTab === "test"
                ? "2.69 MB Gabor ONNX runs 100% locally in WebAssembly · 18+ academic content moderation research."
                : activeTab === "leaderboard"
                ? "Verified community standings across dialect reviews and opt-in audio donations."
                : "100% from-scratch parametric acoustic detector evaluated on Apple M4 and BAAD-Clean."}
            </p>
          </div>
          <span className="font-mono text-[11px] text-muted">
            Hardened Track 2 · 0.465 ms CPU
          </span>
        </div>

        {/* Active Tab Workspace */}
        {activeTab === "test" && (
          <div className="space-y-4">
            <LiveTester onAnalyzed={handleAnalyzed} />
            <ContributionForm
              user={user}
              latestResult={latestResult}
              latestWav={latestWav}
              onOpenAuth={handleOpenAuth}
              onSubmitted={() => setRefreshSignal((s) => s + 1)}
              onViewLeaderboard={() => handleSelectTab("leaderboard")}
            />
          </div>
        )}

        {activeTab === "leaderboard" && (
          <Leaderboard
            user={user}
            refreshSignal={refreshSignal}
            onOpenAuth={handleOpenAuth}
          />
        )}

        {activeTab === "research" && <ResearchDetails />}
      </main>

      <footer className="border-t border-line bg-surface pb-24 pt-5 text-xs text-muted md:pb-5">
        <div className="mx-auto flex max-w-5xl flex-wrap items-center justify-between gap-2 px-4 sm:px-6">
          <span>ProtoDhoni · Apache-2.0 Code & Model</span>
          <span>Dataset attribution: BAAD (Hossain et al., Data in Brief 2023, CC BY 4.0)</span>
        </div>
      </footer>

      <AuthModal
        open={authModalOpen}
        initialMode={authModalMode}
        onClose={() => setAuthModalOpen(false)}
        onSuccess={(signedInUser) => {
          setUser(signedInUser);
          setRefreshSignal((s) => s + 1);
        }}
      />
    </div>
  );
}
