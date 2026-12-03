"use client";

import { LogIn, LogOut } from "lucide-react";
import type { AuthUser } from "@/lib/auth";
import type { AppTab } from "@/lib/constants";

interface NavbarProps {
  activeTab: AppTab;
  onSelectTab: (tab: AppTab) => void;
  user: AuthUser | null;
  onOpenAuth: (mode: "login" | "signup") => void;
  onLogout: () => void;
}

const TABS: { id: AppTab; label: string }[] = [
  { id: "test", label: "Test & Contribute" },
  { id: "leaderboard", label: "Leaderboard" },
  { id: "research", label: "Model & Paper" },
];

export function Navbar({
  activeTab,
  onSelectTab,
  user,
  onOpenAuth,
  onLogout,
}: NavbarProps) {
  return (
    <header className="sticky top-0 z-30 border-b border-line bg-surface/95 backdrop-blur-sm">
      <div className="mx-auto flex max-w-5xl flex-wrap items-center justify-between gap-3 px-4 py-2.5 sm:px-6">
        <button
          type="button"
          onClick={() => onSelectTab("test")}
          className="flex items-center gap-2.5 text-left"
        >
          <img
            src="/logo.png"
            alt="ProtoDhoni logo"
            className="h-8 w-8 rounded-lg border border-line object-cover"
          />
          <div className="flex items-baseline gap-2">
            <span className="font-display text-base font-bold tracking-tight text-ink">
              ProtoDhoni
            </span>
            <span className="font-bangla text-xs font-semibold text-accent">
              প্রোটোধ্বনি
            </span>
          </div>
        </button>

        {/* Clean 3-tab navigation */}
        <nav aria-label="Primary sections" className="flex items-center gap-1">
          {TABS.map((t) => {
            const active = activeTab === t.id;
            return (
              <button
                key={t.id}
                type="button"
                onClick={() => onSelectTab(t.id)}
                className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition sm:text-sm ${
                  active
                    ? "bg-canvas text-ink ring-1 ring-line"
                    : "text-muted hover:text-ink"
                }`}
              >
                {t.label}
              </button>
            );
          })}
        </nav>

        {/* Auth Control */}
        <div className="flex items-center gap-2">
          {user ? (
            <div className="flex items-center gap-2">
              <span className="rounded-lg border border-line bg-canvas px-2.5 py-1 font-mono text-xs font-medium text-ink">
                @{user.username}
              </span>
              <button
                type="button"
                onClick={onLogout}
                title="Sign out"
                className="inline-flex items-center gap-1 rounded-lg border border-line bg-surface px-2.5 py-1 text-xs font-medium text-muted transition hover:border-ink hover:text-ink"
              >
                <LogOut className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">Sign out</span>
              </button>
            </div>
          ) : (
            <button
              type="button"
              onClick={() => onOpenAuth("login")}
              className="inline-flex items-center gap-1.5 rounded-lg border border-line bg-surface px-3 py-1.5 text-xs font-semibold text-ink transition hover:border-accent hover:text-accent"
            >
              <LogIn className="h-3.5 w-3.5" />
              Sign in
            </button>
          )}
        </div>
      </div>
    </header>
  );
}
